#!/usr/bin/env python3
"""
2D-Simulation: Auto fährt eine Rampe (0.25 m hoch, 3 m lang) auf ein 0.25 m hohes Plateau.
- Einstellbarer Achsabstand (Slider)
- Einfache Animation (Play/Pause, Reset)

Annahmen:
- Rampe beginnt bei x=0 auf Bodenhöhe 0 m und steigt linear bis x=3 m auf 0.25 m an.
- Ab x>=3 m verläuft ein Plateau auf 0.25 m Höhe.
- Vor x<0 ist ebener Boden bei 0 m.
- Das Auto ist ein vereinfachtes 2D-Modell mit zwei Rädern und einem Rechteck als Karosserie.

Einheiten: Meter (m) und Sekunden (s)
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from matplotlib.widgets import Slider, Button

# --- Geometrie der Rampe/Plateau ---
H = 0.25   # Höhe der Rampe / Plateau (m)
L = 2.8    # horizontale Länge der Rampe (m)

# --- Fahrzeugparameter (initial) ---
WHEEL_RADIUS = 0.15  # m (rein visuell)
WHEELBASE_INIT = 2.6 # m (Achsabstand)
WHEELBASE_MIN = 1.5  # m
WHEELBASE_MAX = 4.0  # m

# Slider soll die Bodenfreiheit (Abstand Unterkante Karosserie zu Achse entlang der Achs-Normalen) steuern
CLEARANCE_INIT = 0.17  # m (typische Bodenfreiheit)
CLEARANCE_MIN = 0.05   # m
CLEARANCE_MAX = 0.50   # m

# Visuelle Dicke der Karosserie (konstant)
BODY_THICKNESS = 0.30  # m

# --- Simulation ---
SPEED = 0.8  # m/s
DT = 1/60.0  # s (Bildrate ~60 FPS)

# Bereich für Darstellung
X_MIN = -5.0
X_MAX = 8.0
Y_MIN = -0.2
Y_MAX = 0.8


def ground_height(x: np.ndarray | float) -> np.ndarray | float:
    """Bodenhöhe h(x):
    - x < 0: 0.0
    - 0 <= x <= L: linear von 0.0 auf H
    - x > L: H
    Funktioniert mit Skalar oder numpy-Array.
    """
    if isinstance(x, (float, int)):
        if x < 0:
            return 0.0
        elif x <= L:
            return H * (x / L)
        else:
            return H
    x = np.asarray(x)
    y = np.where(x < 0, 0.0, np.where(x <= L, H * (x / L), H))
    return y


def closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Nächstgelegenen Punkt von p auf dem Segment [a,b] berechnen."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return a.copy()
    t = float(np.dot(p - a, ab)) / denom
    t = max(0.0, min(1.0, t))
    return a + t * ab


def closest_point_on_polygon(p: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, float]:
    """Nächstgelegenen Punkt auf Polygon (als Punktfolge) zu p und den Abstand liefern."""
    best_pt = None
    best_d2 = float("inf")
    n = poly.shape[0]
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        q = closest_point_on_segment(p, a, b)
        d2 = float(np.sum((q - p) ** 2))
        if d2 < best_d2:
            best_d2 = d2
            best_pt = q
    return best_pt, float(np.sqrt(best_d2))


def segment_segment_closest_points(a0: np.ndarray, a1: np.ndarray,
                                   b0: np.ndarray, b1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Nächstgelegene Punkte zwischen zwei Segmenten A=[a0,a1], B=[b0,b1] und deren Abstand.
    Implementiert nach dem Standardverfahren (Dan Sunday's Algorithmus)."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    SMALL = 1e-12

    if D < SMALL:
        # Fast parallel: wähle s=0 und clamp t
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = (b * e - c * d)
        tN = (a * e - b * d)
        sD = D
        tD = D
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
            sD = 1.0
        elif -d > a:
            sN = sD
            sD = 1.0
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
            sD = 1.0
        elif (-d + b) > a:
            sN = sD
            sD = 1.0
        else:
            sN = (-d + b)
            sD = a

    sc = 0.0 if abs(sN) < SMALL else sN / sD
    tc = 0.0 if abs(tN) < SMALL else tN / tD
    pA = a0 + sc * u
    pB = b0 + tc * v
    dist = float(np.linalg.norm(pA - pB))
    return pA, pB, dist


def closest_distance_body_to_ground(body_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Minimale euklidische Distanz zwischen Karosserie-Polygonkanten und Boden-Grenzlinie.
    Boden-Grenzlinie: [X_MIN,0]->[0,0]->[L,H]->[X_MAX,H].
    Rückgabe: (Punkt_auf_Karosserie, Punkt_auf_Boden, Distanz)
    """
    ground_pts = np.array([[X_MIN, 0.0], [0.0, 0.0], [L, H], [X_MAX, H]], dtype=float)

    best_d = float("inf")
    best_pb = None
    best_pg = None

    n_body = body_xy.shape[0]
    for i in range(n_body):
        a0 = body_xy[i]
        a1 = body_xy[(i + 1) % n_body]
        for k in range(len(ground_pts) - 1):
            b0 = ground_pts[k]
            b1 = ground_pts[k + 1]
            pb, pg, d = segment_segment_closest_points(a0, a1, b0, b1)
            if d < best_d:
                best_d = d
                best_pb = pb
                best_pg = pg

    return best_pb, best_pg, best_d


def closest_distance_body_to_plateau(body_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Minimale euklidische Distanz zwischen Karosserie-Polygonkanten und der Plateau-Kante
    (vertikaler Anstieg bei x=L, y∈[0,H] und horizontale Oberkante y=H, x∈[L, X_MAX]).
    Rückgabe: (Punkt_auf_Karosserie, Punkt_auf_Plateau, Distanz)
    """
    segs = [
        (np.array([L, 0.0]), np.array([L, H])),      # vertikale Kante
        (np.array([L, H]), np.array([X_MAX, H])),    # horizontale Kante (Plateau-Oberseite)
    ]

    best_d = float("inf")
    best_pb = None
    best_pg = None

    n_body = body_xy.shape[0]
    for i in range(n_body):
        a0 = body_xy[i]
        a1 = body_xy[(i + 1) % n_body]
        for (b0, b1) in segs:
            pb, pg, d = segment_segment_closest_points(a0, a1, b0, b1)
            if d < best_d:
                best_d = d
                best_pb = pb
                best_pg = pg

    return best_pb, best_pg, best_d


class RampCarSim:
    def __init__(self):
        # Zustand
        self.wheelbase = WHEELBASE_INIT
        self.clearance = CLEARANCE_INIT
        self.playing = True
        # Start: hinter dem Rampenanfang, so dass beide Räder am Boden sind
        self.x_rear = -self.wheelbase - 0.5

        # Figure/Axes
        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        self.fig.canvas.manager.set_window_title("Rampe-Plateau Auto Simulation (Achsabstand einstellbar)")
        plt.subplots_adjust(left=0.07, right=0.98, bottom=0.30, top=0.92)

        # Boden/Rampe/Plateau zeichnen
        self._draw_ground()

        # Fahrzeug-Patches
        self.wheel_rear = Circle((0, 0), WHEEL_RADIUS, fill=False, lw=2.0, ec="#333")
        self.wheel_front = Circle((0, 0), WHEEL_RADIUS, fill=False, lw=2.0, ec="#333")
        self.body = Polygon([[0, 0], [0, 0], [0, 0], [0, 0]], closed=True, fc="#1f77b4", ec="#0d3a66", alpha=0.9)

        self.ax.add_patch(self.wheel_rear)
        self.ax.add_patch(self.wheel_front)
        self.ax.add_patch(self.body)

        # Plateau-Kantenabstand (Ecke bei (L,H) ist Teil der Kante)
        self.corner_point = np.array([L, H])
        (self.clearance_line,) = self.ax.plot([L, L], [H, H], color="#d62728", ls="--", lw=1.5)
        (self.corner_marker,) = self.ax.plot([L], [H], marker="o", color="#d62728", ms=5)

        # Bodenfreiheits-Linie (vertikal am minimalen Punkt)
        (self.ground_line,) = self.ax.plot([0, 0], [0, 0], color="#2ca02c", ls="--", lw=1.5)

        # Info-Text
        self.info_text = self.ax.text(
            0.02, 0.98,
            "",
            transform=self.ax.transAxes,
            va="top", ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999", alpha=0.8),
        )

        # Achsenformatierung
        self.ax.set_xlim(X_MIN, X_MAX)
        self.ax.set_ylim(Y_MIN, Y_MAX)
        self.ax.set_xlabel("Strecke x [m]")
        self.ax.set_ylabel("Höhe y [m]")
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.grid(True, alpha=0.25)
        self.ax.set_title("Auto fährt Rampe (0.25 m hoch, 3 m lang) auf ein 0.25 m Plateau")

        # UI-Elemente (Slider/Buttons)
        self._build_widgets()

        # Erster Render
        self._update_vehicle_patches()

        # Animation (Warnung bzgl. Cache vermeiden)
        self.anim = FuncAnimation(self.fig, self._tick, interval=int(1000 * DT), cache_frame_data=False)

    def _draw_ground(self):
        # Liniensegmente: Boden vor der Rampe, Rampe, Plateau
        self.ax.plot([X_MIN, 0], [0, 0], color="#444", lw=3)
        self.ax.plot([0, L], [0, H], color="#444", lw=3)
        self.ax.plot([L, X_MAX], [H, H], color="#444", lw=3)

        # Markierungen
        self.ax.axvline(0, color="#aaa", ls=":", lw=1)
        self.ax.axvline(L, color="#aaa", ls=":", lw=1)
        self.ax.text(0, -0.05, "0 m", ha="center", va="top", fontsize=9)
        self.ax.text(L, -0.05, f"{L:.1f} m", ha="center", va="top", fontsize=9)
        self.ax.text(L + 0.1, H + 0.02, f"Plateau {H:.2f} m", ha="left", va="bottom", fontsize=9)

    def _build_widgets(self):
        # Slider für Achsabstand
        ax_slider = self.fig.add_axes([0.18, 0.12, 0.70, 0.04])
        self.slider_wb = Slider(
            ax=ax_slider,
            label="Achsabstand [m]",
            valmin=WHEELBASE_MIN,
            valmax=WHEELBASE_MAX,
            valinit=self.wheelbase,
            valstep=0.01,
        )
        self.slider_wb.on_changed(self._on_wheelbase_changed)

        # Slider für Bodenfreiheit (Abstand Karosserie ↔ Achse entlang Normalen)
        ax_slider_h = self.fig.add_axes([0.18, 0.18, 0.70, 0.04])
        self.slider_clearance = Slider(
            ax=ax_slider_h,
            label="Bodenfreiheit [m]",
            valmin=CLEARANCE_MIN,
            valmax=CLEARANCE_MAX,
            valinit=self.clearance,
            valstep=0.01,
        )
        self.slider_clearance.on_changed(self._on_clearance_changed)

        # Play/Pause Button
        ax_play = self.fig.add_axes([0.18, 0.03, 0.12, 0.06])
        self.btn_play = Button(ax_play, "Pause")
        self.btn_play.on_clicked(self._on_toggle_play)

        # Reset Button
        ax_reset = self.fig.add_axes([0.32, 0.03, 0.12, 0.06])
        self.btn_reset = Button(ax_reset, "Reset")
        self.btn_reset.on_clicked(self._on_reset)

    def _on_wheelbase_changed(self, val):
        self.wheelbase = float(val)
        # Option: Rear-x beibehalten; Front-x passt sich automatisch an
        self._update_vehicle_patches()

    def _on_clearance_changed(self, val):
        self.clearance = float(val)
        self._update_vehicle_patches()

    def _on_toggle_play(self, event):
        self.playing = not self.playing
        self.btn_play.label.set_text("Play" if not self.playing else "Pause")

    def _on_reset(self, event):
        self.x_rear = -self.wheelbase - 0.5
        self.playing = True
        self.btn_play.label.set_text("Pause")
        self._update_vehicle_patches()

    def _tick(self, _frame):
        if self.playing:
            self.x_rear += SPEED * DT
            # Stoppe, wenn das Fahrzeug weit genug auf dem Plateau ist
            if self.x_rear > X_MAX - 2.0:
                self.playing = False
                self.btn_play.label.set_text("Play")
        self._update_vehicle_patches()

    def _update_vehicle_patches(self):
        # Radpositionen (Zentren)
        x_r = self.x_rear
        x_f = self.x_rear + self.wheelbase
        y_r = ground_height(x_r) + WHEEL_RADIUS
        y_f = ground_height(x_f) + WHEEL_RADIUS

        # Orientierung der Achse aus den Radzentren
        dx = x_f - x_r
        dy = y_f - y_r
        phi = np.arctan2(dy, dx) if dx != 0 else 0.0

        # Einheitsvektoren entlang (u) und normal (v) zur Achse
        c, s = np.cos(phi), np.sin(phi)
        u = np.array([c, s])
        v = np.array([-s, c])

        # Karosserie-Rechteck: Slider steuert vertikale Bodenfreiheit auf ebener Strecke
        # Offset entlang der Achs-Normalen so, dass auf ebenem Boden die vertikale
        # Bodenfreiheit (Unterkante → Boden) = self.clearance ist.
        offset_v = self.clearance - WHEEL_RADIUS
        base_r = np.array([x_r, y_r]) + v * offset_v
        base_f = np.array([x_f, y_f]) + v * offset_v
        top_f = base_f + v * BODY_THICKNESS
        top_r = base_r + v * BODY_THICKNESS
        body_xy = np.vstack([base_r, base_f, top_f, top_r])

        # Patches aktualisieren
        self.wheel_rear.center = (x_r, y_r)
        self.wheel_front.center = (x_f, y_f)
        self.body.set_xy(body_xy)

        # Plateau-Kantenabstand (min. Distanz Karosserie <-> Plateau-Kante)
        p_body, p_plat, plateau_clearance = closest_distance_body_to_plateau(body_xy)
        self.clearance_line.set_data([p_plat[0], p_body[0]], [p_plat[1], p_body[1]])

        # Minimale vertikale Bodenfreiheit entlang der unteren Karosseriekante
        n_samp = 80
        s_vals = np.linspace(0.0, 1.0, n_samp)
        under_pts = base_r[None, :] + (s_vals[:, None]) * (base_f - base_r)[None, :]
        gx = under_pts[:, 0]
        gy_ground = ground_height(gx)
        v_clearances = under_pts[:, 1] - gy_ground
        idx_min = int(np.argmin(v_clearances))
        c_pt = under_pts[idx_min]
        c_ground = np.array([gx[idx_min], gy_ground[idx_min]])
        self.ground_line.set_data([c_ground[0], c_pt[0]], [c_ground[1], c_pt[1]])

        # Info-Text
        self.info_text.set_text(
            f"Achsabstand: {self.wheelbase:.2f} m\n"
            f"Bodenfreiheit (Slider, eben): {self.clearance:.2f} m\n"
            f"Plateau-Kantenabstand: {plateau_clearance:.3f} m\n"
            f"Bodenfreiheit (min, vertikal): {v_clearances[idx_min]:.3f} m\n"
            f"x_hinten: {x_r:.2f} m, x_vorn: {x_f:.2f} m\n"
            f"phi: {np.degrees(phi):.1f}°"
        )


def main():
    sim = RampCarSim()
    plt.show()


if __name__ == "__main__":
    main()
