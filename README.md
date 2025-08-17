# Rampe-Plateau Auto-Simulation

Eine 2D-Simulation in Python: Ein Auto fährt eine 0,25 m hohe Rampe auf ein 0,25 m hohes Plateau. Der Achsabstand ist per Slider einstellbar.

Annahmen:
- Rampe startet bei x=0, steigt linear und erreicht bei x=3 m die Höhe 0,25 m.
- Ab x≥3 m bleibt der Boden auf 0,25 m (Plateau).
- Vor x<0: Bodenhöhe 0 m.
- Auto ist ein vereinfachtes 2D-Modell (2 Räder + Rechteck-Karosserie).

Hinweis: Falls „3 m“ als Rampenlänge (entlang der Schräge) statt als horizontale Länge gemeint ist, sag kurz Bescheid – ich passe das an.

## Voraussetzungen
- Python 3.10+

## Installation (empfohlen im virtuellen Environment)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Start
```bash
python ramp_platoon_sim.py
```

## Bedienung
- Slider „Achsabstand [m]“: Radstand einstellen
- „Pause“/„Play“: Animation stoppen/fortsetzen
- „Reset“: Fahrzeug hinter Rampenstart neu positionieren

## Dateien
- `ramp_platoon_sim.py` – Simulation (Matplotlib + Widgets)
- `requirements.txt` – Abhängigkeiten
