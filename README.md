# AUTOSENSE AI

A vehicle telemetry simulator and health-scoring demo built with FastAPI, SQLite, Scikit-learn, and vanilla JavaScript.

> **Disclaimer:** AUTOSENSE AI uses a `RandomForestClassifier` trained on a **synthetic telemetry dataset**. It is not validated for real vehicles and does not connect to physical OBD-II hardware. Use it for demos and learning only, not real diagnostics.

## Overview

AUTOSENSE AI monitors seven simulated or manually entered vehicle sensor parameters, scores deviations across engine, cooling, battery, and oil subsystems, and logs diagnostic snapshots to SQLite.

### Goals

1. Track seven vehicle parameters with physical units.
2. Stream simulated telemetry or replay drive-log CSVs, and accept manual readings.
3. Flag out-of-range readings across engine, cooling, battery, and oil subsystems.
4. Classify condition (`NORMAL`, `WARNING`, `CRITICAL`) with a trained model.
5. Compute an explainable `0-100` Vehicle Health Score (`Excellent`, `Good`, `Needs Attention`, `Critical`).
6. Surface inspection checklists based on which sensors triggered.
7. Store diagnostic history in SQLite and render charts in the browser UI.

## Features

- **Dashboard UI**: Dark-mode layout with a 4-zone subsystem diagram (Engine, Cooling, Battery, Oil).
- **Simulation & CSV Replay (`DEMO MODE`)**: Switch between `NORMAL`, `WARNING`, and `CRITICAL` simulated scenarios or replay frame-by-frame drive logs (`city_highway_trip.csv`, `cooling_degradation_trip.csv`, or an uploaded 7-column CSV).
- **Manual Diagnostics**: 7-parameter input form with scenario presets, `ANALYZE VEHICLE` inference, score penalty breakdown, and SQLite persistence.
- **Maintenance Advisory**: Subsystem inspection checklists tied to flagged parameters.
- **Analytics & Model Metrics**: SQLite-backed outcome counts plus held-out synthetic test metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, per-class breakdown, confusion matrix, and feature importances).
- **Diagnostic History**: Searchable and filterable table of past checks with a detail modal.
- **Offline Ready**: Chart.js and Lucide UMD bundles are stored in `frontend/vendor/`; everything runs locally without external API keys.

## Tech Stack

- **Frontend**: HTML5, CSS3, Vanilla JavaScript, Chart.js, Lucide Icons
- **Backend**: Python, FastAPI, Uvicorn, Pydantic
- **ML**: Scikit-learn (`RandomForestClassifier`), Pandas, NumPy, Joblib
- **Database**: SQLite (`backend/autosense.db`)

## Architecture

```
+-----------------------------------------------------------------------+
|                       AUTOSENSE AI FRONTEND                           |
|   HTML5 / CSS3 / JS  |  Chart.js Live Telemetry  |  4-Zone Car HUD    |
+-----------------------------------+-----------------------------------+
                                    | HTTP / JSON (Fetch API)
                                    v
+-----------------------------------------------------------------------+
|                        FASTAPI BACKEND (main.py)                      |
|  - Pydantic Validation (schemas.py)                                   |
|  - Telemetry Simulator (simulator.py) -> DEMO MODE synthetic stream   |
|  - ML Inference Engine (ml_model.py)  -> Cached vehicle_model.pkl     |
|  - Persistence Layer (database.py)    -> SQLite diagnostic_reports    |
+-----------------------------------------------------------------------+
```

### Project Structure

```text
autosense-ai/
├── backend/
│   ├── main.py
│   ├── ml_model.py
│   ├── database.py
│   ├── schemas.py
│   ├── simulator.py
│   ├── requirements.txt
│   ├── sample_logs/
│   │   ├── city_highway_trip.csv
│   │   └── cooling_degradation_trip.csv
│   └── models/
│       └── vehicle_model.pkl
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   └── vendor/
│       ├── chart.umd.min.js
│       └── lucide.min.js
├── README.md
└── run.bat
```

## Machine Learning Details

Implemented in `backend/ml_model.py`:

- **Input Features (7)**:
  1. `engine_temp` (°C) — Normal: `75.0 - 98.0 °C`
  2. `engine_rpm` (RPM) — Normal: `600 - 4000 RPM`
  3. `battery_voltage` (V) — Normal: `12.6 - 14.6 V`
  4. `engine_vibration` (mm/s) — Normal: `0.3 - 2.8 mm/s`
  5. `oil_pressure` (PSI) — Normal: `28.0 - 65.0 PSI`
  6. `coolant_temp` (°C) — Normal: `72.0 - 95.0 °C`
  7. `vehicle_speed` (km/h) — Normal: `0.0 - 120.0 km/h`
- **Synthetic Dataset**: Generates 4,500 samples across idle, city driving, highway cruise, moderate warnings, severe single-fault states, and multi-system critical states, adding sensor noise after ground-truth labeling.
- **Training & Split**: Stratified 80/20 `train_test_split` (`3,600` train / `900` test) with `RandomForestClassifier(n_estimators=180, max_depth=14, class_weight="balanced")`.
- **Persistence**: Saved to `backend/models/vehicle_model.pkl` via Joblib and loaded once at startup (`lifespan`).
- **Health Score (`0-100`)**: Combines per-sensor deviation penalties with model class probabilities (`90-100`: Excellent, `75-89`: Good, `50-74`: Needs Attention, `<50`: Critical).

## API Endpoints

Base URL: `http://127.0.0.1:8000` (Swagger UI at `/docs`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | App status, active scenario, and ML model load status |
| `GET` | `/api/vehicle/live` | Simulated telemetry or next Drive-Log CSV replay frame (`DEMO MODE`) |
| `POST` | `/api/vehicle/analyze` | Validate manual sensor inputs, run prediction, and save to SQLite |
| `POST` | `/api/vehicle/simulate` | Switch or trigger `NORMAL`, `WARNING`, or `CRITICAL` simulation |
| `GET` | `/api/vehicle/replays` | List built-in drive-log CSVs and active replay state |
| `POST` | `/api/vehicle/replay/start` | Start playback of a built-in drive-log CSV |
| `POST` | `/api/vehicle/replay/upload` | Validate and play a custom uploaded 7-column CSV drive log |
| `POST` | `/api/vehicle/snapshot` | Save the current simulation or replay frame to SQLite |
| `GET` | `/api/vehicle/history` | Get saved diagnostic history from SQLite (`?limit=50&condition=`) |
| `DELETE` | `/api/vehicle/history` | Clear stored diagnostic history records |
| `GET` | `/api/vehicle/stats` | Aggregated check counts and average health score |
| `GET` | `/api/model/metrics` | Held-out synthetic test evaluation metrics and feature importances |

## Setup & Running (Windows)

### Quick Start

Double-click `run.bat` or run it from PowerShell / Command Prompt:

```cmd
run.bat
```

`run.bat` checks dependencies, ensures `backend\models\vehicle_model.pkl` exists, starts FastAPI on `http://127.0.0.1:8000`, and opens `http://127.0.0.1:8000/dashboard/`.

### Manual Setup

```powershell
cd backend
pip install -r requirements.txt
python ml_model.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/dashboard/`.

## Limitations

- Trained on synthetic rule-based telemetry rather than real vehicle logs or OEM fault codes (DTCs).
- Does not connect to CAN bus, ELM327, or OBD-II adapters.
- Single-snapshot checks do not track long-term mechanical wear over time.

## Possible Next Steps

- ELM327 / OBD-II USB and Bluetooth adapter ingestion.
- Time-series anomaly detection (thermal trends and oil-pressure-vs-RPM curves).
- Multi-vehicle profiles and PDF/CSV report export.
