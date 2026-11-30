# AUTOSENSE AI

**AI-Powered Intelligent Vehicle Health Monitoring and Predictive Maintenance System (MVP)**

> **IMPORTANT DEMONSTRATION DISCLAIMER:**
> AUTOSENSE AI uses a lightweight demonstration `RandomForestClassifier` trained exclusively on a **synthetic vehicle telemetry dataset**. It is **not** a clinically, mechanically, or OEM-validated failure prediction model and does not connect to physical OBD-II vehicle hardware. Diagnostic results and maintenance guidance are intended strictly for educational and demonstration purposes and should never replace inspection by a certified automotive technician.

---

## 1. Problem Statement

Vehicle owners frequently discover mechanical or electrical faults only after a component degrades severely or fails completely. Conventional maintenance schedules rely on fixed mileage or time intervals and manual inspections, which can miss early warning deviations in thermal load, lubrication pressure, charging voltage, or engine vibration.

AUTOSENSE AI demonstrates how continuous sensor telemetry monitoring, explainable threshold scoring, and lightweight machine learning classification can surface early warning signs and preventive inspection guidance before minor anomalies escalate.

## 2. Core Objectives

1. Monitor seven key vehicle operating parameters with clear physical units.
2. Analyse real-time simulated and manually entered sensor telemetry.
3. Detect abnormal parameter deviations across engine, cooling, battery, and oil subsystems.
4. Classify overall vehicle condition (`NORMAL`, `WARNING`, `CRITICAL`) with a trained ML model.
5. Derive an explainable `0–100` Vehicle Health Score (`Excellent`, `Good`, `Needs Attention`, `Critical`).
6. Provide preventive inspection recommendations (without claiming verified diagnosis or prescribing blind part replacement).
7. Persist diagnostic history in SQLite and present live analytics via an automotive cockpit UI.

## 3. Features

- **Futuristic Automotive HUD Cockpit**: Dark-mode diagnostic interface inspired by modern digital instrument clusters, with a 4-zone vehicle subsystem schematic (Engine, Cooling, Battery, Oil).
- **HIL Fault Injection & Drive-Log Replay (`DEMO MODE`)**: Supports both instant **NORMAL / WARNING / CRITICAL** fault-injection simulation AND frame-by-frame **Drive-Log CSV Replay** (built-in multi-stage trips `city_highway_trip.csv` & `cooling_degradation_trip.csv` plus custom 7-column **CSV Upload**) for hardware-free hackathon testing.
- **Manual Vehicle Diagnostics**: Validated 7-parameter input form with quick scenario preset fillers, `ANALYZE VEHICLE` ML inference, explainable score penalty breakdown, and automatic SQLite logging.
- **Predictive Maintenance Advisory**: Subsystem-level preventive inspection checklists aligned with detected sensor anomalies.
- **Analytics & Honest Model Metrics**: SQLite-backed diagnostic outcome totals and held-out synthetic test evaluation metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, per-class breakdown, confusion matrix, and feature importances).
- **Diagnostic History**: Searchable/filterable table of persisted reports with a detailed inspection modal.
- **100% Offline Capable**: Chart.js and Lucide UMD scripts are bundled locally under `frontend/vendor/`, and all ML/API/DB execution runs locally with zero paid APIs or external keys.

## 4. Technology Stack

- **Frontend**: HTML5, CSS3, Vanilla JavaScript, Chart.js (local bundle), Lucide Icons (local bundle)
- **Backend**: Python, FastAPI, Uvicorn, Pydantic
- **Machine Learning**: Scikit-learn (`RandomForestClassifier`), Pandas, NumPy, Joblib
- **Database**: SQLite (`backend/autosense.db`)

## 5. System Architecture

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

## 6. Machine Learning Explanation

Implemented in `backend/ml_model.py`:

- **Monitored Features (7)**:
  1. `engine_temp` (°C) — Normal: `75.0 – 98.0 °C`
  2. `engine_rpm` (RPM) — Normal: `600 – 4000 RPM`
  3. `battery_voltage` (V) — Normal: `12.6 – 14.6 V`
  4. `engine_vibration` (mm/s) — Normal: `0.3 – 2.8 mm/s`
  5. `oil_pressure` (PSI) — Normal: `28.0 – 65.0 PSI`
  6. `coolant_temp` (°C) — Normal: `72.0 – 95.0 °C`
  7. `vehicle_speed` (km/h) — Normal: `0.0 – 120.0 km/h`
- **Synthetic Dataset Construction**: Generates 4,500 physically coherent samples across idle, city driving, highway cruise, single-fault warnings, severe single-fault critical states, and compound multi-system critical failures, with realistic transducer measurement noise added after ground-truth labeling.
- **Training & Split**: Stratified 80/20 `train_test_split` (`3,600` train / `900` test samples) using `RandomForestClassifier(n_estimators=180, max_depth=14, class_weight="balanced")`.
- **Persistence**: Serialized once to `backend/models/vehicle_model.pkl` via Joblib and loaded into memory at backend startup (`lifespan`), never retrained on API requests.
- **Health Score (`0–100`)**: Combines transparent per-sensor deviation penalties with ML class probability risk weighting (`90–100`: Excellent, `75–89`: Good, `50–74`: Needs Attention, `<50`: Critical).

## 7. API Documentation

Base URL: `http://127.0.0.1:8000` (Interactive Swagger UI at `/docs`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Application status, active scenario, and ML model load status |
| `GET` | `/api/vehicle/live` | Simulated HIL telemetry or next Drive-Log CSV replay frame (`DEMO MODE`) |
| `POST` | `/api/vehicle/analyze` | Validate manual sensor inputs, run ML prediction, and save to SQLite |
| `POST` | `/api/vehicle/simulate` | Switch/trigger `NORMAL`, `WARNING`, or `CRITICAL` HIL scenario simulation |
| `GET` | `/api/vehicle/replays` | List built-in drive-log CSVs and active replay state |
| `POST` | `/api/vehicle/replay/start` | Start frame-by-frame playback of a built-in drive-log CSV |
| `POST` | `/api/vehicle/replay/upload` | Validate and play a custom uploaded 7-column CSV drive log |
| `POST` | `/api/vehicle/snapshot` | Save the current HIL simulation or Drive-Log replay frame to SQLite |
| `GET` | `/api/vehicle/history` | Retrieve persisted diagnostic history from SQLite (`?limit=50&condition=`) |
| `DELETE` | `/api/vehicle/history` | Clear stored demo diagnostic history records |
| `GET` | `/api/vehicle/stats` | Aggregated diagnostic check counts and average health score |
| `GET` | `/api/model/metrics` | Held-out synthetic test evaluation metrics and feature importances |

## 8. Installation & Execution (Windows)

### Quick Start (Recommended)

Double-click **`run.bat`** or execute from PowerShell / Command Prompt:

```cmd
run.bat
```

`run.bat` verifies dependencies, ensures `backend\models\vehicle_model.pkl` is trained, starts FastAPI on `http://127.0.0.1:8000`, and automatically opens the dashboard at **`http://127.0.0.1:8000/dashboard/`**.

### Manual Execution

```powershell
cd C:\Users\astik\.gemini\antigravity\scratch\autosense-ai\backend
pip install -r requirements.txt
python ml_model.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open **`http://127.0.0.1:8000/dashboard/`** in any modern browser.

## 9. Limitations

- Trained on synthetic rules-derived telemetry rather than real vehicle fleet failure logs or OEM fault codes (DTCs).
- Does not interface with physical CAN bus / ELM327 / OBD-II hardware adapters.
- Single-snapshot sensor analysis does not capture long-term mechanical wear trends across thousands of kilometers.

## 10. Future Improvements

- Real OBD-II / ELM327 USB & Bluetooth adapter ingestion service.
- Time-series anomaly detection (rolling thermal gradient and oil-pressure-vs-RPM curve modeling).
- Multi-vehicle fleet profiles and exportable PDF/CSV inspection reports.
