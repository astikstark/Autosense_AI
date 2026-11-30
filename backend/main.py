"""FastAPI application entry point for AUTOSENSE AI."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from database import (
    clear_diagnostic_history,
    get_dashboard_stats,
    get_diagnostic_history,
    init_db,
    save_diagnostic_report,
)
from ml_model import get_model_metrics, load_model_artifact, predict_vehicle_health
from schemas import (
    DashboardStats,
    DiagnosticResponse,
    HistoryRecord,
    ModelMetricsResponse,
    ReplayStartRequest,
    ReplayUploadRequest,
    SensorReadingInput,
    SimulateRequest,
)
from simulator import simulator


PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite storage and load pre-trained ML model once on startup."""
    init_db()
    load_model_artifact()
    yield


app = FastAPI(
    title="AUTOSENSE AI API",
    description=(
        "AI-Powered Intelligent Vehicle Health Monitoring and Predictive Maintenance "
        "demonstration backend using synthetic telemetry and RandomForestClassifier."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@app.get("/")
def get_application_status(request: Request) -> Any:
    """Redirect browsers to /dashboard/ while returning JSON status to API clients."""
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        return RedirectResponse(url="/dashboard/", status_code=307)

    model_loaded = False
    model_type = None
    try:
        metrics = get_model_metrics()
        model_loaded = True
        model_type = metrics.get("model_type")
    except Exception:
        model_loaded = False

    replay_state = simulator.get_replay_status()
    return {
        "status": "online",
        "application": "AUTOSENSE AI",
        "title": "AI-Powered Intelligent Vehicle Health Monitoring and Predictive Maintenance System",
        "version": "1.0.0",
        "demo_mode": True,
        "telemetry_mode": replay_state["mode"],
        "active_scenario": replay_state["active_scenario"],
        "replay_log_name": replay_state["replay_log_name"],
        "vehicle_id": simulator.vehicle_id,
        "model_loaded": model_loaded,
        "model_type": model_type,
        "dashboard_url": "/dashboard/",
        "timestamp": _utc_iso(),
    }


@app.get("/health")
def healthcheck() -> Dict[str, str]:
    """Lightweight healthcheck endpoint for cloud hosting platforms."""
    return {"status": "ok"}


@app.get("/api/vehicle/live", response_model=DiagnosticResponse)
def get_live_telemetry(
    scenario: Optional[str] = Query(
        default=None,
        description="Optional scenario override: NORMAL, WARNING, or CRITICAL",
    ),
    regime: Optional[str] = Query(
        default=None,
        description="Optional driving regime during NORMAL: idle, city, highway, or sport_load",
    ),
) -> Dict[str, Any]:
    """Return simulated vehicle telemetry or next Drive-Log CSV replay frame (DEMO MODE)."""
    try:
        mode, label, readings, replay_info = simulator.next_reading(
            scenario=scenario, regime=regime
        )
        prediction = predict_vehicle_health(readings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to generate live telemetry: {exc}"
        ) from exc

    return {
        "report_id": None,
        "timestamp": _utc_iso(),
        "vehicle_id": simulator.vehicle_id,
        "source": "drive_replay" if mode == "drive_replay" else "live_simulation",
        "scenario": label,
        "demo_mode": True,
        "replay_info": replay_info,
        "sensors": readings,
        "prediction": prediction,
    }


@app.get("/api/vehicle/replays")
def list_drive_replays() -> Dict[str, Any]:
    """List built-in OBD-II style drive-log CSVs and active replay state."""
    return {
        "logs": simulator.list_built_in_logs(),
        "status": simulator.get_replay_status(),
    }


@app.post("/api/vehicle/replay/start", response_model=DiagnosticResponse)
def start_built_in_drive_replay(payload: ReplayStartRequest) -> Dict[str, Any]:
    """Activate frame-by-frame playback of a built-in drive-log CSV."""
    try:
        readings, replay_info = simulator.start_built_in_replay(payload.log_name)
        prediction = predict_vehicle_health(readings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to start drive replay: {exc}"
        ) from exc

    return {
        "report_id": None,
        "timestamp": _utc_iso(),
        "vehicle_id": simulator.vehicle_id,
        "source": "drive_replay",
        "scenario": replay_info["log_name"],
        "demo_mode": True,
        "replay_info": replay_info,
        "sensors": readings,
        "prediction": prediction,
    }


@app.post("/api/vehicle/replay/upload", response_model=DiagnosticResponse)
def upload_custom_drive_replay(payload: ReplayUploadRequest) -> Dict[str, Any]:
    """Validate and stream a custom uploaded 7-parameter CSV drive log."""
    try:
        readings, replay_info = simulator.start_custom_replay(
            payload.filename, payload.csv_content
        )
        prediction = predict_vehicle_health(readings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load uploaded drive CSV: {exc}"
        ) from exc

    return {
        "report_id": None,
        "timestamp": _utc_iso(),
        "vehicle_id": simulator.vehicle_id,
        "source": "drive_replay",
        "scenario": replay_info["log_name"],
        "demo_mode": True,
        "replay_info": replay_info,
        "sensors": readings,
        "prediction": prediction,
    }


@app.post("/api/vehicle/snapshot", response_model=DiagnosticResponse)
def save_current_telemetry_snapshot() -> Dict[str, Any]:
    """Persist the currently displayed HIL simulation or Drive-Log replay frame to SQLite."""
    mode, label, readings, replay_info = simulator.current_snapshot()
    timestamp = _utc_iso()
    source = "drive_replay" if mode == "drive_replay" else "scenario_simulation"
    try:
        prediction = predict_vehicle_health(readings)
        report_id = save_diagnostic_report(
            timestamp=timestamp,
            vehicle_id=simulator.vehicle_id,
            source=source,
            scenario=label,
            sensors=readings,
            prediction=prediction,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to save diagnostic snapshot: {exc}"
        ) from exc

    return {
        "report_id": report_id,
        "timestamp": timestamp,
        "vehicle_id": simulator.vehicle_id,
        "source": source,
        "scenario": label,
        "demo_mode": True,
        "replay_info": replay_info,
        "sensors": readings,
        "prediction": prediction,
    }


@app.post("/api/vehicle/analyze", response_model=DiagnosticResponse)
def analyze_vehicle_sensors(payload: SensorReadingInput) -> Dict[str, Any]:
    """Analyze manually entered sensor readings, run ML prediction, and store report."""
    readings = payload.model_dump()
    timestamp = _utc_iso()

    try:
        prediction = predict_vehicle_health(readings)
        report_id = save_diagnostic_report(
            timestamp=timestamp,
            vehicle_id=simulator.vehicle_id,
            source="manual_input",
            scenario=None,
            sensors=readings,
            prediction=prediction,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Diagnostic analysis failed: {exc}"
        ) from exc

    return {
        "report_id": report_id,
        "timestamp": timestamp,
        "vehicle_id": simulator.vehicle_id,
        "source": "manual_input",
        "scenario": None,
        "demo_mode": True,
        "sensors": readings,
        "prediction": prediction,
    }


@app.post("/api/vehicle/simulate", response_model=DiagnosticResponse)
def simulate_vehicle_scenario(
    payload: Optional[SimulateRequest] = Body(default=None),
    scenario: Optional[str] = Query(
        default=None, description="Optional scenario query parameter"
    ),
) -> Dict[str, Any]:
    """Trigger a simulated scenario reading, evaluate with ML, and optionally log."""
    req = payload or SimulateRequest()
    target_scenario = (scenario or req.scenario or simulator.scenario).upper()

    try:
        readings = simulator.set_scenario(target_scenario)
        prediction = predict_vehicle_health(readings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Simulation failed: {exc}"
        ) from exc

    timestamp = _utc_iso()
    report_id: Optional[int] = None
    if req.save_to_history:
        try:
            report_id = save_diagnostic_report(
                timestamp=timestamp,
                vehicle_id=simulator.vehicle_id,
                source="scenario_simulation",
                scenario=target_scenario,
                sensors=readings,
                prediction=prediction,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Failed to persist simulated report: {exc}"
            ) from exc

    return {
        "report_id": report_id,
        "timestamp": timestamp,
        "vehicle_id": simulator.vehicle_id,
        "source": "scenario_simulation",
        "scenario": target_scenario,
        "demo_mode": True,
        "sensors": readings,
        "prediction": prediction,
    }


@app.get("/api/vehicle/history", response_model=List[HistoryRecord])
def read_diagnostic_history(
    limit: int = Query(default=50, ge=1, le=200),
    condition: Optional[str] = Query(default=None),
) -> List[Dict[str, Any]]:
    """Return previous diagnostic reports persisted in SQLite."""
    normalized = condition.upper() if condition else None
    if normalized and normalized not in ("NORMAL", "WARNING", "CRITICAL"):
        raise HTTPException(
            status_code=400,
            detail="Invalid condition filter. Expected NORMAL, WARNING, or CRITICAL.",
        )
    try:
        return get_diagnostic_history(limit=limit, condition=normalized)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to read diagnostic history: {exc}"
        ) from exc


@app.delete("/api/vehicle/history")
def delete_diagnostic_history() -> Dict[str, Any]:
    """Clear stored diagnostic history records (demo reset)."""
    try:
        deleted_count = clear_diagnostic_history()
        return {"status": "cleared", "deleted_records": deleted_count}
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to clear history: {exc}"
        ) from exc


@app.get("/api/vehicle/stats", response_model=DashboardStats)
def read_dashboard_stats() -> Dict[str, Any]:
    """Return aggregated diagnostic counts and health score summary."""
    try:
        return get_dashboard_stats()
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load dashboard stats: {exc}"
        ) from exc


@app.get("/api/model/metrics", response_model=ModelMetricsResponse)
def read_model_metrics() -> Dict[str, Any]:
    """Return held-out synthetic test evaluation metrics for the loaded ML model."""
    try:
        return get_model_metrics()
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load model metrics: {exc}"
        ) from exc


if FRONTEND_DIR.exists():
    app.mount(
        "/dashboard",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="dashboard",
    )
