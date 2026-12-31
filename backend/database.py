"""SQLite persistence layer for AUTOSENSE AI diagnostic reports."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = (
    Path("/tmp/autosense.db")
    if os.environ.get("VERCEL")
    else BASE_DIR / "autosense.db"
)


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


_INITIALIZED_DBS: set[str] = set()


def _ensure_db(db_path: Path = DB_PATH) -> None:
    key = str(db_path)
    if key not in _INITIALIZED_DBS:
        init_db(db_path)


def _resolve_db_path(db_path: Optional[Path] = None) -> Path:
    return db_path if db_path is not None else DB_PATH


@contextmanager
def _managed_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    conn = _get_connection(_resolve_db_path(db_path))
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create database tables if they do not already exist."""
    target = _resolve_db_path(db_path)
    with _managed_connection(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS diagnostic_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                vehicle_id TEXT NOT NULL,
                source TEXT NOT NULL,
                scenario TEXT,
                engine_temp REAL NOT NULL,
                engine_rpm REAL NOT NULL,
                battery_voltage REAL NOT NULL,
                engine_vibration REAL NOT NULL,
                oil_pressure REAL NOT NULL,
                coolant_temp REAL NOT NULL,
                vehicle_speed REAL NOT NULL,
                health_score INTEGER NOT NULL,
                health_grade TEXT NOT NULL,
                condition TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                abnormal_parameters_json TEXT NOT NULL,
                possible_causes_json TEXT NOT NULL,
                recommended_actions_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_reports_timestamp
            ON diagnostic_reports (id DESC)
            """
        )
        conn.commit()
    _INITIALIZED_DBS.add(str(target))


def save_diagnostic_report(
    *,
    timestamp: str,
    vehicle_id: str,
    source: str,
    scenario: Optional[str],
    sensors: Dict[str, float],
    prediction: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> int:
    """Insert a diagnostic report into SQLite and return its row ID."""
    target = _resolve_db_path(db_path)
    _ensure_db(target)
    with _managed_connection(target) as conn:
        cursor = conn.execute(
            """
            INSERT INTO diagnostic_reports (
                timestamp, vehicle_id, source, scenario,
                engine_temp, engine_rpm, battery_voltage, engine_vibration,
                oil_pressure, coolant_temp, vehicle_speed,
                health_score, health_grade, condition, confidence,
                probabilities_json, abnormal_parameters_json,
                possible_causes_json, recommended_actions_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                vehicle_id,
                source,
                scenario,
                float(sensors["engine_temp"]),
                float(sensors["engine_rpm"]),
                float(sensors["battery_voltage"]),
                float(sensors["engine_vibration"]),
                float(sensors["oil_pressure"]),
                float(sensors["coolant_temp"]),
                float(sensors["vehicle_speed"]),
                int(prediction["health_score"]),
                str(prediction["health_grade"]),
                str(prediction["condition"]),
                float(prediction["confidence"]),
                json.dumps(prediction["probabilities"]),
                json.dumps(prediction["abnormal_parameters"]),
                json.dumps(prediction["possible_causes"]),
                json.dumps(prediction["recommended_actions"]),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "timestamp": row["timestamp"],
        "vehicle_id": row["vehicle_id"],
        "source": row["source"],
        "scenario": row["scenario"],
        "health_score": row["health_score"],
        "health_grade": row["health_grade"],
        "condition": row["condition"],
        "confidence": row["confidence"],
        "sensors": {
            "engine_temp": row["engine_temp"],
            "engine_rpm": row["engine_rpm"],
            "battery_voltage": row["battery_voltage"],
            "engine_vibration": row["engine_vibration"],
            "oil_pressure": row["oil_pressure"],
            "coolant_temp": row["coolant_temp"],
            "vehicle_speed": row["vehicle_speed"],
        },
        "probabilities": json.loads(row["probabilities_json"]),
        "abnormal_parameters": json.loads(row["abnormal_parameters_json"]),
        "possible_causes": json.loads(row["possible_causes_json"]),
        "recommended_actions": json.loads(row["recommended_actions_json"]),
    }


def get_diagnostic_history(
    limit: int = 50,
    condition: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve saved diagnostic reports ordered newest-first."""
    target = _resolve_db_path(db_path)
    _ensure_db(target)
    with _managed_connection(target) as conn:
        if condition and condition in ("NORMAL", "WARNING", "CRITICAL"):
            rows = conn.execute(
                """
                SELECT * FROM diagnostic_reports
                WHERE condition = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (condition, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM diagnostic_reports
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_dashboard_stats(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute aggregated dashboard statistics from persisted SQLite records."""
    target = _resolve_db_path(db_path)
    _ensure_db(target)
    with _managed_connection(target) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_checks,
                SUM(CASE WHEN condition = 'NORMAL' THEN 1 ELSE 0 END) AS normal_count,
                SUM(CASE WHEN condition = 'WARNING' THEN 1 ELSE 0 END) AS warning_count,
                SUM(CASE WHEN condition = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_count,
                AVG(health_score) AS avg_score
            FROM diagnostic_reports
            """
        ).fetchone()

        latest = conn.execute(
            """
            SELECT condition, health_score, timestamp
            FROM diagnostic_reports
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

    total_checks = int(agg["total_checks"] or 0)
    return {
        "total_checks": total_checks,
        "normal_count": int(agg["normal_count"] or 0),
        "warning_count": int(agg["warning_count"] or 0),
        "critical_count": int(agg["critical_count"] or 0),
        "average_health_score": round(float(agg["avg_score"]), 1)
        if agg["avg_score"] is not None
        else None,
        "latest_condition": latest["condition"] if latest else None,
        "latest_health_score": int(latest["health_score"]) if latest else None,
        "latest_timestamp": latest["timestamp"] if latest else None,
        "demo_mode": True,
    }


def clear_diagnostic_history(db_path: Optional[Path] = None) -> int:
    """Remove all stored diagnostic records (demo reset utility)."""
    target = _resolve_db_path(db_path)
    _ensure_db(target)
    with _managed_connection(target) as conn:
        cursor = conn.execute("DELETE FROM diagnostic_reports")
        conn.commit()
        return int(cursor.rowcount)
