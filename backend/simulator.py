"""Vehicle sensor telemetry simulator & drive-log replay engine for AUTOSENSE AI.

Supports two software-only verification modes (no physical OBD-II dongle needed):
1. HIL Fault Injection (`hil_simulation`): Smooth synthetic telemetry for NORMAL,
   WARNING, and CRITICAL operating regimes.
2. Drive-Log Replay (`drive_replay`): Frame-by-frame playback of built-in or
   user-uploaded CSV drive logs through the ML diagnostic pipeline.
"""

from __future__ import annotations

import csv
import io
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


SAMPLE_LOGS_DIR = Path(__file__).resolve().parent / "sample_logs"

REQUIRED_CSV_COLUMNS: Tuple[str, ...] = (
    "engine_temp",
    "engine_rpm",
    "battery_voltage",
    "engine_vibration",
    "oil_pressure",
    "coolant_temp",
    "vehicle_speed",
)

CSV_FIELD_LIMITS: Dict[str, Tuple[float, float]] = {
    "engine_temp": (20.0, 160.0),
    "engine_rpm": (0.0, 8500.0),
    "battery_voltage": (6.0, 18.0),
    "engine_vibration": (0.0, 20.0),
    "oil_pressure": (0.0, 120.0),
    "coolant_temp": (20.0, 150.0),
    "vehicle_speed": (0.0, 260.0),
}

BUILT_IN_LOG_DESCRIPTIONS: Dict[str, str] = {
    "city_highway_trip.csv": "City-to-Highway Cruise (Healthy 30-frame trip)",
    "cooling_degradation_trip.csv": "Progressive Cooling Fault (Normal -> Warning -> Critical)",
}

SCENARIO_BASELINES: Dict[str, Dict[str, tuple[float, float, float, float]]] = {
    # field: (target_center, step_jitter, min_bound, max_bound)
    "NORMAL": {
        "engine_temp": (89.5, 0.8, 84.0, 95.0),
        "engine_rpm": (2150.0, 95.0, 1450.0, 2900.0),
        "battery_voltage": (13.9, 0.08, 13.5, 14.3),
        "engine_vibration": (1.35, 0.14, 0.7, 2.1),
        "oil_pressure": (44.0, 1.2, 36.0, 54.0),
        "coolant_temp": (85.5, 0.7, 80.0, 91.0),
        "vehicle_speed": (64.0, 3.2, 42.0, 92.0),
    },
    "WARNING": {
        # Moderate thermal overload (engine + cooling warning) while battery, oil & vibration stay nominal
        "engine_temp": (103.2, 0.8, 99.5, 106.8),
        "engine_rpm": (2750.0, 110.0, 2250.0, 3350.0),
        "battery_voltage": (13.85, 0.07, 13.4, 14.3),
        "engine_vibration": (1.85, 0.14, 1.2, 2.45),
        "oil_pressure": (36.5, 1.1, 31.0, 44.0),
        "coolant_temp": (99.1, 0.7, 96.0, 102.8),
        "vehicle_speed": (74.0, 3.0, 56.0, 92.0),
    },
    "CRITICAL": {
        "engine_temp": (118.5, 1.3, 111.0, 127.0),
        "engine_rpm": (4950.0, 180.0, 4200.0, 5950.0),
        "battery_voltage": (11.15, 0.12, 10.4, 11.65),
        "engine_vibration": (7.1, 0.35, 5.6, 8.9),
        "oil_pressure": (13.2, 0.8, 8.5, 16.8),
        "coolant_temp": (114.0, 1.2, 107.5, 122.0),
        "vehicle_speed": (104.0, 4.0, 82.0, 132.0),
    },
}

# Realistic driving profiles used when HIL scenario is NORMAL
DRIVING_REGIME_BASELINES: Dict[str, Dict[str, tuple[float, float, float, float]]] = {
    "idle": {
        "engine_temp": (86.0, 0.4, 83.0, 90.0),
        "engine_rpm": (790.0, 22.0, 710.0, 880.0),
        "battery_voltage": (13.75, 0.05, 13.4, 14.1),
        "engine_vibration": (0.78, 0.06, 0.55, 1.1),
        "oil_pressure": (32.5, 0.7, 29.5, 36.5),
        "coolant_temp": (82.2, 0.4, 79.0, 86.0),
        "vehicle_speed": (0.0, 0.0, 0.0, 0.0),
    },
    "city": {
        "engine_temp": (89.5, 0.7, 85.0, 94.0),
        "engine_rpm": (2100.0, 110.0, 1400.0, 2800.0),
        "battery_voltage": (13.92, 0.06, 13.5, 14.3),
        "engine_vibration": (1.28, 0.12, 0.8, 1.85),
        "oil_pressure": (42.5, 1.1, 35.0, 50.0),
        "coolant_temp": (85.6, 0.6, 81.0, 90.0),
        "vehicle_speed": (46.0, 3.5, 22.0, 65.0),
    },
    "highway": {
        "engine_temp": (92.5, 0.6, 88.5, 96.0),
        "engine_rpm": (2780.0, 90.0, 2300.0, 3300.0),
        "battery_voltage": (14.08, 0.05, 13.7, 14.4),
        "engine_vibration": (1.68, 0.11, 1.15, 2.2),
        "oil_pressure": (48.5, 1.0, 41.0, 56.0),
        "coolant_temp": (88.4, 0.6, 84.5, 92.0),
        "vehicle_speed": (96.0, 2.8, 76.0, 114.0),
    },
    "sport_load": {
        "engine_temp": (95.4, 0.6, 92.0, 97.6),
        "engine_rpm": (3680.0, 120.0, 3150.0, 3950.0),
        "battery_voltage": (14.15, 0.06, 13.8, 14.45),
        "engine_vibration": (2.25, 0.14, 1.75, 2.65),
        "oil_pressure": (54.5, 1.2, 47.0, 62.0),
        "coolant_temp": (91.2, 0.6, 88.0, 94.0),
        "vehicle_speed": (112.0, 2.5, 96.0, 118.5),
    },
}


def parse_drive_log_csv(csv_text: str) -> List[Dict[str, float]]:
    """Parse and validate a 7-parameter CSV drive log into telemetry frames."""
    cleaned = csv_text.strip()
    if not cleaned:
        raise ValueError("CSV file is empty.")

    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValueError("CSV header row is missing.")

    normalized_headers = {h.strip().lower(): h for h in reader.fieldnames if h}
    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in normalized_headers]
    if missing:
        raise ValueError(
            f"Missing required CSV columns: {', '.join(missing)}. "
            f"Expected: {', '.join(REQUIRED_CSV_COLUMNS)}"
        )

    frames: List[Dict[str, float]] = []
    for row_idx, raw_row in enumerate(reader, start=2):
        if len(frames) >= 1000:
            break
        frame: Dict[str, float] = {}
        for col in REQUIRED_CSV_COLUMNS:
            raw_val = (raw_row.get(normalized_headers[col]) or "").strip()
            try:
                val = float(raw_val)
            except ValueError as exc:
                raise ValueError(
                    f"Row {row_idx}, column '{col}': invalid numeric value '{raw_val}'."
                ) from exc
            low, high = CSV_FIELD_LIMITS[col]
            if val < low or val > high:
                raise ValueError(
                    f"Row {row_idx}, column '{col}': {val} out of valid range [{low}, {high}]."
                )
            frame[col] = val
        frames.append(frame)

    if not frames:
        raise ValueError("CSV contains headers but zero telemetry rows.")
    return frames


class VehicleTelemetrySimulator:
    """Thread-safe stateful telemetry generator supporting HIL simulation and CSV replay."""

    def __init__(self, vehicle_id: str = "DEMO-AS-2026-01") -> None:
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(2026)
        self.vehicle_id = vehicle_id
        self.mode = "hil_simulation"  # "hil_simulation" | "drive_replay"
        self.scenario = "NORMAL"
        self.regime = "city"
        self._state = self._sample_fresh_state("NORMAL", "city")
        self._replay_name: Optional[str] = None
        self._replay_frames: List[Dict[str, float]] = []
        self._replay_index: int = 0

    def _get_specs(
        self, scenario: str, regime: Optional[str] = None
    ) -> Dict[str, tuple[float, float, float, float]]:
        if scenario == "NORMAL" and regime and regime in DRIVING_REGIME_BASELINES:
            return DRIVING_REGIME_BASELINES[regime]
        return SCENARIO_BASELINES[scenario]

    def _sample_fresh_state(
        self, scenario: str, regime: Optional[str] = None
    ) -> Dict[str, float]:
        specs = self._get_specs(scenario, regime)
        state: Dict[str, float] = {}
        for field, (center, jitter, low, high) in specs.items():
            val = center + float(self._rng.normal(0.0, jitter))
            state[field] = self._round_field(field, float(np.clip(val, low, high)))
        return state

    @staticmethod
    def _round_field(field: str, value: float) -> float:
        if field in ("engine_rpm", "vehicle_speed"):
            return round(value, 1)
        if field in ("battery_voltage", "engine_vibration"):
            return round(value, 2)
        return round(value, 1)

    def list_built_in_logs(self) -> List[Dict[str, Any]]:
        """List available built-in CSV drive logs."""
        logs: List[Dict[str, Any]] = []
        if SAMPLE_LOGS_DIR.exists():
            for csv_path in sorted(SAMPLE_LOGS_DIR.glob("*.csv")):
                try:
                    frames = parse_drive_log_csv(csv_path.read_text(encoding="utf-8"))
                    frame_count = len(frames)
                except Exception:
                    frame_count = 0
                logs.append(
                    {
                        "name": csv_path.name,
                        "description": BUILT_IN_LOG_DESCRIPTIONS.get(
                            csv_path.name, csv_path.stem.replace("_", " ").title()
                        ),
                        "frames": frame_count,
                    }
                )
        return logs

    def get_replay_status(self) -> Dict[str, Any]:
        """Return active telemetry mode and replay frame metadata."""
        with self._lock:
            return {
                "mode": self.mode,
                "active_scenario": self.scenario,
                "replay_log_name": self._replay_name,
                "replay_frame": (
                    (self._replay_index - 1) % len(self._replay_frames) + 1
                    if self.mode == "drive_replay" and self._replay_frames
                    else None
                ),
                "replay_total_frames": (
                    len(self._replay_frames) if self.mode == "drive_replay" else None
                ),
            }

    def start_built_in_replay(self, log_name: str) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Load a built-in drive-log CSV from backend/sample_logs and emit frame 1."""
        safe_name = Path(log_name).name
        target = SAMPLE_LOGS_DIR / safe_name
        if not target.exists() or target.suffix.lower() != ".csv":
            raise ValueError(f"Built-in drive log not found: {safe_name}")
        frames = parse_drive_log_csv(target.read_text(encoding="utf-8"))
        return self._activate_replay(safe_name, frames)

    def start_custom_replay(
        self, filename: str, csv_text: str
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Validate user-uploaded CSV drive log and activate frame-by-frame replay."""
        safe_name = Path(filename or "uploaded_drive.csv").name
        frames = parse_drive_log_csv(csv_text)
        return self._activate_replay(safe_name, frames)

    def _activate_replay(
        self, log_name: str, frames: List[Dict[str, float]]
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        with self._lock:
            self.mode = "drive_replay"
            self._replay_name = log_name
            self._replay_frames = frames
            self._replay_index = 1
            first_frame = dict(frames[0])
            self._state = first_frame
            info = {
                "mode": "drive_replay",
                "log_name": log_name,
                "frame": 1,
                "total_frames": len(frames),
            }
            return first_frame, info

    def set_scenario(self, scenario: str, regime: Optional[str] = None) -> Dict[str, float]:
        """Switch back to HIL simulation scenario and generate immediate fresh readings."""
        norm_scenario = scenario.upper()
        if norm_scenario not in SCENARIO_BASELINES:
            raise ValueError(f"Unsupported simulation scenario: {scenario}")
        if regime is not None:
            norm_regime = regime.lower()
            if norm_regime not in DRIVING_REGIME_BASELINES:
                raise ValueError(f"Unsupported driving regime: {regime}")
            self.regime = norm_regime

        with self._lock:
            self.mode = "hil_simulation"
            self._replay_name = None
            self._replay_frames = []
            self._replay_index = 0
            self.scenario = norm_scenario
            self._state = self._sample_fresh_state(norm_scenario, self.regime)
            return dict(self._state)

    def current_snapshot(self) -> Tuple[str, Optional[str], Dict[str, float], Optional[Dict[str, Any]]]:
        """Return the currently displayed telemetry frame without advancing."""
        with self._lock:
            if self.mode == "drive_replay" and self._replay_frames:
                idx = (self._replay_index - 1) % len(self._replay_frames)
                info = {
                    "mode": "drive_replay",
                    "log_name": self._replay_name,
                    "frame": idx + 1,
                    "total_frames": len(self._replay_frames),
                }
                return "drive_replay", self._replay_name, dict(self._state), info
            return "hil_simulation", self.scenario, dict(self._state), None

    def next_reading(
        self, scenario: Optional[str] = None, regime: Optional[str] = None
    ) -> Tuple[str, Optional[str], Dict[str, float], Optional[Dict[str, Any]]]:
        """Advance telemetry: either next Drive-Log frame or smooth HIL random walk."""
        with self._lock:
            if regime is not None:
                norm_regime = regime.lower()
                if norm_regime not in DRIVING_REGIME_BASELINES:
                    raise ValueError(f"Unsupported driving regime: {regime}")
                self.regime = norm_regime

            if scenario is not None:
                norm_scenario = scenario.upper()
                if norm_scenario not in SCENARIO_BASELINES:
                    raise ValueError(f"Unsupported simulation scenario: {scenario}")
                self.mode = "hil_simulation"
                self._replay_name = None
                self._replay_frames = []
                self._replay_index = 0
                if norm_scenario != self.scenario:
                    self.scenario = norm_scenario
                    self._state = self._sample_fresh_state(norm_scenario, self.regime)
                    return "hil_simulation", self.scenario, dict(self._state), None

            if self.mode == "drive_replay" and self._replay_frames:
                idx = self._replay_index % len(self._replay_frames)
                frame = dict(self._replay_frames[idx])
                self._replay_index = idx + 1
                self._state = frame
                info = {
                    "mode": "drive_replay",
                    "log_name": self._replay_name,
                    "frame": idx + 1,
                    "total_frames": len(self._replay_frames),
                }
                return "drive_replay", self._replay_name, frame, info

            specs = self._get_specs(self.scenario, self.regime)
            updated: Dict[str, float] = {}
            for field, (center, jitter, low, high) in specs.items():
                prev = self._state.get(field, center)
                step = 0.35 * (center - prev) + float(self._rng.normal(0.0, jitter))
                val = float(np.clip(prev + step, low, high))
                updated[field] = self._round_field(field, val)

            # Maintain physical thermal coupling (coolant tracks slightly below engine temp)
            if updated["coolant_temp"] >= updated["engine_temp"]:
                updated["coolant_temp"] = round(updated["engine_temp"] - 3.5, 1)

            self._state = updated
            return "hil_simulation", self.scenario, dict(self._state), None


simulator = VehicleTelemetrySimulator()
