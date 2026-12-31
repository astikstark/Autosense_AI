"""Machine Learning pipeline for AUTOSENSE AI.

IMPORTANT DISCLAIMER:
This demonstration model is trained on a synthetic, rule-governed vehicle telemetry
dataset. It is NOT a clinically, mechanically, or OEM-validated failure prediction
model and must not be used for real-world vehicle safety decisions or component
replacement without physical inspection by a qualified technician.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "vehicle_model.pkl"

FEATURE_COLUMNS: List[str] = [
    "engine_temp",
    "engine_rpm",
    "battery_voltage",
    "engine_vibration",
    "oil_pressure",
    "coolant_temp",
    "vehicle_speed",
]

CLASS_LABELS: List[str] = ["NORMAL", "WARNING", "CRITICAL"]

MODEL_DISCLAIMER = (
    "Demonstration ML model trained exclusively on synthetic telemetry data. "
    "Not mechanically validated; use findings only as preventive inspection guidance."
)

# Documented operating envelope for all 7 monitored vehicle parameters
SENSOR_SPECS: Dict[str, Dict[str, Any]] = {
    "engine_temp": {
        "label": "Engine Temperature",
        "unit": "°C",
        "subsystem": "engine",
        "normal_min": 75.0,
        "normal_max": 98.0,
        "warn_min": 60.0,
        "warn_max": 108.0,
        "max_penalty": 34.0,
        "normal_range_text": "75.0 – 98.0 °C",
        "high_cause": "Restricted cooling airflow, heavy sustained load, thermostat restriction, or coolant degradation.",
        "low_cause": "Thermostat stuck open or prolonged cold-start operation before reaching operating temperature.",
        "high_action": "Check engine operating temperature, inspect cooling fan engagement, and verify radiator airflow.",
        "low_action": "Verify engine warm-up progression and inspect thermostat operation during routine service.",
    },
    "engine_rpm": {
        "label": "Engine RPM",
        "unit": "RPM",
        "subsystem": "engine",
        "normal_min": 600.0,
        "normal_max": 4000.0,
        "warn_min": 450.0,
        "warn_max": 5500.0,
        "max_penalty": 24.0,
        "normal_range_text": "600 – 4000 RPM",
        "high_cause": "Sustained high-rev operation, transmission downshift hold, or throttle/idle control anomaly.",
        "low_cause": "Unstable low idle speed, airflow/fuel mixture irregularity, or stall risk.",
        "high_action": "Inspect throttle response, transmission shifting behavior, and avoid sustained high-RPM load.",
        "low_action": "Inspect idle air control, intake vacuum lines, and battery/charging load at idle.",
    },
    "battery_voltage": {
        "label": "Battery Voltage",
        "unit": "V",
        "subsystem": "battery",
        "normal_min": 12.6,
        "normal_max": 14.6,
        "warn_min": 11.8,
        "warn_max": 15.1,
        "max_penalty": 32.0,
        "normal_range_text": "12.6 – 14.6 V",
        "high_cause": "Potential alternator voltage regulator overcharging or transient charging spike.",
        "low_cause": "Weak alternator output, discharged/aging battery cells, or corroded terminal connections.",
        "high_action": "Verify alternator charging voltage output and inspect voltage regulator regulation.",
        "low_action": "Check battery health, inspect terminal cleanliness, and verify alternator charging output.",
    },
    "engine_vibration": {
        "label": "Engine Vibration",
        "unit": "mm/s",
        "subsystem": "engine",
        "normal_min": 0.3,
        "normal_max": 2.8,
        "warn_min": 0.0,
        "warn_max": 5.2,
        "max_penalty": 30.0,
        "normal_range_text": "0.3 – 2.8 mm/s",
        "high_cause": "Engine mount wear, cylinder misfire/combustion imbalance, or accessory belt pulley runout.",
        "low_cause": "Sensor reading near zero floor (check sensor seating if engine is running).",
        "high_action": "Inspect engine vibration sources, check engine mounts, ignition balance, and drive belts.",
        "low_action": "Verify vibration sensor connection and baseline mounting integrity.",
    },
    "oil_pressure": {
        "label": "Oil Pressure",
        "unit": "PSI",
        "subsystem": "oil",
        "normal_min": 28.0,
        "normal_max": 65.0,
        "warn_min": 18.0,
        "warn_max": 78.0,
        "max_penalty": 36.0,
        "normal_range_text": "28.0 – 65.0 PSI",
        "high_cause": "Oil pressure relief valve restriction, overly viscous cold oil, or blocked oil passage.",
        "low_cause": "Low engine oil level, degraded oil viscosity, worn oil pump, or faulty pressure sender.",
        "high_action": "Verify oil pressure reading, confirm correct oil viscosity grade, and check relief valve.",
        "low_action": "Verify oil pressure immediately, check engine oil level/condition, and inspect for leaks.",
    },
    "coolant_temp": {
        "label": "Coolant Temperature",
        "unit": "°C",
        "subsystem": "cooling",
        "normal_min": 72.0,
        "normal_max": 95.0,
        "warn_min": 55.0,
        "warn_max": 105.0,
        "max_penalty": 32.0,
        "normal_range_text": "72.0 – 95.0 °C",
        "high_cause": "Low coolant level, radiator blockage, weak water pump circulation, or cooling fan fault.",
        "low_cause": "Thermostat remaining open or coolant temperature sensor drift.",
        "high_action": "Inspect cooling system, check coolant reservoir level (when cool), and inspect hoses/fan.",
        "low_action": "Monitor coolant warm-up cycle and verify thermostat and temp sensor behavior.",
    },
    "vehicle_speed": {
        "label": "Vehicle Speed",
        "unit": "km/h",
        "subsystem": "engine",
        "normal_min": 0.0,
        "normal_max": 120.0,
        "warn_min": 0.0,
        "warn_max": 155.0,
        "max_penalty": 12.0,
        "normal_range_text": "0.0 – 120.0 km/h",
        "high_cause": "Sustained high-speed drivetrain and thermal load.",
        "low_cause": "Stationary or low-speed urban operation.",
        "high_action": "Reduce sustained highway speed to lower thermal and mechanical drivetrain load.",
        "low_action": "Verify wheel speed sensor signal consistency if speed appears inaccurate.",
    },
}

_MODEL_ARTIFACT: Optional[Dict[str, Any]] = None


def _derive_consistent_label(row: Dict[str, float]) -> str:
    """Assign an internally consistent ground-truth label from sensor physics."""
    crit_flags = 0
    warn_flags = 0

    for feat, spec in SENSOR_SPECS.items():
        val = row[feat]
        if val < spec["warn_min"] or val > spec["warn_max"]:
            crit_flags += 1
        elif val < spec["normal_min"] or val > spec["normal_max"]:
            warn_flags += 1

    # Cross-sensor physical checks (e.g., thermal divergence, stalled while moving, low oil at high RPM)
    if row["engine_rpm"] < 450 and row["vehicle_speed"] > 10:
        crit_flags += 1
    if row["oil_pressure"] < 26.0 and row["engine_rpm"] > 2800:
        warn_flags += 1
    if abs(row["engine_temp"] - row["coolant_temp"]) > 18.0 and row["engine_temp"] > 98.0:
        warn_flags += 1

    if crit_flags >= 1 or warn_flags >= 3:
        return "CRITICAL"
    if warn_flags >= 1:
        return "WARNING"
    return "NORMAL"


def generate_synthetic_dataset(
    n_samples: int = 4500, random_state: int = 42
):
    """Generate a physically coherent synthetic dataset across operating regimes."""
    import pandas as pd

    rng = np.random.default_rng(random_state)
    records: List[Dict[str, Any]] = []

    n_normal = int(n_samples * 0.44)
    n_warning = int(n_samples * 0.30)
    n_critical = n_samples - n_normal - n_warning

    # 1. NORMAL OPERATING PROFILES (Idle, Urban, Highway)
    for i in range(n_normal):
        regime = i % 3
        if regime == 0:  # Warm Idle
            speed = 0.0
            rpm = rng.uniform(680, 920)
            engine_temp = rng.uniform(82.0, 92.0)
            coolant_temp = engine_temp - rng.uniform(3.0, 6.0)
            oil_pressure = rng.uniform(29.5, 38.0) + 0.004 * rpm
            battery_voltage = rng.uniform(13.3, 14.3)
            vibration = rng.uniform(0.5, 1.35)
        elif regime == 1:  # City Driving
            speed = rng.uniform(15.0, 68.0)
            rpm = 1150.0 + speed * rng.uniform(18.0, 26.0)
            engine_temp = rng.uniform(84.0, 94.5)
            coolant_temp = engine_temp - rng.uniform(3.0, 5.5)
            oil_pressure = 32.0 + 0.006 * rpm + rng.uniform(-2.0, 4.0)
            battery_voltage = rng.uniform(13.5, 14.4)
            vibration = rng.uniform(0.8, 2.0)
        else:  # Highway Cruise
            speed = rng.uniform(66.0, 118.0)
            rpm = 1400.0 + speed * rng.uniform(13.0, 19.0)
            engine_temp = rng.uniform(86.0, 96.5)
            coolant_temp = engine_temp - rng.uniform(2.5, 5.0)
            oil_pressure = 38.0 + 0.005 * rpm + rng.uniform(-2.0, 4.0)
            battery_voltage = rng.uniform(13.6, 14.5)
            vibration = rng.uniform(1.0, 2.55)

        sample = {
            "engine_temp": float(np.clip(engine_temp, 20.0, 160.0)),
            "engine_rpm": float(np.clip(rpm, 0.0, 8500.0)),
            "battery_voltage": float(np.clip(battery_voltage, 6.0, 18.0)),
            "engine_vibration": float(np.clip(vibration, 0.0, 20.0)),
            "oil_pressure": float(np.clip(oil_pressure, 0.0, 120.0)),
            "coolant_temp": float(np.clip(coolant_temp, 20.0, 150.0)),
            "vehicle_speed": float(np.clip(speed, 0.0, 260.0)),
        }
        records.append(sample)

    # 2. WARNING OPERATING PROFILES (Single or dual moderate faults)
    for i in range(n_warning):
        speed = rng.uniform(25.0, 105.0)
        rpm = 1200.0 + speed * rng.uniform(16.0, 23.0)
        engine_temp = rng.uniform(85.0, 95.0)
        coolant_temp = engine_temp - rng.uniform(3.0, 5.5)
        oil_pressure = 34.0 + 0.005 * rpm
        battery_voltage = rng.uniform(13.4, 14.3)
        vibration = rng.uniform(1.0, 2.2)

        fault_mode = i % 6
        if fault_mode == 0:  # Mild thermal elevation (cooling inefficiency)
            engine_temp = rng.uniform(99.0, 107.2)
            coolant_temp = rng.uniform(96.0, 104.2)
        elif fault_mode == 1:  # Weak battery / charging underperformance
            battery_voltage = rng.uniform(11.9, 12.52)
        elif fault_mode == 2:  # Moderate engine vibration / mount wear
            vibration = rng.uniform(2.95, 5.05)
            rpm += rng.uniform(-120, 220)
        elif fault_mode == 3:  # Moderate low oil pressure
            oil_pressure = rng.uniform(18.8, 27.2)
            engine_temp = rng.uniform(93.0, 101.5)
        elif fault_mode == 4:  # High RPM stress load
            rpm = rng.uniform(4150.0, 5380.0)
            speed = rng.uniform(100.0, 145.0)
            engine_temp = rng.uniform(95.0, 103.5)
            coolant_temp = rng.uniform(91.0, 99.0)
        else:  # Mild overcharging or sluggish warm-up
            if rng.random() < 0.5:
                battery_voltage = rng.uniform(14.68, 15.05)
            else:
                engine_temp = rng.uniform(61.5, 72.5)
                coolant_temp = rng.uniform(57.0, 69.0)

        sample = {
            "engine_temp": float(np.clip(engine_temp, 20.0, 160.0)),
            "engine_rpm": float(np.clip(rpm, 0.0, 8500.0)),
            "battery_voltage": float(np.clip(battery_voltage, 6.0, 18.0)),
            "engine_vibration": float(np.clip(vibration, 0.0, 20.0)),
            "oil_pressure": float(np.clip(oil_pressure, 0.0, 120.0)),
            "coolant_temp": float(np.clip(coolant_temp, 20.0, 150.0)),
            "vehicle_speed": float(np.clip(speed, 0.0, 260.0)),
        }
        records.append(sample)

    # 3. CRITICAL OPERATING PROFILES (Single severe or multi-subsystem faults)
    for i in range(n_critical):
        speed = rng.uniform(15.0, 115.0)
        rpm = 1200.0 + speed * rng.uniform(17.0, 25.0)
        engine_temp = rng.uniform(86.0, 96.0)
        coolant_temp = engine_temp - rng.uniform(3.0, 5.0)
        oil_pressure = 34.0 + 0.005 * rpm
        battery_voltage = rng.uniform(13.4, 14.3)
        vibration = rng.uniform(1.1, 2.3)

        fault_mode = i % 8
        if fault_mode == 0:  # Severe overheating + boiling coolant
            engine_temp = rng.uniform(109.5, 134.0)
            coolant_temp = rng.uniform(106.0, 126.0)
            oil_pressure = rng.uniform(19.0, 31.0)
            vibration = rng.uniform(2.5, 5.4)
        elif fault_mode == 1:  # Pure severe oil starvation (single critical fault)
            oil_pressure = rng.uniform(5.0, 16.8)
        elif fault_mode == 2:  # Severe oil starvation + mechanical knock
            oil_pressure = rng.uniform(6.0, 17.2)
            vibration = rng.uniform(4.8, 9.2)
            engine_temp = rng.uniform(99.0, 118.0)
        elif fault_mode == 3:  # Alternator / electrical failure (single critical fault)
            battery_voltage = (
                rng.uniform(9.5, 11.6)
                if rng.random() < 0.78
                else rng.uniform(15.25, 16.6)
            )
        elif fault_mode == 4:  # Severe mechanical vibration / misfire (single critical fault)
            vibration = rng.uniform(5.45, 11.2)
            rpm = rng.uniform(1100.0, 4400.0)
        elif fault_mode == 5:  # Pure severe engine overheating (single critical fault)
            engine_temp = rng.uniform(110.0, 134.0)
            coolant_temp = rng.uniform(106.5, 125.0)
        elif fault_mode == 6:  # Redline over-rev + thermal overload
            rpm = rng.uniform(5650.0, 7400.0)
            speed = rng.uniform(125.0, 195.0)
            engine_temp = rng.uniform(104.0, 122.0)
            coolant_temp = rng.uniform(100.0, 116.0)
        else:  # Compound multi-system critical breakdown
            engine_temp = rng.uniform(109.0, 130.0)
            coolant_temp = rng.uniform(105.5, 124.0)
            oil_pressure = rng.uniform(7.0, 17.5)
            battery_voltage = rng.uniform(10.3, 11.75)
            vibration = rng.uniform(5.3, 9.8)
            rpm = rng.uniform(3600.0, 6200.0)

        sample = {
            "engine_temp": float(np.clip(engine_temp, 20.0, 160.0)),
            "engine_rpm": float(np.clip(rpm, 0.0, 8500.0)),
            "battery_voltage": float(np.clip(battery_voltage, 6.0, 18.0)),
            "engine_vibration": float(np.clip(vibration, 0.0, 20.0)),
            "oil_pressure": float(np.clip(oil_pressure, 0.0, 120.0)),
            "coolant_temp": float(np.clip(coolant_temp, 20.0, 150.0)),
            "vehicle_speed": float(np.clip(speed, 0.0, 260.0)),
        }
        records.append(sample)

    df = pd.DataFrame(records, columns=FEATURE_COLUMNS)

    # Derive ground-truth condition from physical true state BEFORE adding realistic sensor jitter
    true_labels = [_derive_consistent_label(row) for row in records]

    # Add realistic transducer / OBD-II measurement noise while preserving class margins
    noise_scales = {
        "engine_temp": 0.45,
        "engine_rpm": 35.0,
        "battery_voltage": 0.05,
        "engine_vibration": 0.06,
        "oil_pressure": 0.55,
        "coolant_temp": 0.45,
        "vehicle_speed": 1.0,
    }
    for col, scale in noise_scales.items():
        df[col] = df[col] + rng.normal(0.0, scale, size=len(df))

    df["engine_temp"] = df["engine_temp"].clip(20.0, 160.0).round(2)
    df["engine_rpm"] = df["engine_rpm"].clip(0.0, 8500.0).round(1)
    df["battery_voltage"] = df["battery_voltage"].clip(6.0, 18.0).round(2)
    df["engine_vibration"] = df["engine_vibration"].clip(0.0, 20.0).round(2)
    df["oil_pressure"] = df["oil_pressure"].clip(0.0, 120.0).round(2)
    df["coolant_temp"] = df["coolant_temp"].clip(20.0, 150.0).round(2)
    df["vehicle_speed"] = df["vehicle_speed"].clip(0.0, 260.0).round(1)
    df["condition"] = true_labels

    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def train_and_evaluate_model(
    n_samples: int = 4500, random_state: int = 42
) -> Dict[str, Any]:
    """Train RandomForestClassifier on synthetic data and evaluate on held-out split."""
    df = generate_synthetic_dataset(n_samples=n_samples, random_state=random_state)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["condition"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=5,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_test, y_pred, labels=CLASS_LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS).tolist()

    per_class: Dict[str, Dict[str, float]] = {}
    for idx, label in enumerate(CLASS_LABELS):
        per_class[label] = {
            "precision": round(float(prec_c[idx]), 4),
            "recall": round(float(rec_c[idx]), 4),
            "f1_score": round(float(f1_c[idx]), 4),
            "support": int(sup_c[idx]),
        }

    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
    }

    metrics = {
        "model_type": "RandomForestClassifier (Scikit-learn)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_type": "Synthetic physics-consistent telemetry dataset (train/test split 80/20)",
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(prec_w), 4),
        "recall_weighted": round(float(rec_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "per_class_metrics": per_class,
        "confusion_matrix": cm,
        "class_labels": CLASS_LABELS,
        "feature_importances": importances,
        "disclaimer": MODEL_DISCLAIMER,
    }

    return {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "class_labels": CLASS_LABELS,
        "metrics": metrics,
    }


def save_model_artifact(artifact: Dict[str, Any], path: Path = MODEL_PATH) -> Path:
    """Persist trained model bundle and evaluation metrics with Joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    return path


def load_model_artifact(path: Path = MODEL_PATH) -> Dict[str, Any]:
    """Load cached model artifact from disk; retrain if missing or incompatible."""
    global _MODEL_ARTIFACT
    if _MODEL_ARTIFACT is not None:
        return _MODEL_ARTIFACT

    if path.exists():
        try:
            _MODEL_ARTIFACT = joblib.load(path)
            return _MODEL_ARTIFACT
        except (TypeError, ValueError, AttributeError, ModuleNotFoundError, EOFError):
            pass

    artifact = train_and_evaluate_model()
    try:
        save_model_artifact(artifact, path)
    except OSError:
        pass
    _MODEL_ARTIFACT = artifact
    return _MODEL_ARTIFACT


def get_model_metrics() -> Dict[str, Any]:
    """Return held-out evaluation metrics for the loaded model."""
    artifact = load_model_artifact()
    return artifact["metrics"]


def _inspect_sensors(
    readings: Dict[str, float]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str], List[str], List[str]]:
    """Evaluate sensor deviations against documented thresholds for explainability."""
    abnormal_parameters: List[Dict[str, Any]] = []
    score_breakdown: List[Dict[str, Any]] = []
    subsystem_severity: Dict[str, int] = {
        "engine": 0,
        "battery": 0,
        "cooling": 0,
        "oil": 0,
    }
    possible_causes: List[str] = []
    recommended_actions: List[str] = []

    for feat in FEATURE_COLUMNS:
        spec = SENSOR_SPECS[feat]
        val = float(readings[feat])
        n_min = spec["normal_min"]
        n_max = spec["normal_max"]
        w_min = spec["warn_min"]
        w_max = spec["warn_max"]
        max_pen = spec["max_penalty"]
        subsystem = spec["subsystem"]

        if n_min <= val <= n_max:
            continue

        if val < w_min or val > w_max:
            severity = "CRITICAL"
            subsystem_severity[subsystem] = max(subsystem_severity[subsystem], 2)
        else:
            severity = "WARNING"
            subsystem_severity[subsystem] = max(subsystem_severity[subsystem], 1)

        if val > n_max:
            direction = "HIGH"
            span = max(w_max - n_max, 1.0)
            norm_dev = (val - n_max) / span
            cause_text = spec["high_cause"]
            action_text = spec["high_action"]
            msg = f"{spec['label']} is elevated at {val:.1f} {spec['unit']} (normal: {spec['normal_range_text']})."
        else:
            direction = "LOW"
            span = max(n_min - w_min, 1.0)
            norm_dev = (n_min - val) / span
            cause_text = spec["low_cause"]
            action_text = spec["low_action"]
            msg = f"{spec['label']} is below normal at {val:.1f} {spec['unit']} (normal: {spec['normal_range_text']})."

        if severity == "WARNING":
            penalty = min(max_pen * 0.55, max(5.0, round(5.0 + norm_dev * (max_pen * 0.38), 1)))
        else:
            penalty = min(max_pen, max(16.0, round(max_pen * 0.62 + (norm_dev - 1.0) * (max_pen * 0.35), 1)))

        abnormal_parameters.append(
            {
                "parameter": feat,
                "label": spec["label"],
                "value": round(val, 2),
                "unit": spec["unit"],
                "normal_range": spec["normal_range_text"],
                "severity": severity,
                "direction": direction,
                "subsystem": subsystem,
                "message": msg,
            }
        )
        score_breakdown.append(
            {
                "parameter": feat,
                "label": spec["label"],
                "penalty": round(penalty, 1),
                "reason": f"{severity} {direction.lower()} deviation ({val:.1f} {spec['unit']} vs {spec['normal_range_text']})",
            }
        )
        if cause_text not in possible_causes:
            possible_causes.append(cause_text)
        if action_text not in recommended_actions:
            recommended_actions.append(action_text)

    # Cross-sensor relational anomalies
    if readings["engine_rpm"] < 450 and readings["vehicle_speed"] > 10:
        subsystem_severity["engine"] = max(subsystem_severity["engine"], 2)
        score_breakdown.append(
            {
                "parameter": "rpm_speed_mismatch",
                "label": "Engine Stall While Moving",
                "penalty": 20.0,
                "reason": f"RPM ({readings['engine_rpm']:.0f}) critically low while moving at {readings['vehicle_speed']:.1f} km/h",
            }
        )
        possible_causes.append("Loss of engine idle/combustion while vehicle is in motion or RPM sensor dropout.")
        recommended_actions.append("Check fuel/ignition continuity and inspect crankshaft position sensor signal.")

    if readings["oil_pressure"] < 26.0 and readings["engine_rpm"] > 2800:
        subsystem_severity["oil"] = max(subsystem_severity["oil"], 1)
        if "Verify oil pressure immediately, check engine oil level/condition, and inspect for leaks." not in recommended_actions:
            recommended_actions.append("Verify oil pressure under engine load and inspect oil pump/filter flow.")

    severity_map = {0: "NORMAL", 1: "WARNING", 2: "CRITICAL"}
    subsystem_status = {k: severity_map[v] for k, v in subsystem_severity.items()}

    return abnormal_parameters, score_breakdown, subsystem_status, possible_causes, recommended_actions


def _compute_health_score(
    score_breakdown: List[Dict[str, Any]],
    probabilities: Dict[str, float],
    predicted_condition: str,
) -> Tuple[int, str, str, List[Dict[str, Any]]]:
    """Derive a transparent 0-100 health score from sensor penalties and ML risk."""
    breakdown = list(score_breakdown)
    sensor_penalty = sum(item["penalty"] for item in breakdown)

    ml_risk_penalty = round(
        probabilities.get("WARNING", 0.0) * 8.0
        + probabilities.get("CRITICAL", 0.0) * 18.0,
        1,
    )
    if ml_risk_penalty >= 1.0:
        breakdown.append(
            {
                "parameter": "ml_risk_index",
                "label": "ML Risk Probability Adjustment",
                "penalty": ml_risk_penalty,
                "reason": (
                    f"Model risk weighting: {probabilities.get('WARNING', 0.0)*100:.1f}% Warning, "
                    f"{probabilities.get('CRITICAL', 0.0)*100:.1f}% Critical"
                ),
            }
        )

    raw_score = max(0.0, min(100.0, 100.0 - sensor_penalty - ml_risk_penalty))

    # Maintain transparent alignment if ML detects multi-parameter or critical pattern
    if predicted_condition == "CRITICAL" and raw_score >= 50.0:
        alignment_gap = round(raw_score - 47.0, 1)
        breakdown.append(
            {
                "parameter": "critical_state_alignment",
                "label": "Critical Condition Alignment",
                "penalty": alignment_gap,
                "reason": "Score aligned to Critical band (<50) due to CRITICAL ML classification",
            }
        )
        raw_score = 47.0
    elif predicted_condition == "WARNING" and raw_score >= 88.0:
        alignment_gap = round(raw_score - 84.0, 1)
        breakdown.append(
            {
                "parameter": "warning_state_alignment",
                "label": "Warning Condition Alignment",
                "penalty": alignment_gap,
                "reason": "Score adjusted due to WARNING ML classification",
            }
        )
        raw_score = 84.0

    final_score = int(max(0, min(100, round(raw_score))))

    if final_score >= 90:
        grade = "Excellent"
    elif final_score >= 75:
        grade = "Good"
    elif final_score >= 50:
        grade = "Needs Attention"
    else:
        grade = "Critical"

    if not breakdown:
        explanation = "All 7 monitored parameters fall within documented operating ranges (100 - 0 penalty)."
    else:
        total_pen = round(sum(item["penalty"] for item in breakdown), 1)
        explanation = (
            f"Derived from base score 100 minus {total_pen:.1f} total weighted deviation "
            f"and ML risk penalties across {len(breakdown)} factor(s)."
        )

    return final_score, grade, explanation, breakdown


def predict_vehicle_health(readings: Dict[str, float]) -> Dict[str, Any]:
    """Run Random Forest inference plus explainable health scoring and guidance."""
    artifact = load_model_artifact()
    model: RandomForestClassifier = artifact["model"]

    input_arr = np.array(
        [[float(readings[col]) for col in FEATURE_COLUMNS]],
        dtype=np.float64,
    )

    proba_array = model.predict_proba(input_arr)[0]
    classes = list(model.classes_)
    probabilities = {
        label: round(float(proba_array[classes.index(label)]), 4)
        for label in CLASS_LABELS
    }

    ml_condition = max(probabilities.items(), key=lambda kv: kv[1])[0]

    (
        abnormal_parameters,
        score_breakdown,
        subsystem_status,
        possible_causes,
        recommended_actions,
    ) = _inspect_sensors(readings)

    # Guard consistency if extreme sensor bounds clearly exceed synthetic critical floor
    has_critical_sensor = any(p["severity"] == "CRITICAL" for p in abnormal_parameters)
    has_warning_sensor = any(p["severity"] == "WARNING" for p in abnormal_parameters)
    condition = ml_condition
    if has_critical_sensor and condition != "CRITICAL":
        condition = "CRITICAL"
    elif has_warning_sensor and condition == "NORMAL":
        condition = "WARNING"

    confidence = round(probabilities.get(condition, max(probabilities.values())) * 100.0, 2)

    health_score, health_grade, score_explanation, full_breakdown = _compute_health_score(
        score_breakdown, probabilities, condition
    )

    if not possible_causes:
        possible_causes = [
            "No abnormal sensor patterns detected; parameters align with normal simulated operating baselines."
        ]

    if not recommended_actions:
        recommended_actions = [
            "Continue routine preventive maintenance schedule.",
            "Monitor dashboard telemetry periodically for early trend shifts.",
        ]
    else:
        recommended_actions.append(
            "Schedule a qualified technician inspection if abnormal readings persist under normal driving."
        )

    return {
        "condition": condition,
        "confidence": confidence,
        "probabilities": probabilities,
        "health_score": health_score,
        "health_grade": health_grade,
        "score_explanation": score_explanation,
        "score_breakdown": full_breakdown,
        "abnormal_parameters": abnormal_parameters,
        "possible_causes": possible_causes,
        "recommended_actions": recommended_actions,
        "subsystem_status": subsystem_status,
        "model_disclaimer": MODEL_DISCLAIMER,
    }


if __name__ == "__main__":
    print("Training AUTOSENSE AI synthetic RandomForestClassifier...")
    bundle = train_and_evaluate_model()
    saved_path = save_model_artifact(bundle)
    m = bundle["metrics"]
    print(f"Model saved to: {saved_path}")
    print(f"Dataset samples: {m['total_samples']} (Train: {m['train_samples']}, Test: {m['test_samples']})")
    print(f"Accuracy : {m['accuracy'] * 100:.2f}%")
    print(f"Precision: {m['precision_weighted'] * 100:.2f}%")
    print(f"Recall   : {m['recall_weighted'] * 100:.2f}%")
    print(f"F1-Score : {m['f1_weighted'] * 100:.2f}%")
    print("Per-class metrics:", m["per_class_metrics"])
