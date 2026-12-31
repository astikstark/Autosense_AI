"""Unit and API integration tests for AUTOSENSE AI."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import database  # noqa: E402
import main as api_main  # noqa: E402
import ml_model  # noqa: E402
from simulator import VehicleTelemetrySimulator, parse_drive_log_csv  # noqa: E402


NORMAL_READINGS = {
    "engine_temp": 89.5,
    "engine_rpm": 2150.0,
    "battery_voltage": 13.9,
    "engine_vibration": 1.35,
    "oil_pressure": 44.0,
    "coolant_temp": 85.5,
    "vehicle_speed": 64.0,
}

CRITICAL_READINGS = {
    "engine_temp": 122.0,
    "engine_rpm": 350.0,
    "battery_voltage": 11.1,
    "engine_vibration": 7.4,
    "oil_pressure": 12.0,
    "coolant_temp": 116.0,
    "vehicle_speed": 45.0,
}


class TestDriveLogParserAndSimulator(unittest.TestCase):
    """Tests for CSV drive-log parsing and stateful HIL/replay simulation."""

    def test_parse_valid_csv_handles_case_and_whitespace(self) -> None:
        csv_text = (
            " Engine_Temp , ENGINE_RPM , battery_voltage , engine_vibration , "
            "oil_pressure , coolant_temp , vehicle_speed \n"
            "90.0, 2200, 13.8, 1.2, 42.0, 86.0, 60.0\n"
        )
        frames = parse_drive_log_csv(csv_text)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["engine_temp"], 90.0)
        self.assertEqual(frames[0]["vehicle_speed"], 60.0)

    def test_parse_csv_rejects_missing_columns_and_out_of_range_values(self) -> None:
        with self.assertRaises(ValueError):
            parse_drive_log_csv("")
        with self.assertRaises(ValueError):
            parse_drive_log_csv("engine_temp,engine_rpm\n90,2000\n")
        with self.assertRaises(ValueError):
            parse_drive_log_csv(
                "engine_temp,engine_rpm,battery_voltage,engine_vibration,oil_pressure,coolant_temp,vehicle_speed\n"
                "999.0,2200,13.8,1.2,42.0,86.0,60.0\n"
            )

    def test_simulator_scenarios_regimes_and_built_in_replay(self) -> None:
        sim = VehicleTelemetrySimulator(vehicle_id="TEST-VEH-01")
        built_in = sim.list_built_in_logs()
        self.assertGreaterEqual(len(built_in), 2)

        mode, scenario, reading, replay = sim.next_reading(scenario="NORMAL", regime="idle")
        self.assertEqual(mode, "hil_simulation")
        self.assertEqual(scenario, "NORMAL")
        self.assertIsNone(replay)
        self.assertEqual(reading["vehicle_speed"], 0.0)

        sim.set_scenario("CRITICAL")
        _, crit_label, crit_reading, _ = sim.next_reading()
        self.assertEqual(crit_label, "CRITICAL")
        self.assertGreater(crit_reading["engine_temp"], 105.0)

        first_frame, info = sim.start_built_in_replay("city_highway_trip.csv")
        self.assertEqual(info["mode"], "drive_replay")
        self.assertEqual(info["frame"], 1)
        self.assertGreater(info["total_frames"], 1)
        self.assertIn("engine_temp", first_frame)

        mode2, _, _, info2 = sim.next_reading()
        self.assertEqual(mode2, "drive_replay")
        self.assertEqual(info2["frame"], 2)

        with self.assertRaises(ValueError):
            sim.set_scenario("UNKNOWN")
        with self.assertRaises(ValueError):
            sim.start_built_in_replay("does_not_exist.csv")


class TestMLModelAndScoring(unittest.TestCase):
    """Tests for RandomForest inference, sensor inspection, and explainability."""

    def test_predict_normal_and_critical_readings(self) -> None:
        normal_out = ml_model.predict_vehicle_health(NORMAL_READINGS)
        self.assertEqual(normal_out["condition"], "NORMAL")
        self.assertGreaterEqual(normal_out["health_score"], 85)
        self.assertEqual(normal_out["abnormal_parameters"], [])

        crit_out = ml_model.predict_vehicle_health(CRITICAL_READINGS)
        self.assertEqual(crit_out["condition"], "CRITICAL")
        self.assertLess(crit_out["health_score"], 50)
        self.assertGreater(len(crit_out["abnormal_parameters"]), 0)
        self.assertTrue(
            any(item["parameter"] == "rpm_speed_mismatch" for item in crit_out["score_breakdown"])
        )

    def test_model_metrics_contract(self) -> None:
        metrics = ml_model.get_model_metrics()
        self.assertEqual(metrics["class_labels"], ["NORMAL", "WARNING", "CRITICAL"])
        self.assertGreater(metrics["accuracy"], 0.8)
        self.assertEqual(set(metrics["feature_importances"].keys()), set(ml_model.FEATURE_COLUMNS))

    def test_load_model_artifact_retrains_on_incompatible_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "incompatible_model.pkl"
            bad_path.write_bytes(b"corrupt-or-incompatible-pickle")
            orig_cache = ml_model._MODEL_ARTIFACT
            ml_model._MODEL_ARTIFACT = None
            try:
                artifact = ml_model.load_model_artifact(bad_path)
                self.assertIn("model", artifact)
                self.assertIn("metrics", artifact)
                self.assertTrue(bad_path.exists())
            finally:
                ml_model._MODEL_ARTIFACT = orig_cache


class TestDatabaseAndAPI(unittest.TestCase):
    """Tests for isolated SQLite persistence and FastAPI endpoints."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = Path(self._tmpdir.name) / "test_autosense.db"
        self._orig_db_path = database.DB_PATH
        database.DB_PATH = self._db_path
        database._INITIALIZED_DBS.clear()
        database.init_db(self._db_path)

    def tearDown(self) -> None:
        database.DB_PATH = self._orig_db_path
        database._INITIALIZED_DBS.clear()
        self._tmpdir.cleanup()

    def test_database_roundtrip_and_filtering(self) -> None:
        pred_norm = ml_model.predict_vehicle_health(NORMAL_READINGS)
        pred_crit = ml_model.predict_vehicle_health(CRITICAL_READINGS)

        id1 = database.save_diagnostic_report(
            timestamp="2026-12-31T00:00:00+00:00",
            vehicle_id="TEST-01",
            source="manual_input",
            scenario=None,
            sensors=NORMAL_READINGS,
            prediction=pred_norm,
        )
        id2 = database.save_diagnostic_report(
            timestamp="2026-12-31T00:01:00+00:00",
            vehicle_id="TEST-01",
            source="scenario_simulation",
            scenario="CRITICAL",
            sensors=CRITICAL_READINGS,
            prediction=pred_crit,
        )
        self.assertGreater(id2, id1)

        all_rows = database.get_diagnostic_history(limit=10)
        self.assertEqual(len(all_rows), 2)
        self.assertEqual(all_rows[0]["id"], id2)

        crit_only = database.get_diagnostic_history(limit=10, condition="CRITICAL")
        self.assertEqual(len(crit_only), 1)
        self.assertEqual(crit_only[0]["condition"], "CRITICAL")

        stats = database.get_dashboard_stats()
        self.assertEqual(stats["total_checks"], 2)
        self.assertEqual(stats["normal_count"], 1)
        self.assertEqual(stats["critical_count"], 1)

        deleted = database.clear_diagnostic_history()
        self.assertEqual(deleted, 2)
        self.assertEqual(database.get_dashboard_stats()["total_checks"], 0)

    def test_fastapi_endpoints_end_to_end(self) -> None:
        with TestClient(api_main.app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json(), {"status": "ok"})

            root = client.get("/", headers={"accept": "application/json"})
            self.assertEqual(root.status_code, 200)
            self.assertEqual(root.json()["application"], "AUTOSENSE AI")

            live = client.get("/api/vehicle/live?scenario=NORMAL&regime=highway")
            self.assertEqual(live.status_code, 200)
            self.assertEqual(live.json()["scenario"], "NORMAL")

            analyze = client.post("/api/vehicle/analyze", json=NORMAL_READINGS)
            self.assertEqual(analyze.status_code, 200)
            self.assertIsNotNone(analyze.json()["report_id"])

            bad_analyze = client.post(
                "/api/vehicle/analyze",
                json={**NORMAL_READINGS, "engine_temp": 500.0},
            )
            self.assertEqual(bad_analyze.status_code, 422)

            sim = client.post("/api/vehicle/simulate", json={"scenario": "WARNING", "save_to_history": True})
            self.assertEqual(sim.status_code, 200)
            self.assertEqual(sim.json()["scenario"], "WARNING")

            snap = client.post("/api/vehicle/snapshot")
            self.assertEqual(snap.status_code, 200)
            self.assertIsNotNone(snap.json()["report_id"])

            replays = client.get("/api/vehicle/replays")
            self.assertEqual(replays.status_code, 200)
            self.assertGreaterEqual(len(replays.json()["logs"]), 2)

            start_rep = client.post(
                "/api/vehicle/replay/start",
                json={"log_name": "cooling_degradation_trip.csv"},
            )
            self.assertEqual(start_rep.status_code, 200)
            self.assertEqual(start_rep.json()["replay_info"]["frame"], 1)

            upload_rep = client.post(
                "/api/vehicle/replay/upload",
                json={
                    "filename": "custom_test.csv",
                    "csv_content": (
                        "engine_temp,engine_rpm,battery_voltage,engine_vibration,oil_pressure,coolant_temp,vehicle_speed\n"
                        "88.0,2100,13.9,1.2,44.0,84.0,60.0\n"
                    ),
                },
            )
            self.assertEqual(upload_rep.status_code, 200)
            self.assertEqual(upload_rep.json()["replay_info"]["log_name"], "custom_test.csv")

            history = client.get("/api/vehicle/history?limit=10")
            self.assertEqual(history.status_code, 200)
            self.assertGreaterEqual(len(history.json()), 3)

            bad_filter = client.get("/api/vehicle/history?condition=INVALID")
            self.assertEqual(bad_filter.status_code, 400)

            metrics = client.get("/api/model/metrics")
            self.assertEqual(metrics.status_code, 200)
            self.assertEqual(metrics.json()["class_labels"], ["NORMAL", "WARNING", "CRITICAL"])

            cleared = client.delete("/api/vehicle/history")
            self.assertEqual(cleared.status_code, 200)
            self.assertEqual(cleared.json()["status"], "cleared")


if __name__ == "__main__":
    unittest.main()
