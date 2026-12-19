"""Offline tests for the telemetry API using temporary synthetic race data.

Run: python -m unittest discover -s tests -v (requires fastapi and httpx).
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

import telemetry_api


class TelemetryValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "gameplay.csv"
        for name, value in (("DATA", self.path.parent), ("CSV_PATH", self.path)):
            patcher = patch.object(telemetry_api, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(telemetry_api.app)
        self.addCleanup(self.client.close)

    def test_negative_statistics_are_rejected_without_creating_csv(self):
        for field in ("survival_seconds", "speed", "moves", "best_lap_seconds",
                      "collisions", "brake_events", "steering_activity", "lap_times"):
            with self.subTest(field=field):
                value = [-1] if field == "lap_times" else -1
                response = self.client.post("/api/race", json={field: value})
                self.assertEqual(response.status_code, 422)
                self.assertFalse(self.path.exists())

    def test_nonfinite_numeric_statistics_are_rejected(self):
        # Validate at the model boundary: JSON does not support Infinity or NaN.
        for field in ("score", "survival_seconds", "speed", "best_lap_seconds",
                      "steering_activity", "lap_times"):
            for number in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, number=number):
                    value = [number] if field == "lap_times" else number
                    with self.assertRaises(ValidationError):
                        telemetry_api.Race(**{field: value})

    def test_valid_races_and_zero_lap_sentinel_are_written(self):
        races = [
            {"score": -5, "best_lap_seconds": 0, "lap_times": []},
            {"score": 15, "speed": 80, "moves": 20, "collisions": 1,
             "best_lap_seconds": 12.5, "lap_times": [12.5, 13.1]},
        ]
        for race in races:
            response = self.client.post("/api/race", json=race)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["saved"])
        with self.path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[0]["score"]), -5)
        self.assertEqual(float(rows[0]["best_lap_seconds"]), 0)
        self.assertEqual(json.loads(rows[1]["lap_times"]), [12.5, 13.1])


if __name__ == "__main__":
    unittest.main()
