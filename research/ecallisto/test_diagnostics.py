import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from .audit import audit_predictions
from .confidence import confidence_summary
from .diagnose import selected_test_rows
from .metrics import classification_metrics
from .predictions import Prediction, read_predictions
from .records import CLASSES


class DiagnosticsTests(unittest.TestCase):
    def test_rejects_malformed_probability_sum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["split", "model", "file", "utc_date", "station", "label", "prediction", *CLASSES])
                writer.writerow(["test", "m", "test.png", "2024-02-03", "A", 0, 0, 0.9, 0.2, 0.1])
            with self.assertRaisesRegex(ValueError, "Invalid class or probabilities"):
                read_predictions(path)

    def test_audit_rejects_validation_date_shared_with_test(self):
        val = Prediction("validation", "m", "val.png", "2024-01-02", "A", 0, (1, 0, 0))
        test = replace(val, split="test", filename="test.png", day="2024-02-03")
        metrics = classification_metrics([0], [0])
        report = {"classes": CLASSES, "models": {"m": {"validation": metrics, "test": metrics}},
                  "partitions": dict.fromkeys(("validation", "test"), {"images": 1, "utc_days": 1})}
        self.assertEqual(audit_predictions(report, [val, test])["prediction_rows"], 2)
        with self.assertRaisesRegex(ValueError, "share observations or UTC days"):
            audit_predictions(report, [val, replace(test, day=val.day)])

    def test_ensemble_coverage_and_calibration(self):
        first = Prediction("test", "one", "x.png", "2024-02-03", "A", 2, (0.1, 0.2, 0.7))
        second = replace(first, model="two", probabilities=(0.2, 0.2, 0.6))
        selection = {"selected": "ensemble", "ensemble_members": ["one", "two"]}
        selected = selected_test_rows([first, second], selection)
        self.assertAlmostEqual(selected[0].probabilities[2], 0.65)
        confidence = confidence_summary(selected)
        self.assertAlmostEqual(confidence["expected_calibration_error"], 0.35)
        self.assertEqual(confidence["confidence_coverage"][2]["fraction"], 1.0)
        self.assertIsNone(confidence["confidence_coverage"][-1]["accuracy"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            selected_test_rows([first], selection)
