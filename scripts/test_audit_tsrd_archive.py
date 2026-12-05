import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from audit_tsrd_archive import DEFAULT_ARCHIVE, audit_archive


class ArchiveAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.archive = Path(temp.name) / "tsrd"
        shutil.copytree(DEFAULT_ARCHIVE, self.archive)

    def test_counts_archived_evidence(self):
        result = audit_archive(self.archive)
        self.assertEqual(result["source_recordings"], 1)
        self.assertEqual(result["world_runs"], 24)
        self.assertEqual(result["policy_evaluations"], 192)
        self.assertEqual(result["window_widths"], [2, 4, 8, 16])

    def test_rejects_changed_csv_recall(self):
        path = self.archive / "width-4.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["recall"] = "0"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "recall differs from JSON"):
            audit_archive(self.archive)

    def test_rejects_missing_policy_row(self):
        path = self.archive / "width-4.csv"
        rows = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing 1 policy evaluations"):
            audit_archive(self.archive)

    def test_rejects_changed_source_in_matching_json_exports(self):
        report_path = self.archive / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        benchmark = report["benchmarks"][0]
        benchmark["results"][0]["dataset"]["source_sha256"] = "2" * 64
        width = benchmark["config"]["receiver"]["window_width"]
        report_path.write_text(json.dumps(report), encoding="utf-8")
        (self.archive / f"width-{width}.json").write_text(json.dumps(benchmark), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different source SHA-256"):
            audit_archive(self.archive)
