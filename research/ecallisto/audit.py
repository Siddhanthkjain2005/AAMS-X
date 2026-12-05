"""Verify archived model metrics against the per-image solar predictions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .metrics import classification_metrics
from .predictions import Prediction, read_predictions
from .records import CLASSES


def audit_predictions(report: dict, rows: list[Prediction]) -> dict:
    if tuple(report["classes"]) != CLASSES:
        raise ValueError("The result class order differs from the benchmark")
    groups = defaultdict(list)
    per_split = defaultdict(dict)
    for row in rows:
        groups[row.model, row.split].append(row)
        identity = (row.label, row.day, row.station)
        if per_split[row.split].setdefault(row.filename, identity) != identity:
            raise ValueError(f"Inconsistent label or provenance for {row.filename}")

    if set(groups) != {(name, split) for name in report["models"] for split in ("validation", "test")}:
        raise ValueError("Prediction models or splits differ from the results report")
    for (name, split), group in groups.items():
        if len(group) != len(per_split[split]) or {row.filename for row in group} != per_split[split].keys():
            raise ValueError(f"Missing or duplicated observations for {name} on {split}")
        scored = classification_metrics([row.label for row in group], [row.predicted for row in group])
        if scored != report["models"][name][split]:
            raise ValueError(f"Archived metrics differ from predictions for {name} on {split}")

    days = {stage: {item[1] for item in records.values()} for stage, records in per_split.items()}
    if days["validation"] & days["test"] or per_split["validation"].keys() & per_split["test"].keys():
        raise ValueError("Validation and test share observations or UTC days")
    for stage, records in per_split.items():
        reference = report["partitions"][stage]
        if len(records) != reference["images"] or len(days[stage]) != reference["utc_days"]:
            raise ValueError(f"Image or date coverage differs from the results report for {stage}")
    return {
        "models_verified": len(report["models"]), "prediction_rows": len(rows),
        "images": {stage: len(records) for stage, records in per_split.items()},
        "utc_days": {stage: len(group) for stage, group in days.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / "results.json").read_text(encoding="utf-8"))
    predictions = read_predictions(args.directory / "predictions.csv")
    print(json.dumps(audit_predictions(report, predictions), indent=2))


if __name__ == "__main__":
    main()
