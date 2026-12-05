"""Recreate the selected classifier's predictions and explain its holdout errors."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from .audit import audit_predictions
from .confidence import confidence_summary
from .metrics import classification_metrics
from .predictions import Prediction, read_predictions
from .slices import error_slices


def selected_test_rows(rows: list[Prediction], selection: dict) -> list[Prediction]:
    selected = selection["selected"]
    if selected != "ensemble":
        return [row for row in rows if row.split == "test" and row.model == selected]

    members = selection["ensemble_members"]
    if not members or len(set(members)) != len(members):
        raise ValueError("Invalid ensemble members")
    observations = defaultdict(dict)
    for row in rows:
        if row.split == "test" and row.model in members:
            observations[row.filename][row.model] = row
    combined = []
    for by_model in observations.values():
        if by_model.keys() != set(members):
            raise ValueError("Ensemble member predictions are incomplete")
        originals = [by_model[name] for name in members]
        scores = tuple(fmean(values) for values in zip(*(row.probabilities for row in originals)))
        combined.append(replace(originals[0], model=selected, probabilities=scores))
    return combined


def diagnose(directory: Path) -> dict:
    report = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    selection = json.loads((directory / "analysis.json").read_text(encoding="utf-8"))
    rows = read_predictions(directory / "predictions.csv")
    audit = audit_predictions(report, rows)
    held_out = selected_test_rows(rows, selection)
    if len(held_out) != audit["images"]["test"]:
        raise ValueError("The selected model has incomplete test observations")
    verified = classification_metrics([row.label for row in held_out], [row.predicted for row in held_out])
    if verified != selection["selected_test"]:
        raise ValueError("Selected test metrics disagree with the archived analysis")
    return {"dataset": report["dataset"], "selected": selection["selected"], "audit": audit,
            "selected_test": verified, "slices": error_slices(held_out), "confidence": confidence_summary(held_out)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.directory)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
