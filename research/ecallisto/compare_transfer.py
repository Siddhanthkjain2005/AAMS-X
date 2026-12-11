"""Compare new solar classifiers against a fixed, previously evaluated ensemble."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analysis import paired_day_interval
from .audit import audit_predictions
from .metrics import classification_metrics
from .predictions import read_predictions


def _load_run(directory: Path):
    report = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    rows = read_predictions(directory / "predictions.csv")
    audit_predictions(report, rows)
    by_model = defaultdict(list)
    for row in rows:
        by_model[row.split, row.model].append(row)
    for group in by_model.values():
        group.sort(key=lambda row: row.filename)
    return report, by_model


def compare(reference: Path, experiment: Path) -> dict:
    original, original_rows = _load_run(reference)
    trained, trained_rows = _load_run(experiment)
    for key in ("dataset", "partition_seed", "partitions", "classes"):
        if original[key] != trained[key]:
            raise ValueError(f"Run inputs differ in {key}")

    selection = json.loads((reference / "analysis.json").read_text(encoding="utf-8"))
    incumbent = selection["ensemble_members"] if selection["selected"] == "ensemble" else [selection["selected"]]
    transfers = list(trained["models"])
    if set(incumbent) & set(transfers):
        raise ValueError("New model names overlap the reference ensemble")

    matrices = {}
    labels, days = {}, {}
    for stage in ("validation", "test"):
        reference_rows = original_rows[stage, incumbent[0]]
        identity = [(row.filename, row.label, row.day, row.station) for row in reference_rows]
        labels[stage] = np.array([row.label for row in reference_rows])
        days[stage] = [row.day for row in reference_rows]
        for name in incumbent + transfers:
            group = (original_rows if name in incumbent else trained_rows)[stage, name]
            if [(row.filename, row.label, row.day, row.station) for row in group] != identity:
                raise ValueError(f"Scientific comparison requires the same observations for {name} on {stage}")
            matrices[stage, name] = np.array([row.probabilities for row in group])

    reference_weights = {name: 1 / len(incumbent) for name in incumbent}
    candidates = {"reference": reference_weights, **{name: {name: 1.0} for name in transfers}}
    if len(transfers) > 1:
        candidates["transfer-ensemble"] = {name: 1 / len(transfers) for name in transfers}
    for name, weights in list(candidates.items())[1:]:
        candidates[f"reference+{name}"] = {member: weight / 2 for member, weight in (weights | reference_weights).items()}

    def predict(stage, weights):
        probabilities = sum(matrices[stage, name] * weight for name, weight in weights.items())
        return probabilities.argmax(axis=1)

    reference_test = predict("test", reference_weights)
    validation = {name: classification_metrics(labels["validation"], predict("validation", weights))
                  for name, weights in candidates.items()}
    selected = max(validation, key=lambda name: validation[name]["macro_f1"])
    test = {name: classification_metrics(labels["test"], predict("test", weights))
            for name, weights in candidates.items()}
    if test["reference"] != selection["selected_test"]:
        raise ValueError("Recreated reference scores differ from the published scores")
    selected_test = predict("test", candidates[selected])
    gain = (selected_test == labels["test"]).astype(int) - (reference_test == labels["test"]).astype(int)
    return {
        "dataset": trained["dataset"], "partitions": trained["partitions"],
        "accelerator": trained.get("accelerator"), "device": trained["device"], "versions": trained["versions"],
        "seed": trained["seed"], "training": trained["models"],
        "selection_metric": "validation macro F1", "selected": selected,
        "ensemble_members": list(candidates[selected]), "ensemble_weights": list(candidates[selected].values()),
        "selected_validation": validation[selected], "selected_test": test[selected],
        "accuracy_gain_over_reference": float(gain.mean()),
        "gain_95_percent_day_bootstrap": paired_day_interval(days["test"], gain),
        "candidate_weights": candidates, "validation": validation, "test": test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.reference, args.experiment)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
