"""Select a classifier using validation performance and audit holdout gains."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import classification_metrics
from .records import CLASSES


def _paired_day_interval(days, improvement, seed=42, samples=3000):
    _, groups = np.unique(days, return_inverse=True)
    totals = np.bincount(groups, weights=improvement)
    counts = np.bincount(groups)
    generator = np.random.default_rng(seed)
    drawn = generator.integers(len(counts), size=(samples, len(counts)))
    fractions = totals[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return np.quantile(fractions, (0.025, 0.975)).tolist()


def analyze(directory: Path) -> dict:
    per_model = defaultdict(dict)
    identities = defaultdict(dict)
    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            split, name, file = row["split"], row["model"], row["file"]
            info = (int(row["label"]), row["utc_date"], row["station"])
            if identities[split].setdefault(file, info) != info or file in per_model[name, split]:
                raise ValueError(f"Inconsistent prediction row for {split}, {name}, {file}")
            per_model[name, split][file] = [float(row[label]) for label in CLASSES]

    names = sorted(name for name, stage in per_model if stage == "validation")
    if "logistic" not in names or not identities.get("test"):
        raise ValueError("Analysis requires the logistic baseline and test predictions")

    matrices, labels, days = {}, {}, {}
    for stage in ("validation", "test"):
        order = sorted(identities[stage])
        labels[stage] = np.array([identities[stage][file][0] for file in order])
        days[stage] = [identities[stage][file][1] for file in order]
        for name in names:
            rows = per_model[name, stage]
            if rows.keys() != identities[stage].keys():
                raise ValueError(f"Incomplete predictions for {stage}, {name}")
            matrices[name, stage] = np.array([rows[file] for file in order])

    scores = {}
    for name in names:
        scores[name] = classification_metrics(labels["validation"], matrices[name, "validation"].argmax(axis=1))
    # Use at most one CNN variant so seed or augmentation ablations do not
    # dominate an ensemble intended to combine different representations.
    ranked = sorted((name for name in names if name != "majority"), key=lambda n: (-scores[n]["macro_f1"], n))
    members, families = [], set()
    for name in ranked:
        family = "cnn" if name == "cnn-clean" else name
        if family not in families and len(members) < 3:
            families.add(family)
            members.append(name)
    if len(members) >= 2:
        for stage in ("validation", "test"):
            matrices["ensemble", stage] = np.mean([matrices[name, stage] for name in members], axis=0)
        scores["ensemble"] = classification_metrics(labels["validation"], matrices["ensemble", "validation"].argmax(axis=1))

    selected = min(scores, key=lambda name: (-scores[name]["macro_f1"], name))
    truth = labels["test"]
    best = matrices[selected, "test"].argmax(axis=1)
    baseline = matrices["logistic", "test"].argmax(axis=1)
    gain = (best == truth).astype(int) - (baseline == truth).astype(int)
    return {
        "selection_metric": "validation macro F1",
        "selected": selected,
        "ensemble_members": members if len(members) >= 2 else [],
        "ensemble_validation": scores.get("ensemble"),
        "ensemble_test": classification_metrics(truth, matrices["ensemble", "test"].argmax(axis=1)) if "ensemble" in scores else None,
        "selected_validation": scores[selected],
        "selected_test": classification_metrics(truth, best),
        "accuracy_gain_over_logistic": float(np.mean(gain)),
        "gain_95_percent_day_bootstrap": _paired_day_interval(days["test"], gain),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = analyze(args.directory)
    (args.directory / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
