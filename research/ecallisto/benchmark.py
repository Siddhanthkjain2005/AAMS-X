"""Train and compare solar-burst classifiers on the pinned e-CALLISTO release."""

import argparse
import csv
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import joblib
import numpy as np
import sklearn
import torch

from .baselines import create_baseline
from .deduplicate import deduplicate
from .features import solar_features
from .images import load_images
from .metrics import classification_metrics
from .records import CLASSES, read_records
from .source import SOURCE_DOI, SOURCE_SHA256, verify_archive
from .split import split_days
from .training import ARCHITECTURES, fit_neural, neural_probabilities
from .transfer import resnet_features


BASELINE_MODELS = ("majority", "logistic", "trees", "cnn-clean", "cnn", "transformer", "resnet18")
MODEL_NAMES = ("majority", "logistic", "trees", "cnn-clean", "resnet18", *ARCHITECTURES)
SPLIT_SEED = 42


def run(args):
    verify_archive(args.archive)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    evaluation = ("validation",) if args.validation_only else ("validation", "test")
    with ZipFile(args.archive) as archive:
        original = read_records(archive)
        records, exclusions = deduplicate(archive, original)
        pixels = load_images(archive, records)

    split = split_days(records, SPLIT_SEED)
    labels = np.array([record.label for record in records], dtype=np.int64)
    train, validation = split["train"], split["validation"]
    report = {
        "dataset": {"doi": SOURCE_DOI, "sha256": SOURCE_SHA256,
                    "archived_images": len(original), "eligible_images": len(records), **exclusions},
        "classes": CLASSES,
        "partition_seed": SPLIT_SEED,
        "seed": args.seed,
        "device": str(device),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "threads": args.threads,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "sklearn": sklearn.__version__, "numpy": np.__version__},
        "partitions": {},
        "models": {},
    }
    for name, indices in split.items():
        counts = Counter(labels[indices])
        report["partitions"][name] = {
            "images": len(indices), "utc_days": len({records[i].utc_date for i in indices}),
            "stations": len({records[i].station for i in indices}),
            "counts": {label: counts[i] for i, label in enumerate(CLASSES)},
        }

    args.output.mkdir(parents=True, exist_ok=True)
    all_predictions = []
    features = solar_features(pixels) if set(args.models) & {"logistic", "trees"} else None
    for name in args.models:
        start = perf_counter()
        if name == "cnn-clean" or name in ARCHITECTURES:
            architecture = "cnn" if name == "cnn-clean" else name
            model, details = fit_neural(
                architecture, pixels[train], labels[train], (pixels[validation], labels[validation]),
                args.epochs, args.seed, device, augment=name in {"cnn", "transformer", "efficientnet-b0-finetuned"},
            )
            fit_seconds = perf_counter() - start
            results = {stage: neural_probabilities(model, pixels[split[stage]], device) for stage in evaluation}
            if args.checkpoints:
                torch.save({"name": architecture, "state": model.cpu().state_dict()}, args.output / f"{name}.pt")
        else:
            fit_features = features
            learner = name
            if name == "resnet18":
                learner = "logistic"
                fit_features = resnet_features(pixels, device)
            elif name == "majority":
                fit_features = np.zeros((len(records), 1))
            model = create_baseline(learner, args.seed, args.threads)
            model.fit(fit_features[train], labels[train])
            fit_seconds = perf_counter() - start
            results = {stage: model.predict_proba(fit_features[split[stage]]) for stage in evaluation}
            details = {}
            if args.checkpoints:
                joblib.dump(model, args.output / f"{name}.joblib", compress=3)

        details["fit_seconds"] = round(fit_seconds, 3)
        for stage, probabilities in results.items():
            indices = split[stage]
            predictions = probabilities.argmax(axis=1)
            details[stage] = classification_metrics(labels[indices], predictions)
            print(f"{name:12s} {stage:10s} macro F1 {details[stage]['macro_f1']:.4f}", flush=True)
            all_predictions.extend(
                (stage, name, records[i].filename, records[i].utc_date, records[i].station,
                 int(labels[i]), int(predicted), *map(float, row))
                for i, predicted, row in zip(indices, predictions, probabilities)
            )
        report["models"][name] = details

    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "model", "file", "utc_date", "station", "label", "prediction", *CLASSES])
        writer.writerows(all_predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", choices=MODEL_NAMES, nargs="+", default=BASELINE_MODELS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoints", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    if args.device == "auto" and not torch.cuda.is_available():
        args.device = "cpu"
    run(args)


if __name__ == "__main__":
    main()
