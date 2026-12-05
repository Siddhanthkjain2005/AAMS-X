"""Summarize the reliability and coverage of archived solar classifier scores."""

import numpy as np

from .predictions import Prediction


def confidence_summary(rows: list[Prediction]) -> dict:
    probabilities = np.array([row.probabilities for row in rows])
    labels = np.array([row.label for row in rows])
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    bins = np.minimum((confidence * 10).astype(int), 9)
    reliability = []
    calibration_error = 0.0
    for index in np.unique(bins):
        members = bins == index
        count = int(members.sum())
        accuracy = float(correct[members].mean())
        mean_score = float(confidence[members].mean())
        reliability.append({"lower_bound": int(index) / 10, "images": count,
                            "accuracy": accuracy, "mean_score": mean_score})
        calibration_error += count / len(rows) * abs(mean_score - accuracy)

    coverage = []
    for threshold in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
        kept = confidence >= threshold
        count = int(kept.sum())
        coverage.append({"minimum_top_score": threshold, "images": count, "fraction": count / len(rows),
                         "accuracy": float(correct[kept].mean()) if count else None})

    observed = probabilities[np.arange(len(rows)), labels]
    targets = np.eye(probabilities.shape[1])[labels]
    return {
        "expected_calibration_error": calibration_error,
        "multiclass_brier_score": float(np.square(probabilities - targets).sum(axis=1).mean()),
        "log_loss": float(-np.log(observed.clip(1e-12, 1)).mean()),
        "reliability_bins": reliability,
        "confidence_coverage": coverage,
    }
