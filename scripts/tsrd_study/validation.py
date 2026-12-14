"""Reproduce the December 2026 baseline accuracy table from the frozen validation export."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

EXPORT_SHA256 = "e1a9103e2fe367db5e49841b3d8749a3a92db15cff16e2863f559f58fb4a0a1c"
METRICS = ("prediction_accuracy", "balanced_accuracy", "all_band_accuracy", "all_band_balanced_accuracy")


def summarize(tables: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Return fractions. A row is one recording with six dependent repeats."""
    rows = []
    for name in METRICS:
        values = tables[name]
        if values.shape != (250, 6) or not np.all((values >= 0) & (values <= 1)):
            raise ValueError(f"Expected 250 × 6 finite fractions for {name}")
        rows.append(values.mean(axis=1))

    by_recording = np.column_stack(rows)
    rng = np.random.default_rng(20261215)
    # Reuse each sample across all four metrics. Batch to bound peak memory.
    draws = np.empty((20_000, len(METRICS)))
    for batch in np.split(draws, 40):
        sample = rng.integers(len(by_recording), size=(len(batch), len(by_recording)))
        batch[:] = by_recording[sample].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        name: {"mean": float(mean), "lower": float(lo), "upper": float(hi)}
        for name, mean, lo, hi in zip(METRICS, by_recording.mean(axis=0), lower, upper, strict=True)
    }


def audit(path: Path) -> dict[str, dict[str, float]]:
    # Only the reviewed export has a known split. Check before opening the NPZ.
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != EXPORT_SHA256:
        raise ValueError("Validation export SHA-256 mismatch")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        tables = {name: data[f"magnts/{name}"] for name in METRICS}
    return summarize(tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Original baseline-val.npz")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.export), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Validation audit failed: {exc}\n")
