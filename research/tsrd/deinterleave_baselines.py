"""Raw-PDW clustering baselines for the publisher's V-measure task.

Cluster settings are selected on validation recordings. The complete test
split is opened only after selection. Fitting uses an unlabelled pulse sample;
all pulses are then assigned to sampled cluster centres in bounded chunks.
This approximation is reported explicitly and is not the publisher's exact
HDBSCAN baseline implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN, HDBSCAN, MiniBatchKMeans
from sklearn.metrics import homogeneity_completeness_v_measure
from sklearn.mixture import GaussianMixture

from backend.datasets.ingest import feature_order

from .prepare import _names, digest

CANDIDATES = ["kmeans:16", "kmeans:32", "kmeans:64", "gmm:16", "gmm:32",
              "hdbscan:25", "hdbscan:100", "dbscan:0.05", "dbscan:0.10"]


def features(pdw: np.ndarray, time_min: float, time_max: float) -> np.ndarray:
    """Fixed physical scaling, with recording-relative ToA and no label input."""
    return np.column_stack((
        (pdw[:, 0] - time_min) / max(1.0, time_max - time_min),
        pdw[:, 1] / 18_000,
        np.log1p(np.maximum(pdw[:, 2], 0)) / 10,
        pdw[:, 3] / 360,
        (pdw[:, 4] + 120) / 120,
    )).astype(np.float32)


def _centres(x: np.ndarray, candidate: str) -> np.ndarray:
    kind, value = candidate.split(":", 1)
    if kind == "kmeans":
        model = MiniBatchKMeans(n_clusters=min(int(value), len(x)), random_state=20261214,
                                 batch_size=1024, n_init=3)
        labels = model.fit_predict(x)
    elif kind == "gmm":
        model = GaussianMixture(n_components=min(int(value), len(x)), covariance_type="diag",
                                random_state=20261214, reg_covar=1e-5)
        labels = model.fit_predict(x)
    elif kind == "hdbscan":
        labels = HDBSCAN(min_cluster_size=min(int(value), len(x)),
                         min_samples=10).fit_predict(x)
    elif kind == "dbscan":
        labels = DBSCAN(eps=float(value), min_samples=10, n_jobs=1).fit_predict(x)
    else:
        raise ValueError(f"Unknown clustering candidate: {candidate}")
    groups = [x[labels == label].mean(axis=0) for label in np.unique(labels) if label >= 0]
    # An all-noise fit is a single-cluster prediction, not a zero-coverage
    # loophole in the primary V-measure.
    return np.asarray(groups if groups else [x.mean(axis=0)], dtype=np.float32)


def score_file(path: Path, candidate: str, *, fit_limit: int = 10_000,
               chunk_rows: int = 100_000, encoder=None) -> dict:
    if fit_limit < 2 or chunk_rows < 1:
        raise ValueError("Invalid sample or chunk size")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(path.name.encode()).digest()[:8], "little"))
    with h5py.File(path, "r") as file:
        if "data" not in file or "labels" not in file or file["data"].shape[1] != 5:
            raise ValueError(f"Expected labelled TSRD HDF5: {path}")
        data, labels = file["data"], file["labels"]
        if len(data) != len(labels) or len(data) < 2:
            raise ValueError(f"Invalid pulse or label count: {path}")
        order = feature_order(_names(file))
        indices = np.sort(rng.choice(len(data), size=min(fit_limit, len(data)), replace=False))
        sample = np.asarray(data[indices], dtype=np.float64)[:, order]
        if not np.isfinite(sample).all():
            raise ValueError(f"Nonfinite sampled PDWs: {path}")
        time_min, time_max = float(sample[:, 0].min()), float(sample[:, 0].max())
        x = features(sample, time_min, time_max)
        if encoder is not None:
            x = encoder(x)
        centres = _centres(x, candidate)
        tree = cKDTree(centres)
        predictions = np.empty(len(data), dtype=np.int32)
        for start in range(0, len(data), chunk_rows):
            stop = min(len(data), start + chunk_rows)
            block = np.asarray(data[start:stop], dtype=np.float64)[:, order]
            if not np.isfinite(block).all():
                raise ValueError(f"Nonfinite PDWs: {path}")
            transformed = features(block, time_min, time_max)
            if encoder is not None:
                transformed = encoder(transformed)
            predictions[start:stop] = tree.query(transformed, workers=1)[1]
        truth = np.asarray(labels[:]).reshape(-1)
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(truth, predictions)
    return {"source_file": path.name, "pulses": len(predictions),
            "predicted_clusters": len(centres), "fit_sample_count": len(indices),
            "homogeneity": float(homogeneity), "completeness": float(completeness),
            "v_measure": float(v_measure)}


def benchmark(raw_root: Path, grid_manifest: Path, *, candidates: list[str] = CANDIDATES,
              fit_limit: int = 10_000, val_limit: int | None = None,
              encoder=None) -> dict:
    if not candidates or (val_limit is not None and val_limit < 1):
        raise ValueError("Nonempty candidates and a positive validation limit are required")
    manifest = json.loads(grid_manifest.read_text(encoding="utf-8"))
    if manifest["mode"] != "stare" or manifest["schema_version"] != 1:
        raise ValueError("Expected prepared stare manifest")
    splits = {split: [row for row in manifest["recordings"] if row["split"] == split]
              for split in ("val", "test")}
    if not all(splits.values()):
        raise ValueError("Validation and test recordings required")
    if val_limit is not None:
        splits["val"] = splits["val"][:val_limit]
    for row in splits["val"]:
        path = raw_root / row["source_path"]
        if digest(path) != row["source_sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
    validation = {}
    for candidate in candidates:
        scores = []
        for row in splits["val"]:
            path = raw_root / row["source_path"]
            scores.append(score_file(path, candidate, fit_limit=fit_limit, encoder=encoder))
        validation[candidate] = float(np.mean([score["v_measure"] for score in scores]))
        print(f"{candidate}: validation V-measure {validation[candidate]:.4f}", flush=True)
    selected = max(sorted(candidates), key=validation.get)
    # Test is opened only after the clustering candidate is frozen.
    test = []
    for row in splits["test"]:
        path = raw_root / row["source_path"]
        if digest(path) != row["source_sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        test.append({"source_sha256": row["source_sha256"],
                     **score_file(path, selected, fit_limit=fit_limit, encoder=encoder)})
    values = np.array([row["v_measure"] for row in test])
    ci = None
    if len(values) > 1:
        rng = np.random.default_rng(20261214)
        means = np.mean(rng.choice(values, size=(2000, len(values)), replace=True), axis=1)
        ci = np.percentile(means, [2.5, 97.5]).tolist()
    return {"schema_version": 1, "source_revision": manifest["revision"],
            "grid_manifest_sha256": digest(grid_manifest),
            "task": "pulse deinterleaving",
            "metric": "V-measure; each pulse assigned to one cluster",
            "fit_limit": fit_limit, "validation_recordings": len(splits["val"]),
            "test_recordings": len(splits["test"]),
            "validation_v_measure": validation, "selected_candidate": selected,
            "validation_limit": val_limit,
            "test_mean_v_measure": float(values.mean()),
            "test_ci95_recording_bootstrap": ci, "test_per_recording": test,
            "method": "Cluster unlabelled pulse sample; assign every pulse to nearest sampled cluster centre.",
            "limitation": "Approximate baseline; not identical to publisher HDBSCAN leaderboard method."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--grid-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-limit", type=int, default=10_000)
    parser.add_argument("--val-limit", type=int, help="pilot selection only; recorded in the report")
    args = parser.parse_args()
    result = benchmark(args.raw_root, args.grid_manifest, fit_limit=args.fit_limit,
                       val_limit=args.val_limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"selected": result["selected_candidate"],
                      "test_v_measure": result["test_mean_v_measure"]}, indent=2))


if __name__ == "__main__":
    main()
