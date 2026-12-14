"""Stream authorized stare-mode HDF5 files into small, versioned occupancy grids.

The source tree must retain the publisher's train_stare/val_stare/test_stare
directory names. Raw PDWs are never copied into the output or Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from backend.datasets.ingest import feature_order

SPLITS = {"train_stare": "train", "val_stare": "val", "test_stare": "test"}
FREQUENCY_MAX_MHZ = 18_000.0
EMPTY_TRAIN_DURATION_US = 10_000_000.0


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def source_split(path: Path, root: Path) -> str:
    matches = {SPLITS[part] for part in path.relative_to(root).parts if part in SPLITS}
    if len(matches) != 1:
        raise ValueError(f"Expected one publisher stare split in path: {path}")
    return matches.pop()


def _names(file: h5py.File) -> list[str]:
    if "metadata" not in file or "feature_names" not in file["metadata"]:
        raise ValueError("TSRD HDF5 lacks /metadata/feature_names")
    return [v.decode() if isinstance(v, bytes) else str(v) for v in file["metadata/feature_names"][:]]


def prepare_file(path: Path, root: Path, out: Path, *, slots: int, bands: int, chunk_rows: int) -> dict:
    split = source_split(path, root)
    if slots < 24 or not 8 <= bands <= 128 or chunk_rows < 1:
        raise ValueError("Invalid grid geometry or chunk size")
    with h5py.File(path, "r") as file:
        if "data" not in file or file["data"].ndim != 2 or file["data"].shape[1] != 5:
            raise ValueError(f"Expected TSRD /data N x 5: {path}")
        data = file["data"]
        order = feature_order(_names(file))
        if len(data) < 2 and split != "train":
            raise ValueError(f"At least two PDWs required outside training split: {path}")
        t_min, t_max = np.inf, -np.inf
        for start in range(0, len(data), chunk_rows):
            block = np.asarray(data[start:start + chunk_rows], dtype=np.float64)[:, order]
            if not np.isfinite(block).all():
                raise ValueError(f"Nonfinite PDW: {path}")
            if np.any((block[:, 1] < 0) | (block[:, 1] > FREQUENCY_MAX_MHZ) | (block[:, 2] < 0)):
                raise ValueError(f"PDW out of documented bounds: {path}")
            t_min = min(t_min, float(block[:, 0].min()))
            t_max = max(t_max, float(block[:, 0].max()))
        if len(data) >= 2 and t_max <= t_min:
            raise ValueError(f"Nonpositive PDW time span: {path}")
        truth = np.zeros((slots, bands), dtype=bool)
        if len(data) < 2:
            # The publisher reports zero-pulse training recordings. They are
            # valid negatives for the prior, with no observed time span.
            t_min = 0.0 if len(data) == 0 else t_min
            duration = EMPTY_TRAIN_DURATION_US
        else:
            duration = t_max - t_min + 1.0
        for start in range(0, len(data), chunk_rows):
            # Read contiguous rows; h5py fancy indexing of columns can be costly.
            block = np.asarray(data[start:start + chunk_rows], dtype=np.float64)[:, order]
            ti = np.minimum(slots - 1, ((block[:, 0] - t_min) / duration * slots).astype(np.int64))
            fi = np.minimum(bands - 1, (block[:, 1] / FREQUENCY_MAX_MHZ * bands).astype(np.int64))
            truth[ti, fi] = True
        pulse_count = len(data)
    source_sha = digest(path)
    artifact = Path(split) / f"{path.stem}-{source_sha[:12]}.npz"
    destination = out / artifact
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".npz.part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, truth=truth)
    temporary.replace(destination)
    return {
        "split": split,
        "source_path": path.relative_to(root).as_posix(),
        "source_sha256": source_sha,
        "source_pulses": pulse_count,
        "empty_train_duration_fallback": pulse_count < 2,
        "time_origin_us": t_min,
        "time_duration_us": duration,
        "occupied_cells": int(truth.sum()),
        "artifact": artifact.as_posix(),
        "artifact_sha256": digest(destination),
    }


def prepare(root: Path, out: Path, *, revision: str, slots: int = 240, bands: int = 64,
            chunk_rows: int = 100_000, max_files: int | None = None) -> dict:
    if not revision or revision in {"main", "latest"}:
        raise ValueError("Pin an immutable publisher commit in --revision")
    paths = sorted(root.rglob("*.h5"))
    paths = [path for path in paths if any(part in SPLITS for part in path.relative_to(root).parts)]
    if max_files is not None:
        paths = paths[:max_files]
    if not paths:
        raise ValueError("No stare-mode HDF5 files found under publisher split directories")
    rows = [prepare_file(path, root, out, slots=slots, bands=bands, chunk_rows=chunk_rows) for path in paths]
    if len({row["source_sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source recording across splits")
    manifest = {
        "schema_version": 1,
        "publisher": "alan-turing-institute/turing-synthetic-radar-dataset",
        "revision": revision,
        "mode": "stare",
        "slots": slots,
        "bands": bands,
        "frequency_range_mhz": [0, FREQUENCY_MAX_MHZ],
        "occupancy": "At least one retained publisher PDW per time-frequency cell",
        "recordings": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(out / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="immutable Hugging Face dataset commit")
    parser.add_argument("--slots", type=int, default=240)
    parser.add_argument("--bands", type=int, default=64)
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument("--max-files", type=int, help="smoke test only; never use for final test claims")
    args = parser.parse_args()
    result = prepare(args.root, args.out, revision=args.revision, slots=args.slots,
                     bands=args.bands, chunk_rows=args.chunk_rows, max_files=args.max_files)
    print(json.dumps({"revision": result["revision"], "recordings": len(result["recordings"]),
                      "by_split": {split: sum(r["split"] == split for r in result["recordings"])
                                   for split in ("train", "val", "test")}}, indent=2))


if __name__ == "__main__":
    main()
