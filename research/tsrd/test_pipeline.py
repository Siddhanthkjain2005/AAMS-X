"""Small schema fixtures; no publisher data is relabelled as a training split."""

import h5py
import numpy as np
import pytest

from .prepare import prepare
from .train_eval import _load_grid, evaluate, oracle_ceiling, train_prior


def _source(root, split, index):
    path = root / "stare" / f"{split}_stare" / f"config_{index}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deliberately unsorted ToA and a unique source pattern for every split.
    band = {"train": 1000, "val": 4000, "test": 7000}[split]
    toa = np.arange(100, dtype=float)[::-1] * 100_000
    data = np.column_stack([toa, np.full(100, band + index),
                            np.full(100, 2.0), np.full(100, 30.0), np.full(100, -70.0)])
    with h5py.File(path, "w") as file:
        file.create_dataset("data", data=data)
        metadata = file.create_group("metadata")
        metadata.create_dataset("feature_names", data=np.array(
            ["ToA", "CF", "PW", "AoA", "Amplitude"], dtype="S"))
    return path


def test_streamed_prepare_and_recording_level_evaluation(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "grids"
    for split in ("train", "val", "test"):
        _source(root, split, 0)
    manifest = prepare(root, out, revision="fixture-immutable-commit", slots=24, bands=8,
                       chunk_rows=17)
    rows = {row["split"]: row for row in manifest["recordings"]}
    assert set(rows) == {"train", "val", "test"}
    assert all(row["source_pulses"] == 100 for row in rows.values())
    shape = (24, 8)
    prior = train_prior(out, [rows["train"]], shape)
    assert prior[0] > 0
    assert prior[3] == 0
    assert _load_grid(out, rows["test"], shape).any()
    result = evaluate(out, strengths=[0.0, 4.0], widths=[2, 4], seeds=1)
    assert result["split_recordings"] == {"train": 1, "val": 1, "test": 1}
    assert result["test"][0]["independent_recordings"] == 1
    assert result["test"][0]["mean_oracle_ceiling"] == 1.0
    assert result["selection"]["selected_strength"] in {0.0, 4.0}


def test_oracle_ceiling_respects_contiguous_window():
    truth = np.array([[1, 0, 0, 1, 0, 0, 0, 0],
                      [0, 1, 0, 0, 1, 0, 0, 0]], dtype=bool)
    assert oracle_ceiling(truth, 2) == 0.5
    assert oracle_ceiling(truth, 8) == 1.0


def test_prepare_rejects_scan_and_unpinned_revision(tmp_path):
    root = tmp_path / "raw"
    _source(root, "train", 0)
    with pytest.raises(ValueError, match="Pin an immutable"):
        prepare(root, tmp_path / "out", revision="main")


def test_zero_pulse_training_recording_is_preserved(tmp_path):
    root = tmp_path / "raw"
    path = _source(root, "train", 0)
    with h5py.File(path, "w") as file:
        file.create_dataset("data", shape=(0, 5), dtype="f8")
        metadata = file.create_group("metadata")
        metadata.create_dataset("feature_names", data=np.array(
            ["ToA", "CF", "PW", "AoA", "Amplitude"], dtype="S"))
    manifest = prepare(root, tmp_path / "out", revision="fixture-immutable-commit")
    row = manifest["recordings"][0]
    assert row["source_pulses"] == 0
    assert row["occupied_cells"] == 0
    assert row["empty_train_duration_fallback"]
