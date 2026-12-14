"""Reproduce the statistical checks without private study files or network access."""

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from scripts.tsrd_study import uncertainty, validation


def test_unverified_inputs_are_rejected_before_parsing(tmp_path):
    path = tmp_path / "checkpoint-0050.zip"
    path.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="Checkpoint SHA-256 mismatch"):
        uncertainty.counts(tmp_path)
    with pytest.raises(ValueError, match="Validation export SHA-256 mismatch"):
        validation.audit(path)


def test_duplicate_group_is_rejected_even_when_indices_differ(tmp_path, monkeypatch):
    path = tmp_path / "example.zip"
    scores = io.BytesIO()
    np.savez(scores, labels=np.zeros((1, 6, 960), dtype=bool), scores=np.zeros((1, 6, 960)))
    digest = hashlib.sha256(scores.getvalue()).hexdigest()
    with zipfile.ZipFile(path, "w") as archive:
        for i in range(2):
            meta = {"split": "train", "index": i, "group": "same", "size": 10}
            archive.writestr(f"{i}.receipt", json.dumps({"data": meta, "sha256": digest}))
            archive.writestr(f"train-{i}.npz", scores.getvalue())
    monkeypatch.setattr(uncertainty, "ARCHIVES", {path.name: hashlib.sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="Duplicate group"):
        uncertainty.counts(tmp_path)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.01, 1.01])
def test_invalid_accuracy_is_rejected(bad):
    values = np.zeros((250, 6))
    values[-1, -1] = bad
    with pytest.raises(ValueError, match="finite fractions"):
        validation.summarize(dict.fromkeys(validation.METRICS, values))


def test_transposed_export_is_rejected():
    with pytest.raises(ValueError, match="250 × 6"):
        validation.summarize(dict.fromkeys(validation.METRICS, np.zeros((6, 250))))


def test_repeats_stay_together_in_every_bootstrap_sample(tmp_path, monkeypatch):
    # Every recording has a mean of 0.5. Sampling repeats independently would widen the interval.
    path = tmp_path / "example.npz"
    values = np.tile([0.0, 1.0] * 3, (250, 1))
    np.savez(path, **{f"magnts/{name}": values for name in validation.METRICS})
    monkeypatch.setattr(validation, "EXPORT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    summary = validation.audit(path)
    assert set(summary) == set(validation.METRICS)
    assert all(row == {"mean": 0.5, "lower": 0.5, "upper": 0.5} for row in summary.values())
