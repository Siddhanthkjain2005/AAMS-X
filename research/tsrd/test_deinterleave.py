"""Check that raw labels are used only for scoring and that job specs stay inert."""

import h5py
import numpy as np
import pytest

from deploy.gcp.job_config import job_spec

from .deinterleave_baselines import benchmark
from .prepare import prepare


def _labelled_source(root, split):
    path = root / "stare" / f"{split}_stare" / "config_0.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    toa = np.tile(np.linspace(0, 9_000_000, 50), 2) + {"train": 0, "val": 100, "test": 200}[split]
    labels = np.repeat([11, 71], 50)
    data = np.column_stack((toa, np.repeat([100, 17_500], 50),
                            np.repeat([1, 500], 50), np.full(100, 25),
                            np.repeat([-95, -25], 50)))
    with h5py.File(path, "w") as file:
        file.create_dataset("data", data=data)
        file.create_dataset("labels", data=labels)
        metadata = file.create_group("metadata")
        metadata.create_dataset("feature_names", data=np.array(
            ["ToA", "CF", "PW", "AoA", "Amplitude"], dtype="S"))
    return path


def test_deinterleaving_validation_selects_then_scores_test(tmp_path):
    raw = tmp_path / "raw"
    for split in ("train", "val", "test"):
        _labelled_source(raw, split)
    grids = tmp_path / "grids"
    prepare(raw, grids, revision="fixture-immutable", slots=24, bands=8)
    result = benchmark(raw, grids / "manifest.json", candidates=["kmeans:2", "gmm:2"],
                       fit_limit=80)
    assert result["selected_candidate"] in {"kmeans:2", "gmm:2"}
    assert result["test_recordings"] == 1
    assert result["test_mean_v_measure"] > 0.95
    assert result["metric"].startswith("V-measure")


def test_vertex_gpu_job_requires_cuda_and_has_no_secret_value():
    spec = job_spec(stage="rl", image="us-docker.pkg.dev/example/ml/aams:fixture",
                    bucket="private-bucket", prefix="aams-x/tsrd/full",
                    revision="abc123", project="example", algorithm="ppo", width=32)
    worker = spec["workerPoolSpecs"][0]
    assert worker["machineSpec"]["acceleratorType"] == "NVIDIA_TESLA_T4"
    assert "--require-gpu" in worker["containerSpec"]["args"]
    assert "env" not in worker["containerSpec"]
    with pytest.raises(ValueError, match="Secret Manager"):
        job_spec(stage="prepare", image="image", bucket="bucket", prefix="run",
                 revision="abc123", project="example")
