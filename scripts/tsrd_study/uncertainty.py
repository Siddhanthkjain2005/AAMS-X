"""Descriptive uncertainty audit of the two frozen local archives. No fitting."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data/experiments/tsrd-study01-20261214"
# Upper endpoints of the first three equal-count size groups for the 2,500
# training pairs at revision 112dd8866f5dff5b015438c26227f7fe152e54d1.
PAIR_SIZE_BREAKS = (29_018_010, 64_707_317, 105_697_514)
ARCHIVES = {
    "checkpoint-0050.zip": "805235837764d42747009cba4bc52f448ff36c5d1e59fef8680902864a6c1d35",
    "checkpoint-interrupted.zip": "2af1ff20fd5c62d72c53ceea4381a5ebb765651a2c452eb9f1ddf36ba25425b7",
}


def counts(directory: Path):
    """Retain counts per class and repeat plus the size stratum of each source."""
    sources, groups, strata = {}, set(), {}
    for name, sha in ARCHIVES.items():
        blob = (directory / name).read_bytes()
        if not (hashlib.sha256(blob).hexdigest() == sha):
            raise ValueError("Checkpoint SHA-256 mismatch")
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for record in archive.namelist():
                if not record.endswith(".receipt"):
                    continue
                receipt = json.loads(archive.read(record))
                meta = receipt["data"]
                index = meta["index"]
                if not (meta["split"] == "train" and index not in sources):
                    raise ValueError("Unexpected split or duplicate training index")
                if not (meta["group"] not in groups):
                    raise ValueError("Duplicate group")
                groups.add(meta["group"])
                strata[index] = np.searchsorted(PAIR_SIZE_BREAKS, meta["size"], side="left")
                saved = archive.read(f"train-{index}.npz")
                if not (hashlib.sha256(saved).hexdigest() == receipt["sha256"]):
                    raise ValueError("Saved prediction hash mismatch")
                with np.load(io.BytesIO(saved), allow_pickle=False) as data:
                    # The first slice is the original reference in the archived protocol.
                    labels = data["labels"][0]
                    scores = data["scores"][0]
                    if not (labels.shape == scores.shape == (6, 960)):
                        raise ValueError("Unexpected array shape")
                    if not (labels.dtype == bool and np.isfinite(scores).all()):
                        raise ValueError("Invalid labels or scores")
                    correct = (scores >= 0.5) == labels
                    totals = np.stack([(~labels).sum(axis=1), labels.sum(axis=1)], axis=1)
                    hits = np.stack(
                        [(correct & ~labels).sum(axis=1), (correct & labels).sum(axis=1)],
                        axis=1,
                    )
                    sources[index] = (hits, totals)
    if not (len(sources) == 66):
        raise ValueError("Expected 66 sources")
    return (
        np.stack([sources[key] for key in sorted(sources)], axis=1),
        np.array([strata[key] for key in sorted(sources)]),
    )


def audit(directory: Path = ROOT):
    (hits, totals), strata = counts(directory)
    if not (totals.sum() == 380160 and hits.sum() == 334067):
        raise ValueError("Totals differ from the archived counts")
    n = totals.sum(axis=1)
    if not ((n > 0).all()):
        raise ValueError("Missing class within a source")
    rate = hits.sum(axis=1) / n
    repeats = hits.sum(axis=2) / totals.sum(axis=2)
    ordinary = repeats.mean(axis=1)
    balanced = rate.mean(axis=1)
    metrics = np.column_stack([ordinary, balanced])
    g = len(metrics)
    mean = metrics.mean(axis=0)
    a = mean[0]
    # Counterfactual independent-row normal intervals at the same point estimates.
    naive_se = np.sqrt(
        [
            a * (1 - a) / totals.sum(),
            (rate * (1 - rate) / n).sum() / (4 * g**2),
        ]
    )
    naive = mean + np.array([[-1], [1]]) * NormalDist().inv_cdf(0.975) * naive_se
    rng = np.random.Generator(np.random.PCG64(20261214))
    # Keep both metrics and all repetitions of a group together.
    draws = np.vstack([metrics[rng.integers(g, size=(1000, g))].mean(axis=1) for _ in range(100)])
    interval = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
    np.testing.assert_allclose(draws.std(axis=0), metrics.std(axis=0) / np.sqrt(g), rtol=0.01)
    print("Columns are ordinary and source-averaged balanced accuracy in percent.")
    print("Means", mean * 100)
    print("Naive 95% intervals", naive * 100)
    print("Grouped bootstrap central 95%", interval * 100)
    print("Width ratios", np.ptp(interval, axis=0) / np.ptp(naive, axis=0))
    print("Source standard deviations", metrics.std(axis=0, ddof=1) * 100)
    print("Between-source share of ordinary repeat variation", ordinary.var() / repeats.var())
    print(
        "Within-source root mean square deviation in points",
        100 * np.sqrt(np.mean((repeats - ordinary[:, None]) ** 2)),
    )
    coverage = g / 2500
    print(
        "Ordinary bounds with all scores defined", 100 * np.array([coverage * a, coverage * a + 1 - coverage])
    )
    print(
        "Unscored-source mean required to average 90%, 95%",
        100 * ((np.array([0.90, 0.95]) - coverage * a) / (1 - coverage)),
    )
    print(
        "Overall ordinary accuracy for unscored mean +/- 5 points",
        a * 100 + (1 - coverage) * np.array([-5, 5]),
    )
    sizes = np.bincount(strata, minlength=4)
    np.testing.assert_array_equal(sizes, [25, 17, 17, 7])
    quartiles = np.array([metrics[strata == i].mean(axis=0) for i in range(4)])
    np.testing.assert_allclose(np.average(quartiles, axis=0, weights=sizes), mean)
    print("Size quartile counts", sizes)
    print("Size quartile completion percentages", 100 * sizes / 625)
    print("Size quartile total variation distance", np.abs(sizes / g - 0.25).sum() / 2)
    print("Quartile means", quartiles * 100)
    print("Equal quartile weighting sensitivity", quartiles.mean(axis=0) * 100)
    print("Equal weighting shift in points", (quartiles.mean(axis=0) - mean) * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT, help="Directory with both checkpoint ZIPs")
    try:
        audit(parser.parse_args().archive)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Archive audit failed: {exc}\n")
