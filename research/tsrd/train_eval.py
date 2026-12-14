"""Train a cross-recording occupancy prior and evaluate observation-only scheduling.

Selection is on independent validation recordings. Test recordings are read
only after the prior strength has been frozen. The metric is global occupancy
recall under the repository's modeled receiver, not pulse deinterleaving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.contracts import DecisionContext, PublicReceiver, ReceiverConfig
from backend.receiver import Receiver
from backend.scheduler.policies import Policy


def _sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _load_grid(root: Path, row: dict, shape: tuple[int, int]) -> np.ndarray:
    path = (root / row["artifact"]).resolve()
    if not path.is_relative_to(root.resolve()) or _sha256(path) != row["artifact_sha256"]:
        raise ValueError(f"Grid path or SHA-256 mismatch: {row['artifact']}")
    with np.load(path, allow_pickle=False) as file:
        truth = file["truth"]
    if truth.shape != shape or truth.dtype != np.dtype(bool):
        raise ValueError(f"Invalid occupancy grid: {path}")
    return truth


def _recordings(root: Path) -> tuple[dict, dict[str, list[dict]]]:
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["mode"] != "stare" or manifest["schema_version"] != 1:
        raise ValueError("Expected schema-1 stare-mode manifest")
    rows = {split: [] for split in ("train", "val", "test")}
    source_hashes = set()
    for row in manifest["recordings"]:
        if row["split"] not in rows or row["source_sha256"] in source_hashes:
            raise ValueError("Unknown split or duplicate recording across splits")
        source_hashes.add(row["source_sha256"])
        rows[row["split"]].append(row)
    if any(not items for items in rows.values()):
        raise ValueError("Independent train, val, and test recordings are all required")
    return manifest, rows


def train_prior(root: Path, rows: list[dict], shape: tuple[int, int]) -> np.ndarray:
    occupied = np.zeros(shape[1], dtype=np.float64)
    total_slots = 0
    for row in rows:
        truth = _load_grid(root, row, shape)
        occupied += truth.sum(axis=0)
        total_slots += shape[0]
    return occupied / total_slots


def _world(truth: np.ndarray, seed: int, receiver: ReceiverConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    energy = (receiver.noise_floor_db + receiver.snr_db * truth +
              rng.normal(0, receiver.noise_std_db, truth.shape)).astype(np.float32)
    return energy, rng.random(truth.shape), rng.random(truth.shape)


def oracle_ceiling(truth: np.ndarray, width: int) -> float | None:
    """Best legal contiguous window per slot, with perfect future knowledge/detection."""
    active = int(truth.sum())
    if not active:
        return None
    kernel = np.ones(width, dtype=np.int32)
    return float(sum(np.convolve(row.astype(np.int32), kernel, mode="valid").max()
                     for row in truth) / active)


def recall(truth: np.ndarray, prior: np.ndarray, strength: float, seed: int,
           receiver: ReceiverConfig, fields: tuple[np.ndarray, np.ndarray, np.ndarray],
           algorithm: str = "thompson") -> float | None:
    """The policy receives only public geometry, RNG, prior and observed slices."""
    policy = Policy(algorithm, PublicReceiver.from_config(receiver), seed ^ 0xA4D5)
    if algorithm == "thompson":
        policy.belief.alpha[:] = 1 + strength * prior
        policy.belief.beta[:] = 1 + strength * (1 - prior)
    detector = Receiver(receiver)
    energy, detection_uniform, false_alarm_uniform = fields
    hit = 0
    previous = None
    for step in range(len(truth)):
        decision = policy.select_action(DecisionContext(step, previous))
        action = decision.action
        selected = slice(action.start, action.start + action.width)
        observation = detector.observe(step, action, energy[step, selected],
                                       detection_uniform[step, selected], false_alarm_uniform[step, selected])
        hit += sum(value.detected and truth[step, value.band] for value in observation.values)
        policy.update(observation)
        previous = action.start
    active = int(truth.sum())
    return hit / active if active else None


def _evaluate(root: Path, rows: list[dict], shape: tuple[int, int], prior: np.ndarray,
              strengths: list[float], widths: list[int], seeds: int, include_fixed: bool) -> list[dict]:
    results = []
    for row in rows:
        truth = _load_grid(root, row, shape)
        slot_ms = row["time_duration_us"] / shape[0] / 1000
        for width in widths:
            oracle = oracle_ceiling(truth, width)
            receiver = ReceiverConfig(bands=shape[1], window_width=width,
                                      frequency_min_mhz=0, frequency_max_mhz=18_000,
                                      slot_ms=slot_ms, min_dwell_ms=1, retune_ms=1,
                                      scan_latency_ms=0.5)
            for repetition in range(seeds):
                seed = int(row["source_sha256"][:8], 16) ^ (repetition + 42)
                fields = _world(truth, seed, receiver)
                values = {str(strength): recall(truth, prior, strength, seed, receiver, fields)
                          for strength in strengths}
                if include_fixed:
                    values["fixed"] = recall(truth, prior, 0, seed, receiver, fields, "fixed")
                results.append({"source_sha256": row["source_sha256"], "width": width,
                                "seed": repetition, "oracle_ceiling": oracle, "recall": values})
    return results


def _record_means(rows: list[dict], width: int, key: str) -> dict[str, float]:
    by_source: dict[str, list[float]] = {}
    for row in rows:
        if row["width"] == width and row["recall"].get(key) is not None:
            by_source.setdefault(row["source_sha256"], []).append(row["recall"][key])
    return {source: float(np.mean(values)) for source, values in by_source.items()}


def _summary(rows: list[dict], width: int, strength: float) -> dict:
    control = _record_means(rows, width, "0.0")
    trained = _record_means(rows, width, str(strength))
    fixed = _record_means(rows, width, "fixed")
    oracle = {row["source_sha256"]: row["oracle_ceiling"] for row in rows
              if row["width"] == width and row["oracle_ceiling"] is not None}
    sources = sorted(set(control) & set(trained))
    deltas = np.array([trained[s] - control[s] for s in sources], dtype=float)
    # Resample independent recordings, after averaging repeated receiver seeds.
    ci = None
    if len(deltas) > 1:
        rng = np.random.default_rng(20261214)
        means = np.mean(rng.choice(deltas, size=(2000, len(deltas)), replace=True), axis=1)
        ci = np.percentile(means, [2.5, 97.5]).tolist()
    return {"width": width, "independent_recordings": len(sources),
            "trained_mean_recall": float(np.mean(list(trained.values()))) if trained else None,
            "thompson_mean_recall": float(np.mean(list(control.values()))) if control else None,
            "fixed_mean_recall": float(np.mean(list(fixed.values()))) if fixed else None,
            "mean_oracle_ceiling": float(np.mean(list(oracle.values()))) if oracle else None,
            "paired_delta_vs_thompson": float(deltas.mean()) if len(deltas) else None,
            "paired_delta_ci95_recording_bootstrap": ci}


def evaluate(root: Path, *, strengths: list[float], widths: list[int], seeds: int) -> dict:
    if not strengths or any(s < 0 for s in strengths) or 0.0 not in strengths:
        raise ValueError("Strengths must include a nonnegative zero baseline")
    if seeds < 1 or not widths or any(w < 1 for w in widths):
        raise ValueError("Invalid receiver configuration")
    manifest, splits = _recordings(root)
    shape = (manifest["slots"], manifest["bands"])
    if any(width > shape[1] for width in widths):
        raise ValueError("Window wider than frequency grid")
    prior = train_prior(root, splits["train"], shape)
    selection_width = 4 if 4 in widths else widths[0]
    validation = _evaluate(root, splits["val"], shape, prior, strengths, [selection_width], seeds, False)
    control = _record_means(validation, selection_width, "0.0")
    if not control:
        raise ValueError("Validation recordings contain no occupied cells")
    advantages = {}
    for strength in strengths:
        candidate = _record_means(validation, selection_width, str(strength))
        advantages[str(strength)] = float(np.mean([candidate[s] - control[s] for s in control]))
    selected = max(sorted(set(strengths)), key=lambda strength: advantages[str(strength)])
    # The test split is opened for the first time after the hyperparameter is frozen.
    test = _evaluate(root, splits["test"], shape, prior, [0.0, selected], widths, seeds, True)
    return {
        "schema_version": 1,
        "source_revision": manifest["revision"],
        "grid_manifest_sha256": _sha256(root / "manifest.json"),
        "split_recordings": {split: len(rows) for split, rows in splits.items()},
        "pilot_limit_per_split": manifest.get("pilot_limit_per_split"),
        "metric": "detected occupied band-time cells / all occupied band-time cells",
        "receiver": "AAMS-X simulated energy/detector over publisher stare-mode occupancy",
        "model": "Beta-Bernoulli Thompson sampling with training-recording frequency prior",
        "prior_probability_by_band": prior.tolist(),
        "selection": {"width": selection_width, "strengths": sorted(set(strengths)),
                      "validation_paired_delta_vs_thompson": advantages,
                      "selected_strength": selected},
        "test": [_summary(test, width, selected) for width in widths],
        "test_per_seed": test,
        "limitations": ["A pilot subset cannot support a full-dataset claim." if manifest.get("pilot_limit_per_split") else "Full prepared split was evaluated.",
                        "Scheduling recall, not emitter deinterleaving accuracy.",
                        "Receiver energy and detector responses are modeled, not measured IQ.",
                        "Confidence intervals resample independent recordings, not receiver seeds."],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 1.0, 4.0, 16.0, 64.0])
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    result = evaluate(args.grids, strengths=args.strengths, widths=args.widths, seeds=args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"selection": result["selection"], "test": result["test"]}, indent=2))


if __name__ == "__main__":
    main()
