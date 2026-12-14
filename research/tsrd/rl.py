"""Train DQN or PPO on partial receiver observations, then test once.

Each episode uses one publisher stare recording. The policy receives only
past selected-window detections, its belief and public receiver geometry.
Ground truth is used by the evaluator, never in the policy observation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import DQN, PPO

from backend.contracts import Action, ReceiverConfig
from backend.receiver import Receiver
from backend.scheduler.belief import Belief

from .train_eval import _evaluate, _load_grid, _recordings, _summary, oracle_ceiling


class RadarEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, root: Path, rows: list[dict], shape: tuple[int, int], width: int,
                 *, evaluation: bool = False):
        super().__init__()
        self.root, self.rows, self.shape, self.width = root, rows, shape, width
        self.evaluation = evaluation
        self.action_space = spaces.Discrete(shape[1] - width + 1)
        self.observation_space = spaces.Box(0, 1, shape=(4 * shape[1] + 1,), dtype=np.float32)
        self.row_by_sha = {row["source_sha256"]: row for row in rows}
        self.row = None
        self.step_index = 0
        self.truth = None
        self.receiver = None
        self.belief = None
        self.energy = self.detection_uniform = self.false_alarm_uniform = None
        self.previous = None

    def _observation(self) -> np.ndarray:
        assert self.belief is not None
        age = np.where(self.belief.last_visit >= 0,
                       self.step_index - self.belief.last_visit, self.shape[0])
        previous_mask = np.zeros(self.shape[1], dtype=np.float32)
        if self.previous is not None:
            previous_mask[self.previous:self.previous + self.width] = 1
        return np.concatenate((self.belief.mean, self.belief.uncertainty,
                               np.clip(age / self.shape[0], 0, 1), previous_mask,
                               [self.step_index / self.shape[0]])).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.row = (self.row_by_sha[options["source_sha256"]] if "source_sha256" in options
                    else self.rows[int(self.np_random.integers(len(self.rows)))])
        self.truth = _load_grid(self.root, self.row, self.shape)
        self.step_index = 0
        self.previous = None
        slot_ms = self.row["time_duration_us"] / self.shape[0] / 1000
        config = ReceiverConfig(bands=self.shape[1], window_width=self.width,
                                frequency_min_mhz=0, frequency_max_mhz=18_000,
                                slot_ms=slot_ms, min_dwell_ms=1, retune_ms=1,
                                scan_latency_ms=0.5)
        self.receiver = Receiver(config)
        self.belief = Belief(self.shape[1])
        repetition = int(options.get("repetition", 0))
        world_seed = int(self.row["source_sha256"][:8], 16) ^ (repetition + 42)
        rng = np.random.default_rng(world_seed)
        self.energy = (config.noise_floor_db + config.snr_db * self.truth +
                       rng.normal(0, config.noise_std_db, self.shape)).astype(np.float32)
        self.detection_uniform = rng.random(self.shape)
        self.false_alarm_uniform = rng.random(self.shape)
        return self._observation(), {}

    def step(self, action: int):
        start = int(action)
        if not self.action_space.contains(start):
            raise ValueError("Illegal contiguous receiver window")
        t = self.step_index
        selected = slice(start, start + self.width)
        observation = self.receiver.observe(t, Action(start, self.width),
                                            self.energy[t, selected],
                                            self.detection_uniform[t, selected],
                                            self.false_alarm_uniform[t, selected])
        for value in observation.values:
            self.belief.update(t, value)
        # This reward is available from the receiver itself, including false
        # alarms. Hidden truth is used only for held-out scoring below.
        reward = sum(value.detected for value in observation.values) / self.width
        reward -= 0.05 * observation.retune_cost
        true_positives = sum(value.detected and self.truth[t, value.band]
                             for value in observation.values)
        self.previous = start
        self.step_index += 1
        self.belief.advance(self.step_index)
        terminated = self.step_index >= self.shape[0]
        info = {"true_positives": int(true_positives)} if self.evaluation else {}
        return self._observation(), float(reward), terminated, False, info


def score_model(model, env: RadarEnv, rows: list[dict], seeds: int) -> dict:
    per_record = []
    for row in rows:
        active = int(_load_grid(env.root, row, env.shape).sum())
        if active == 0:
            continue
        recalls = []
        for repetition in range(seeds):
            observation, _ = env.reset(options={"source_sha256": row["source_sha256"],
                                                "repetition": repetition})
            hits = 0
            done = False
            while not done:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, done, _, info = env.step(int(action))
                hits += info["true_positives"]
            recalls.append(hits / active)
        per_record.append({"source_sha256": row["source_sha256"],
                           "recall": float(np.mean(recalls)),
                           "oracle_ceiling": oracle_ceiling(env.truth, env.width)})
    return {"independent_recordings": len(per_record),
            "mean_recall": float(np.mean([row["recall"] for row in per_record])) if per_record else None,
            "mean_oracle_ceiling": float(np.mean([row["oracle_ceiling"] for row in per_record]))
            if per_record else None,
            "per_recording": per_record}


def train(root: Path, out: Path, *, algorithm: str, width: int, rounds: int,
          timesteps_per_round: int, validation_seeds: int, test_seeds: int,
          require_gpu: bool = False) -> dict:
    if algorithm not in {"dqn", "ppo"} or rounds < 1 or timesteps_per_round < 1:
        raise ValueError("Choose DQN/PPO and positive training budget")
    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError("Vertex AI NVIDIA GPU was requested but PyTorch cannot see CUDA")
    manifest, splits = _recordings(root)
    shape = manifest["slots"], manifest["bands"]
    if not 1 <= width <= shape[1]:
        raise ValueError("Illegal receiver width")
    train_env = RadarEnv(root, splits["train"], shape, width)
    val_env = RadarEnv(root, splits["val"], shape, width, evaluation=True)
    cls = {"dqn": DQN, "ppo": PPO}[algorithm]
    model = cls("MlpPolicy", train_env, seed=20261214, verbose=0,
                policy_kwargs={"net_arch": [256, 256]}, device="auto")
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = -np.inf
    best_round = None
    for number in range(1, rounds + 1):
        model.learn(total_timesteps=timesteps_per_round, reset_num_timesteps=False)
        result = score_model(model, val_env, splits["val"], validation_seeds)
        score = result["mean_recall"]
        if score is None:
            raise ValueError("No occupied validation recording")
        history.append({"round": number, "timesteps": number * timesteps_per_round,
                        "validation_mean_recall": score})
        if score > best_score:
            best_score, best_round = score, number
            model.save(out / "best_model")
        print(f"round {number}: validation recall {score:.4f}", flush=True)
    # Test is opened only after checkpoint selection has finished.
    best = cls.load(out / "best_model.zip", device="auto")
    test_env = RadarEnv(root, splits["test"], shape, width, evaluation=True)
    test = score_model(best, test_env, splits["test"], test_seeds)
    baseline_rows = _evaluate(root, splits["test"], shape, np.zeros(shape[1]),
                              [0.0], [width], test_seeds, True)
    baseline = _summary(baseline_rows, width, 0.0)
    control = {row["source_sha256"]: row["recall"] for row in test["per_recording"]}
    baseline_by_source = {}
    for row in baseline_rows:
        baseline_by_source.setdefault(row["source_sha256"], []).append(row["recall"]["0.0"])
    deltas = [control[sha] - float(np.mean(values)) for sha, values in baseline_by_source.items()
              if sha in control]
    result = {"schema_version": 1, "algorithm": algorithm, "width": width,
              "source_revision": manifest["revision"],
              "pilot_limit_per_split": manifest.get("pilot_limit_per_split"),
              "training_recordings": len(splits["train"]),
              "validation_recordings": len(splits["val"]),
              "best_round": best_round, "validation_history": history,
              "test": test, "thompson_and_fixed_test": baseline,
              "paired_mean_delta_vs_thompson": float(np.mean(deltas)) if deltas else None,
              "metric": "global occupancy recall under modeled receiver",
              "policy_input": "selected-window observations only"}
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algorithm", choices=["dqn", "ppo"], required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--timesteps-per-round", type=int, default=100_000)
    parser.add_argument("--validation-seeds", type=int, default=1)
    parser.add_argument("--test-seeds", type=int, default=3)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    result = train(args.grids, args.out, algorithm=args.algorithm, width=args.width,
                   rounds=args.rounds, timesteps_per_round=args.timesteps_per_round,
                   validation_seeds=args.validation_seeds, test_seeds=args.test_seeds,
                   require_gpu=args.require_gpu)
    print(json.dumps({"best_round": result["best_round"], "test": result["test"]["mean_recall"],
                      "thompson": result["thompson_and_fixed_test"]["thompson_mean_recall"]}, indent=2))


if __name__ == "__main__":
    main()
