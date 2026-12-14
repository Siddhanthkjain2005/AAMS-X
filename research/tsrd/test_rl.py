import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env

from .prepare import prepare
from .rl import RadarEnv
from .test_pipeline import _source


def test_rl_env_and_short_dqn_training(tmp_path):
    root = tmp_path / "raw"
    for split in ("train", "val", "test"):
        _source(root, split, 0)
    out = tmp_path / "grids"
    manifest = prepare(root, out, revision="fixture-immutable-commit", slots=24, bands=8)
    train = [row for row in manifest["recordings"] if row["split"] == "train"]
    env = RadarEnv(out, train, (24, 8), 2, evaluation=True)
    check_env(env, warn=True)
    observation, _ = env.reset(seed=4)
    assert observation.shape == (33,)
    _, _, _, _, info = env.step(0)
    assert "true_positives" in info
    model = DQN("MlpPolicy", env, seed=4, learning_starts=0, buffer_size=32,
                batch_size=4, train_freq=1, gradient_steps=1, verbose=0)
    model.learn(total_timesteps=2)
    action, _ = model.predict(observation, deterministic=True)
    assert env.action_space.contains(int(action))
