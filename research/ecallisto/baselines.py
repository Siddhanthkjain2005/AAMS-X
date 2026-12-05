"""Deterministic majority, logistic, and tree baselines for solar events."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def create_baseline(name: str, seed: int, threads: int):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logistic":
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=0.04, max_iter=500, class_weight="balanced"),
        )
    if name == "trees":
        return ExtraTreesClassifier(
            n_estimators=320, min_samples_leaf=2, class_weight="balanced", random_state=seed,
            n_jobs=threads,
        )
    raise ValueError(f"Unknown statistical model {name}")
