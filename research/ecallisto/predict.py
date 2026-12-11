"""Classify a processed e-CALLISTO spectrogram using a local benchmark checkpoint."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from .features import solar_features
from .images import load_image
from .records import CLASSES
from .training import ARCHITECTURES, neural_probabilities
from .transfer import resnet_features


SINGLE_MODELS = ("majority", "logistic", "trees", "cnn-clean", "resnet18", *ARCHITECTURES)


def predict(name: str, checkpoint: Path, image: Path) -> dict:
    if name == "ensemble":
        analysis = json.loads(checkpoint.read_text(encoding="utf-8"))
        members = analysis["ensemble_members"]
        if not members or len(set(members)) != len(members) or not set(members) <= set(SINGLE_MODELS):
            raise ValueError("The analysis does not define a valid ensemble")
        weights = np.array(analysis.get("ensemble_weights", np.ones(len(members))), dtype=float)
        if (weights.shape != (len(members),) or not np.isfinite(weights).all()
                or (weights < 0).any() or not np.isfinite(weights.sum()) or weights.sum() <= 0):
            raise ValueError("The analysis does not define valid ensemble weights")
        rows = []
        for member in members:
            suffix = ".pt" if member == "cnn-clean" or member in ARCHITECTURES else ".joblib"
            result = predict(member, checkpoint.with_name(f"{member}{suffix}"), image)
            rows.append([result["scores"][label] for label in CLASSES])
        row = np.average(rows, axis=0, weights=weights)
        return {"class": CLASSES[int(row.argmax())], "scores": dict(zip(CLASSES, map(float, row)))}

    device = torch.device("cpu")
    pixels = load_image(image)[None]
    if name == "cnn-clean" or name in ARCHITECTURES:
        architecture = "cnn" if name == "cnn-clean" else name
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["name"] != architecture:
            raise ValueError(f"Checkpoint contains {state['name']}, expected {architecture}")
        model = ARCHITECTURES[architecture](len(CLASSES))
        model.load_state_dict(state["state"])
        row = neural_probabilities(model, pixels, device)[0]
    else:
        if name == "majority":
            features = np.zeros((1, 1))
        elif name == "resnet18":
            features = resnet_features(pixels, device)
        else:
            features = solar_features(pixels)
        # scikit-learn checkpoints are loaded only from the caller's own run.
        row = joblib.load(checkpoint).predict_proba(features)[0]
    return {"class": CLASSES[int(row.argmax())], "scores": dict(zip(CLASSES, map(float, row)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*SINGLE_MODELS, "ensemble"))
    parser.add_argument("checkpoint", type=Path, help="A benchmark checkpoint, or analysis.json for an ensemble")
    parser.add_argument("image", type=Path, help="A processed, cropped e-CALLISTO PNG")
    args = parser.parse_args()
    print(json.dumps(predict(args.model, args.checkpoint, args.image), indent=2))


if __name__ == "__main__":
    main()
