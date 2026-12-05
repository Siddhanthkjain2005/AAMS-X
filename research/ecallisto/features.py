"""Summarize morphology in archived solar spectrograms for CPU baselines."""

import numpy as np


def _tiles(images: np.ndarray, grid: int) -> np.ndarray:
    count, height, width = images.shape
    return images.reshape(count, grid, height // grid, grid, width // grid)


def solar_features(images: np.ndarray) -> np.ndarray:
    # Center each frequency row using its own observed time series. Retain the
    # original brightness tiles as a separate feature alongside residuals.
    residual = images - np.median(images, axis=2, keepdims=True)
    time = np.diff(residual, axis=2, prepend=residual[:, :, :1])
    frequency = np.diff(residual, axis=1, prepend=residual[:, :1, :])
    outputs = []
    for channel in (images, residual.clip(0), np.abs(time), np.abs(frequency), (time * frequency).clip(0)):
        tiles = _tiles(channel, 8)
        outputs.append(tiles.mean(axis=(2, 4)).reshape(len(images), -1))
        outputs.append(tiles.max(axis=(2, 4)).reshape(len(images), -1))
    outputs.extend((np.std(residual, axis=1), np.std(residual, axis=2)))
    return np.concatenate(outputs, axis=1)
