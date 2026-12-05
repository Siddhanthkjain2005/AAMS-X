"""Compact CNN for solar-burst morphology in frequency-time images."""

from torch import nn


class SolarCNN(nn.Sequential):
    def __init__(self, classes: int):
        super().__init__(
            nn.AvgPool2d(2),
            nn.Conv2d(1, 24, 5, padding=2, bias=False),
            nn.BatchNorm2d(24), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 80, 3, padding=1, bias=False),
            nn.BatchNorm2d(80), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Dropout(0.25), nn.Linear(80 * 16, classes),
        )
