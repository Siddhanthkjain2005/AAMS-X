"""Small patch Transformer for contextual solar spectrogram classification."""

import torch
from torch import nn

from .images import IMAGE_SIZE


class SolarTransformer(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        patch_width, dimension = 12, 64
        self.patch = nn.Conv2d(1, dimension, kernel_size=patch_width, stride=patch_width)
        patches = (IMAGE_SIZE // patch_width) ** 2
        self.position = nn.Parameter(torch.zeros(1, patches, dimension))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dimension, nhead=4, dim_feedforward=128, dropout=0.15,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, classes))

    def forward(self, images):
        tokens = self.patch(images).flatten(2).transpose(1, 2)
        encoded = self.encoder(tokens + self.position)
        return self.head(encoded.mean(dim=1))
