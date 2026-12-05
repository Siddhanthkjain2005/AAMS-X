"""Reuse a frozen ResNet-18 representation to classify solar spectrograms."""

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


@torch.inference_mode()
def resnet_features(images: np.ndarray, device: torch.device) -> np.ndarray:
    base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    base.fc = nn.Identity()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)
    batches = []
    for batch in torch.from_numpy(images[:, None]).split(64):
        rgb = (batch.to(device).expand(-1, 3, -1, -1) - mean) / std
        batches.append(base(rgb).cpu().numpy())
    return np.concatenate(batches)
