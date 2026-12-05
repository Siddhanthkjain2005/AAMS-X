"""Mild training-only perturbations that preserve solar burst drift direction."""

import torch


def perturb(images: torch.Tensor) -> torch.Tensor:
    count, _, _, width = images.shape
    shape = (count, 1, 1, 1)
    gain = 0.85 + 0.30 * torch.rand(shape, device=images.device)
    offset = 0.08 * (torch.rand(shape, device=images.device) - 0.5)
    noisy = (images * gain + offset + 0.012 * torch.randn_like(images)).clamp(0, 1)

    # Fill a short time gap with that recording's frequency-row background.
    left_edge = torch.randint(width, shape, device=images.device)
    gap_width = torch.randint(0, 5, shape, device=images.device)
    columns = torch.arange(width, device=images.device)
    gap = (columns >= left_edge) & (columns < left_edge + gap_width)
    return torch.where(gap, noisy.median(dim=-1, keepdim=True).values, noisy)
