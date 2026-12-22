"""Augmentacija grupe oblaka (B, N, 3) direktno na uređaju na kom se trenira."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class AugmentConfig:
    scale: float = 1.5  # svaka osa se množi slučajnim brojem iz [1/scale, scale]
    shift: float = 0.2
    jitter: float = 0.01
    rotate_z: bool = False  # ModelNet10 je orijentisan, pa je rotacija podrazumevano isključena


def subsample(points: Tensor, n_points: int) -> Tensor:
    """Za svaki oblak bira drugačiji slučajan podskup tačaka, bez ponavljanja."""
    b, n, _ = points.shape
    index = torch.rand(b, n, device=points.device).topk(n_points, dim=1).indices
    return points.gather(1, index.unsqueeze(2).expand(-1, -1, 3))


def rotation_z(angle: Tensor) -> Tensor:
    c, s, zero, one = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack([c, s, zero, -s, c, zero, zero, zero, one], dim=1).reshape(-1, 3, 3)


def augment(points: Tensor, config: AugmentConfig) -> Tensor:
    b, device = len(points), points.device
    if config.rotate_z:
        points = points @ rotation_z(2 * math.pi * torch.rand(b, device=device))
    if config.scale > 1:
        # Uniformno u logaritmu, da smanjivanje i uvećavanje budu jednako verovatni.
        exponent = 2 * torch.rand(b, 1, 3, device=device) - 1
        points = points * config.scale**exponent
    if config.shift > 0:
        points = points + config.shift * (2 * torch.rand(b, 1, 3, device=device) - 1)
    if config.jitter > 0:
        points = points + config.jitter * torch.randn_like(points)
    return points
