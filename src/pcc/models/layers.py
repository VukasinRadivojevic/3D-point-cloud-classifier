"""Zajednički slojevi za mreže nad oblacima tačaka. Tenzori su oblika (B, kanali, N[, k])."""

import torch
from torch import Tensor, nn


def knn_indices(xyz: Tensor, k: int) -> Tensor:
    """Indeksi k najbližih suseda za oblak (B, N, 3), sortirani po rastojanju.

    Prvi sused je sama tačka (ili tačka na istom mestu). Rezultat je (B, N, k).
    """
    # ||a - b||² = ||a||² - 2a·b + ||b||²
    squared = (xyz**2).sum(dim=2)
    distance = squared.unsqueeze(2) - 2 * xyz @ xyz.transpose(1, 2) + squared.unsqueeze(1)
    return distance.topk(k, dim=2, largest=False, sorted=True).indices


def gather_neighbors(features: Tensor, index: Tensor) -> Tensor:
    """Za obeležja (B, C, N) i indekse (B, N, k) vraća obeležja suseda (B, C, N, k)."""
    b, c, n = features.shape
    k = index.shape[2]
    flat = index.reshape(b, 1, n * k).expand(-1, c, -1)
    return features.gather(2, flat).reshape(b, c, n, k)


def shared_mlp(channels: list[int], dims: int) -> nn.Sequential:
    """MLP sa istim težinama za svaku tačku (dims=1) ili svaki par tačka-sused (dims=2)."""
    conv = nn.Conv1d if dims == 1 else nn.Conv2d
    norm = nn.BatchNorm1d if dims == 1 else nn.BatchNorm2d
    layers = []
    for c_in, c_out in zip(channels[:-1], channels[1:], strict=True):
        layers += [conv(c_in, c_out, 1, bias=False), norm(c_out), nn.LeakyReLU(0.2)]
    return nn.Sequential(*layers)


def classification_head(c_in: int, hidden: tuple[int, ...], n_classes: int, dropout: float) -> nn.Sequential:
    layers = []
    for c_out in hidden:
        layers += [nn.Linear(c_in, c_out, bias=False), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.2), nn.Dropout(dropout)]
        c_in = c_out
    return nn.Sequential(*layers, nn.Linear(c_in, n_classes))


def global_pool(features: Tensor) -> Tensor:
    """Spaja maksimum i prosek po tačkama; oba su invarijantna na njihov redosled."""
    return torch.cat([features.amax(dim=2), features.mean(dim=2)], dim=1)
