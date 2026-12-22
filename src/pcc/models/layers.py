"""Zajednički slojevi za mreže nad oblacima tačaka. Tenzori su oblika (B, kanali, N[, k])."""

import torch
from torch import Tensor, nn


def knn_indices(xyz: Tensor, k: int, query: Tensor | None = None) -> Tensor:
    """Za svaku tačku iz query (B, M, 3) vraća indekse k najbližih iz xyz (B, N, 3).

    Susedi su sortirani po rastojanju, a rezultat je (B, M, k). Bez query se
    traže susedi samih tačaka, pa je prvi sused sama tačka (ili njen duplikat).
    """
    # Mešovita preciznost bi proizvod računala u 16 bita i zamenila deo bliskih suseda.
    with torch.autocast(xyz.device.type, enabled=False):
        xyz = xyz.float()
        query = xyz if query is None else query.float()
        # ||a - b||² = ||a||² - 2a·b + ||b||²
        distance = (query**2).sum(dim=2).unsqueeze(2) - 2 * query @ xyz.transpose(1, 2)
        distance = distance + (xyz**2).sum(dim=2).unsqueeze(1)
        return distance.topk(k, dim=2, largest=False, sorted=True).indices


@torch.no_grad()
def farthest_point_sampling(xyz: Tensor, n_samples: int) -> Tensor:
    """Bira n_samples tačaka koje ravnomerno pokrivaju oblak; vraća indekse (B, n_samples).

    Svaka nova tačka je ona najudaljenija od već izabranih. Prva je najudaljenija
    od težišta, pa izbor ne zavisi od redosleda tačaka.
    """
    b, n, _ = xyz.shape
    batch = torch.arange(b, device=xyz.device)
    chosen = torch.empty(b, n_samples, dtype=torch.long, device=xyz.device)
    current = (xyz - xyz.mean(dim=1, keepdim=True)).square().sum(dim=2).argmax(dim=1)
    nearest = torch.full((b, n), torch.inf, device=xyz.device, dtype=xyz.dtype)
    for i in range(n_samples):
        chosen[:, i] = current
        distance = (xyz - xyz[batch, current].unsqueeze(1)).square().sum(dim=2)
        nearest = torch.minimum(nearest, distance)
        current = nearest.argmax(dim=1)
    return chosen


def gather_neighbors(features: Tensor, index: Tensor) -> Tensor:
    """Za obeležja (B, C, N) i indekse (B, M, k) vraća obeležja suseda (B, C, M, k)."""
    b, c, _ = features.shape
    m, k = index.shape[1:]
    flat = index.reshape(b, 1, m * k).expand(-1, c, -1)
    return features.gather(2, flat).reshape(b, c, m, k)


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
