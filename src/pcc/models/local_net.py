"""Sopstvena arhitektura: mreža sa lokalnim susedstvima rastućeg dometa.

Oslanja se na deljeni MLP i globalni pooling iz PointNet-a (Qi i dr., 2017) i na
ivična obeležja iz DGCNN-a (Wang i dr., 2019). Razlike u odnosu na DGCNN:

- graf suseda se računa jednom, u prostoru koordinata, umesto u svakom sloju;
- domet raste dilatacijom: blok sa dilatacijom d uzima svakog d-tog od k·d suseda;
- ivica sadrži i relativni položaj i rastojanje, pa geometrija ostaje dostupna u dubljim blokovima;
- susedi se sažimaju i maksimumom i prosekom, a blokovi imaju rezidualne veze.
"""

import torch
from torch import Tensor, nn

from pcc.models.layers import classification_head, gather_neighbors, global_pool, knn_indices, shared_mlp


class LocalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.edge_mlp = shared_mlp([2 * c_in + 4, c_out, c_out], dims=2)
        self.merge = nn.Sequential(nn.Conv1d(2 * c_out, c_out, 1, bias=False), nn.BatchNorm1d(c_out))
        self.skip = nn.Identity() if c_in == c_out else nn.Conv1d(c_in, c_out, 1, bias=False)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, features: Tensor, geometry: Tensor, index: Tensor) -> Tensor:
        center = features.unsqueeze(3).expand(-1, -1, -1, index.shape[2])
        difference = gather_neighbors(features, index) - center
        edges = self.edge_mlp(torch.cat([center, difference, geometry], dim=1))
        pooled = torch.cat([edges.amax(dim=3), edges.mean(dim=3)], dim=1)
        return self.activation(self.merge(pooled) + self.skip(features))


class PointBlock(nn.Module):
    """Zamena za LocalBlock bez susedstva; koristi se u ablaciji."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.mlp = shared_mlp([c_in, c_out, c_out], dims=1)
        self.merge = nn.Sequential(nn.Conv1d(c_out, c_out, 1, bias=False), nn.BatchNorm1d(c_out))
        self.skip = nn.Identity() if c_in == c_out else nn.Conv1d(c_in, c_out, 1, bias=False)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, features: Tensor) -> Tensor:
        return self.activation(self.merge(self.mlp(features)) + self.skip(features))


class LocalNet(nn.Module):
    def __init__(
        self,
        n_classes: int,
        k: int = 16,
        channels: tuple[int, ...] = (64, 128, 256),
        dilations: tuple[int, ...] = (1, 2, 4),
        embedding: int = 512,
        dropout: float = 0.5,
        use_neighbors: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) != len(dilations):
            raise ValueError("Svaki blok mora imati svoju dilataciju.")
        self.k, self.dilations, self.use_neighbors = k, tuple(dilations), use_neighbors
        block = LocalBlock if use_neighbors else PointBlock
        self.stem = shared_mlp([3, channels[0]], dims=1)
        self.blocks = nn.ModuleList(
            block(c_in, c_out) for c_in, c_out in zip((channels[0], *channels[:-1]), channels, strict=True)
        )
        self.fuse = shared_mlp([sum(channels), embedding], dims=1)
        self.head = classification_head(2 * embedding, (256, 128), n_classes, dropout)

    def point_features(self, xyz: Tensor) -> Tensor:
        """Obeležja svake tačke pre globalnog pooling-a, (B, embedding, N)."""
        points = xyz.transpose(1, 2)
        features = self.stem(points)
        if self.use_neighbors:
            neighbors = knn_indices(xyz, self.k * max(self.dilations))
        outputs = []
        for block, dilation in zip(self.blocks, self.dilations, strict=True):
            if self.use_neighbors:
                index = neighbors[:, :, : self.k * dilation : dilation]
                offset = gather_neighbors(points, index) - points.unsqueeze(3)
                # eps čuva gradijent konačnim za tačku koja je sama sebi sused.
                distance = (offset.square().sum(dim=1, keepdim=True) + 1e-12).sqrt()
                features = block(features, torch.cat([offset, distance], dim=1), index)
            else:
                features = block(features)
            outputs.append(features)
        return self.fuse(torch.cat(outputs, dim=1))

    def forward(self, xyz: Tensor) -> Tensor:
        """Oblak (B, N, 3) preslikava u logite (B, n_classes)."""
        return self.head(global_pool(self.point_features(xyz)))
