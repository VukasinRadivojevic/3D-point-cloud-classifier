"""Point Cloud Transformer (PCT), reprodukcija arhitekture iz rada:

M.-H. Guo, J.-X. Cai, Z.-N. Liu, T.-J. Mu, R. R. Martin, S.-M. Hu,
"PCT: Point cloud transformer", Computational Visual Media 7, 2021.

Kod je pisan samostalno na osnovu opisa u radu.
"""

import torch
from torch import Tensor, nn

from pcc.models.layers import (
    classification_head,
    farthest_point_sampling,
    gather_neighbors,
    global_pool,
    knn_indices,
    shared_mlp,
)


class NeighborEmbedding(nn.Module):
    """Smanjuje broj tačaka i u svaku preostalu upisuje obeležja njene okoline."""

    def __init__(self, c_in: int, c_out: int, n_centers: int, k: int) -> None:
        super().__init__()
        self.n_centers, self.k = n_centers, k
        self.mlp = shared_mlp([2 * c_in, c_out, c_out], dims=2)

    def forward(self, xyz: Tensor, features: Tensor) -> tuple[Tensor, Tensor]:
        # Za retke oblake zadržavaju se sve tačke, bez ponavljanja.
        centers = farthest_point_sampling(xyz, min(self.n_centers, xyz.shape[1]))
        center_xyz = xyz.gather(1, centers.unsqueeze(2).expand(-1, -1, 3))
        center_features = gather_neighbors(features, centers.unsqueeze(2))
        neighbors = gather_neighbors(features, knn_indices(xyz, self.k, center_xyz))
        edges = torch.cat([neighbors - center_features, center_features.expand_as(neighbors)], dim=1)
        return center_xyz, self.mlp(edges).amax(dim=3)


class Attention(nn.Module):
    """Pažnja sa jednom glavom nad tačkama, u dve varijante.

    offset=False: A = softmax(QKᵀ / √d), izlaz = LBR(AV) + F.
    offset=True (iz PCT-a): softmax po prvoj dimenziji i L1 normalizacija po drugoj,
    izlaz = LBR(F - AV) + F. Razlika F - AV liči na Laplasijan grafa (I - A)F.
    """

    def __init__(self, channels: int, offset: bool = True) -> None:
        super().__init__()
        self.offset = offset
        self.query = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.key = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.value = nn.Conv1d(channels, channels, 1, bias=False)
        self.output = shared_mlp([channels, channels], dims=1)

    def weights(self, features: Tensor) -> Tensor:
        """Matrica (B, N, N); red i sadrži težine sa kojima tačka i sabira vrednosti ostalih."""
        query, key = self.query(features), self.key(features)
        energy = (query.transpose(1, 2) @ key).float()
        if self.offset:
            attention = energy.softmax(dim=1)
            return attention / (attention.sum(dim=2, keepdim=True) + 1e-9)
        return (energy / query.shape[1] ** 0.5).softmax(dim=2)

    def forward(self, features: Tensor) -> Tensor:
        attention = self.weights(features).to(features.dtype)
        attended = (attention @ self.value(features).transpose(1, 2)).transpose(1, 2)
        return self.output(features - attended if self.offset else attended) + features


class PointTransformer(nn.Module):
    def __init__(
        self,
        n_classes: int,
        channels: int = 256,
        n_layers: int = 4,
        centers: tuple[int, int] = (512, 256),
        k: int = 32,
        embedding: int = 1024,
        dropout: float = 0.5,
        offset: bool = True,
    ) -> None:
        super().__init__()
        self.stem = shared_mlp([3, channels // 4, channels // 4], dims=1)
        self.group1 = NeighborEmbedding(channels // 4, channels // 2, centers[0], k)
        self.group2 = NeighborEmbedding(channels // 2, channels, centers[1], k)
        self.layers = nn.ModuleList(Attention(channels, offset) for _ in range(n_layers))
        self.fuse = shared_mlp([(n_layers + 1) * channels, embedding], dims=1)
        self.head = classification_head(2 * embedding, (256, 256), n_classes, dropout)

    def forward(self, xyz: Tensor) -> Tensor:
        """Oblak (B, N, 3) preslikava u logite (B, n_classes)."""
        features = self.stem(xyz.transpose(1, 2))
        centers, features = self.group1(xyz, features)
        _, features = self.group2(centers, features)
        outputs = [features]
        for layer in self.layers:
            outputs.append(layer(outputs[-1]))
        return self.head(global_pool(self.fuse(torch.cat(outputs, dim=1))))
