import pytest
import torch

from pcc.models.layers import gather_neighbors, knn_indices
from pcc.models.local_net import LocalNet

SMALL = {"k": 4, "channels": (16, 16, 32), "embedding": 32}


def test_knn_matches_direct_distances():
    xyz = torch.randn(3, 60, 3, generator=torch.Generator().manual_seed(0))
    direct = (xyz[:, :, None] - xyz[:, None]).norm(dim=3).argsort(dim=2)[:, :, :7]
    index = knn_indices(xyz, 7)
    assert torch.equal(index, direct)
    neighbors = gather_neighbors(xyz.transpose(1, 2), index)
    assert torch.equal(neighbors[1, :, 5, 3], xyz[1, index[1, 5, 3]])


@pytest.mark.parametrize("use_neighbors", [True, False])
def test_output_does_not_depend_on_point_order(use_neighbors):
    torch.manual_seed(0)
    model = LocalNet(10, use_neighbors=use_neighbors, **SMALL).eval()
    xyz = torch.randn(2, 128, 3)
    with torch.no_grad():
        a, b = model(xyz), model(xyz[:, torch.randperm(128)])
    assert a.shape == (2, 10)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_gradients_are_finite_for_duplicate_points():
    model = LocalNet(3, **SMALL)
    model(torch.zeros(2, 64, 3)).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
