import pytest
import torch

from pcc.models.layers import farthest_point_sampling, gather_neighbors, knn_indices
from pcc.models.local_net import LocalNet
from pcc.models.transformer import Attention, PointTransformer

SMALL = {"k": 4, "channels": (16, 16, 32), "embedding": 32}
SMALL_TRANSFORMER = {"channels": 32, "n_layers": 2, "centers": (64, 32), "k": 8, "embedding": 32}


def test_knn_matches_direct_distances():
    xyz = torch.randn(3, 60, 3, generator=torch.Generator().manual_seed(0))
    direct = (xyz[:, :, None] - xyz[:, None]).norm(dim=3).argsort(dim=2)[:, :, :7]
    index = knn_indices(xyz, 7)
    assert torch.equal(index, direct)
    neighbors = gather_neighbors(xyz.transpose(1, 2), index)
    assert torch.equal(neighbors[1, :, 5, 3], xyz[1, index[1, 5, 3]])


def test_knn_with_separate_query():
    xyz, query = torch.randn(2, 50, 3), torch.randn(2, 9, 3)
    direct = (query[:, :, None] - xyz[:, None]).norm(dim=3).argsort(dim=2)[:, :, :5]
    assert torch.equal(knn_indices(xyz, 5, query), direct)


def test_knn_is_not_affected_by_mixed_precision():
    xyz = torch.randn(2, 500, 3, generator=torch.Generator().manual_seed(0))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = knn_indices(xyz, 16)
    assert torch.equal(mixed, knn_indices(xyz, 16))


def test_farthest_point_sampling_matches_direct_algorithm():
    xyz = torch.randn(2, 40, 3, generator=torch.Generator().manual_seed(1))
    index = farthest_point_sampling(xyz, 12)
    for cloud, chosen in zip(xyz, index.tolist()):
        distance = torch.cdist(cloud, cloud)
        assert chosen[0] == (cloud - cloud.mean(0)).norm(dim=1).argmax()
        for i in range(1, 12):
            assert chosen[i] == distance[:, chosen[:i]].amin(dim=1).argmax()


def test_plain_attention_matches_pytorch_reference():
    torch.manual_seed(0)
    layer, x = Attention(32, offset=False), torch.randn(2, 32, 20)
    q, k, v = (m(x).transpose(1, 2) for m in (layer.query, layer.key, layer.value))
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(layer.weights(x) @ v, reference, atol=1e-5, rtol=1e-4)


def test_offset_attention_rows_sum_to_one():
    weights = Attention(32).weights(torch.randn(2, 32, 20))
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=2), torch.ones(2, 20))


@pytest.mark.parametrize(
    "build",
    [
        lambda: LocalNet(10, **SMALL),
        lambda: LocalNet(10, use_neighbors=False, **SMALL),
        lambda: PointTransformer(10, **SMALL_TRANSFORMER),
        lambda: PointTransformer(10, offset=False, **SMALL_TRANSFORMER),
    ],
    ids=["local", "pointwise", "offset", "plain"],
)
def test_output_does_not_depend_on_point_order(build):
    torch.manual_seed(0)
    model = build().eval()
    xyz = torch.randn(2, 128, 3)
    with torch.no_grad():
        a, b = model(xyz), model(xyz[:, torch.randperm(128)])
    assert a.shape == (2, 10)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("build", [lambda: LocalNet(3, **SMALL), lambda: PointTransformer(3, **SMALL_TRANSFORMER)])
def test_gradients_are_finite_for_duplicate_points(build):
    model = build()
    model(torch.zeros(2, 64, 3)).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("build", [lambda: LocalNet(10, **SMALL), lambda: PointTransformer(10, k=32)], ids=["local", "transformer"])
def test_sparse_cloud_does_not_depend_on_point_order(build):
    torch.manual_seed(0)
    model, xyz = build().eval(), torch.randn(2, 64, 3)
    with torch.no_grad():
        torch.testing.assert_close(model(xyz), model(xyz[:, torch.randperm(64)]), atol=1e-4, rtol=1e-3)
