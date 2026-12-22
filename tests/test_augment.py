import math

import torch

from pcc.data.augment import AugmentConfig, augment, rotation_z, subsample


def test_subsample_selects_distinct_existing_points():
    points = torch.arange(200.0).reshape(1, 200, 1).expand(4, -1, 3)
    chosen = subsample(points, 50)
    assert chosen.shape == (4, 50, 3)
    assert all(len(row.unique()) == 50 for row in chosen[:, :, 0])


def test_rotation_keeps_height_and_distances():
    points = torch.randn(5, 30, 3)
    rotated = augment(points, AugmentConfig(scale=1, shift=0, jitter=0, rotate_z=True))
    torch.testing.assert_close(rotated[..., 2], points[..., 2])
    torch.testing.assert_close(rotated.norm(dim=2), points.norm(dim=2))
    assert not torch.allclose(rotated, points)
    quarter = torch.tensor([[1.0, 0, 0]]) @ rotation_z(torch.tensor([math.pi / 2]))[0]
    torch.testing.assert_close(quarter, torch.tensor([[0.0, 1, 0]]), atol=1e-6, rtol=0)


def test_scale_stays_within_limits():
    scaled = augment(torch.ones(500, 1, 3), AugmentConfig(scale=1.5, shift=0, jitter=0))
    assert scaled.min() >= 1 / 1.5 - 1e-6 and scaled.max() <= 1.5 + 1e-6
