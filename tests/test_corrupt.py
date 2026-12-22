import numpy as np
import pytest

from pcc.data.corrupt import LEVELS, Condition, all_conditions, corrupt

CLOUDS = np.random.default_rng(0).normal(size=(4, 2048, 3)).astype(np.float32)


@pytest.mark.parametrize("kind", LEVELS)
def test_easiest_level_leaves_clouds_unchanged(kind):
    np.testing.assert_allclose(corrupt(CLOUDS, Condition(kind, LEVELS[kind][0])), CLOUDS[:, :1024], atol=1e-6)


def test_strength_and_reproducibility():
    for condition in all_conditions():
        out = corrupt(CLOUDS, condition)
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, corrupt(CLOUDS, condition))
    noise = corrupt(CLOUDS, Condition("noise", 0.05)) - CLOUDS[:, :1024]
    assert noise.std() == pytest.approx(0.05, rel=0.03)
    rotated = corrupt(CLOUDS, Condition("rotation", 180))
    np.testing.assert_allclose(rotated[..., 2], CLOUDS[:, :1024, 2], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=2), np.linalg.norm(CLOUDS[:, :1024], axis=2), rtol=1e-5)
    assert not np.allclose(rotated, CLOUDS[:, :1024])
    assert corrupt(CLOUDS, Condition("points", 64)).shape == (4, 64, 3)
