import numpy as np

from pcc.data import synthetic


def test_points_satisfy_surface_equations():
    rng = np.random.default_rng(0)
    np.testing.assert_allclose(np.linalg.norm(synthetic._sphere(2000, rng), axis=1), 1)
    np.testing.assert_allclose(np.abs(synthetic._cube(2000, rng)).max(axis=1), 1)
    x, y, z = synthetic._cylinder(2000, rng).T
    np.testing.assert_allclose(np.maximum(np.hypot(x, y), np.abs(z)), 1)
    x, y, z = synthetic._torus(2000, rng).T
    np.testing.assert_allclose((np.hypot(x, y) - 1) ** 2 + z**2, 0.4**2)


def test_dataset_is_reproducible_and_balanced():
    x1, y1 = synthetic.make_dataset(5, 128, seed=3)
    x2, _ = synthetic.make_dataset(5, 128, seed=3)
    assert x1.shape == (20, 128, 3) and x1.dtype == np.float32
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(np.bincount(y1), [5] * 4)
