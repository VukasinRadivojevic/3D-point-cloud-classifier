import numpy as np
import pytest

from pcc.data.sampling import normalize_unit_sphere, sample_surface

VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 5], [3, 0, 5], [0, 3, 5]], dtype=float)
FACES = np.array([[0, 1, 2], [3, 4, 5]])


def test_points_lie_on_triangles():
    p = sample_surface(VERTICES, FACES, 5000, np.random.default_rng(0))
    size = np.where(p[:, 2] < 2.5, 1.0, 3.0)
    assert np.all(np.isclose(p[:, 2], 0) | np.isclose(p[:, 2], 5))
    assert np.all(p[:, :2] >= 0) and np.all(p[:, 0] + p[:, 1] <= size + 1e-9)


def test_sampling_is_uniform_by_area():
    p = sample_surface(VERTICES, FACES, 40000, np.random.default_rng(0))
    large = p[p[:, 2] > 2.5]
    assert len(large) / len(p) == pytest.approx(0.9, abs=0.01)
    np.testing.assert_allclose(large.mean(axis=0), [1, 1, 5], atol=0.03)


def test_degenerate_mesh_is_rejected():
    with pytest.raises(ValueError):
        sample_surface(VERTICES, np.array([[0, 0, 1]]), 10, np.random.default_rng(0))


def test_normalization():
    p = normalize_unit_sphere(np.random.default_rng(0).normal(3, 7, size=(500, 3)))
    np.testing.assert_allclose(p.mean(axis=0), 0, atol=1e-12)
    assert np.linalg.norm(p, axis=1).max() == pytest.approx(1)
    assert np.isfinite(normalize_unit_sphere(np.ones((5, 3)))).all()
