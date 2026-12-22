import numpy as np

from pcc.data.synthetic import make_shape
from pcc.features.handcrafted import FEATURE_NAMES, cloud_features, extract_features


def test_names_match_columns_and_values_are_finite():
    rng = np.random.default_rng(0)
    clouds = np.stack([make_shape(s, 512, rng) for s in ("sphere", "torus")] + [np.zeros((512, 3))])
    x = extract_features(clouds)
    assert x.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(x).all()


def test_invariant_to_rotation_about_vertical_axis():
    rng = np.random.default_rng(1)
    cloud = make_shape("torus", 1024, rng) * [1.0, 0.6, 0.8]
    c, s = np.cos(0.7), np.sin(0.7)
    rotated = cloud @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    # Tačka na granici intervala sme da pređe u susedni zbog zaokruživanja.
    np.testing.assert_allclose(cloud_features(rotated), cloud_features(cloud), atol=2 / 1024)


def test_shape_descriptors_have_expected_meaning():
    rng = np.random.default_rng(2)
    value = lambda cloud: dict(zip(FEATURE_NAMES, cloud_features(cloud), strict=True))
    line = rng.uniform(-1, 1, (1000, 1)) * [1.0, 0, 0]
    plane = rng.uniform(-0.7, 0.7, (1000, 3)) * [1, 1, 0]
    assert value(line)["linearity"] > 0.99
    assert value(plane)["planarity"] > 0.9
    assert value(make_shape("sphere", 1000, rng))["sphericity"] > 0.9
