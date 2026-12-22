"""Geometrijska obeležja oblaka tačaka za klasične modele.

Sva obeležja su invarijantna na rotaciju oko vertikalne (z) ose. Očekuje se
oblak u jediničnoj sferi, sa tačkama u slučajnom redosledu.
"""

import numpy as np

HIST_BINS = 16
D2_BINS = 32
SLICES = 8
D2_SHIFTS = (1, 2, 3, 4)


def _names() -> list[str]:
    names = [f"pca_std_{i}" for i in range(3)] + ["linearity", "planarity", "sphericity"]
    names += ["horizontal_std_major", "horizontal_std_minor", "vertical_std"]
    names += ["extent_major", "extent_minor", "extent_z", "minor_to_major", "z_to_major"]
    names += [f"radius_hist_{i}" for i in range(HIST_BINS)]
    names += [f"horizontal_radius_hist_{i}" for i in range(HIST_BINS)]
    names += [f"height_hist_{i}" for i in range(HIST_BINS)]
    names += [f"slice_radius_{i}" for i in range(SLICES)]
    names += [f"d2_hist_{i}" for i in range(D2_BINS)]
    return names


FEATURE_NAMES = _names()


def _histogram(values: np.ndarray, bins: int, upper: float) -> np.ndarray:
    """Udeo vrednosti u jednakim intervalima [0, upper]."""
    index = np.clip((values / upper * bins).astype(np.int64), 0, bins - 1)
    return np.bincount(index, minlength=bins) / values.size


def cloud_features(points: np.ndarray) -> np.ndarray:
    p = points.astype(np.float64)
    p = p - p.mean(axis=0)
    eps = 1e-12

    # Sopstvene vrednosti kovarijanse opisuju da li je oblik izdužen, ravan ili zapreminski.
    variance = np.clip(np.linalg.eigvalsh(np.cov(p.T, bias=True))[::-1], 0, None)
    std = np.sqrt(variance)
    shape = np.array([std[0] - std[1], std[1] - std[2], std[2]]) / (std[0] + eps)

    # Glavne ose u horizontalnoj ravni daju dimenzije koje ne zavise od rotacije oko z.
    h_variance, h_axes = np.linalg.eigh(np.cov(p[:, :2].T, bias=True))
    horizontal = p[:, :2] @ h_axes[:, ::-1]
    h_std = np.sqrt(np.clip(h_variance[::-1], 0, None))
    z = p[:, 2]
    major, minor = np.ptp(horizontal, axis=0)
    height = np.ptp(z)

    radius = np.linalg.norm(p, axis=1)
    h_radius = np.linalg.norm(p[:, :2], axis=1)
    relative_z = (z - z.min()) / (height + eps)

    # Prosečna širina objekta po visinskim slojevima razlikuje npr. noge od ploče stola.
    layer = np.minimum((relative_z * SLICES).astype(np.int64), SLICES - 1)
    count = np.bincount(layer, minlength=SLICES)
    slice_radius = np.bincount(layer, weights=h_radius, minlength=SLICES) / np.maximum(count, 1)

    # D2 (Osada i dr., 2002): raspodela rastojanja između slučajnih parova tačaka. Tačke
    # su već u slučajnom redosledu, pa pomeraj niza daje slučajne parove.
    d2 = np.concatenate([np.linalg.norm(p - np.roll(p, s, axis=0), axis=1) for s in D2_SHIFTS])

    return np.concatenate([
        std, shape, h_std, [z.std()],
        [major, minor, height, minor / (major + eps), height / (major + eps)],
        _histogram(radius, HIST_BINS, 1.0),
        _histogram(h_radius, HIST_BINS, 1.0),
        _histogram(relative_z, HIST_BINS, 1.0),
        slice_radius,
        _histogram(d2, D2_BINS, 2.0),
    ])


def extract_features(clouds: np.ndarray) -> np.ndarray:
    """Vraća matricu (N, broj obeležja) za oblake (N, P, 3)."""
    return np.stack([cloud_features(cloud) for cloud in clouds])
