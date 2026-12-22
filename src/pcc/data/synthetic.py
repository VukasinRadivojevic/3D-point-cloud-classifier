"""Sintetički oblici za proveru modela na primerima koji se lako vizualizuju."""

import numpy as np

from pcc.data.sampling import normalize_unit_sphere

SHAPES = ("sphere", "cube", "cylinder", "torus")


def _sphere(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _cube(n: int, rng: np.random.Generator) -> np.ndarray:
    points = rng.uniform(-1, 1, size=(n, 3))
    points[np.arange(n), rng.integers(3, size=n)] = rng.choice([-1.0, 1.0], size=n)
    return points


def _cylinder(n: int, rng: np.random.Generator) -> np.ndarray:
    # Poluprečnik 1 i visina 2: omotač ima površinu 4π, a obe osnove zajedno 2π.
    angle = rng.uniform(0, 2 * np.pi, n)
    on_side = rng.random(n) < 2 / 3
    radius = np.where(on_side, 1.0, np.sqrt(rng.random(n)))
    z = np.where(on_side, rng.uniform(-1, 1, n), rng.choice([-1.0, 1.0], n))
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle), z])


def _torus(n: int, rng: np.random.Generator, major: float = 1.0, minor: float = 0.4) -> np.ndarray:
    # Element površine je srazmeran sa major + minor·cos(φ), pa se φ bira odbacivanjem.
    phi = np.empty(0)
    while phi.size < n:
        candidate = rng.uniform(0, 2 * np.pi, 2 * n)
        accept = rng.random(2 * n) < (major + minor * np.cos(candidate)) / (major + minor)
        phi = np.concatenate([phi, candidate[accept]])
    phi = phi[:n]
    theta = rng.uniform(0, 2 * np.pi, n)
    ring = major + minor * np.cos(phi)
    return np.column_stack([ring * np.cos(theta), ring * np.sin(theta), minor * np.sin(phi)])


_GENERATORS = {"sphere": _sphere, "cube": _cube, "cylinder": _cylinder, "torus": _torus}


def make_shape(name: str, n_points: int, rng: np.random.Generator, noise: float = 0.0) -> np.ndarray:
    points = _GENERATORS[name](n_points, rng)
    if noise > 0:
        points = points + rng.normal(scale=noise, size=points.shape)
    return normalize_unit_sphere(points)


def make_dataset(
    n_per_class: int, n_points: int, seed: int = 0, noise: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Vraća oblake (N, n_points, 3) i oznake; indeks oznake prati SHAPES."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(SHAPES)), n_per_class)
    clouds = np.stack([make_shape(SHAPES[y], n_points, rng, noise) for y in labels])
    return clouds.astype(np.float32), labels
