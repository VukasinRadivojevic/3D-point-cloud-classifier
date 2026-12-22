"""Uzorkovanje tačaka sa površine mreže i normalizacija oblaka."""

import numpy as np


def triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def sample_surface(
    vertices: np.ndarray, faces: np.ndarray, n_points: int, rng: np.random.Generator
) -> np.ndarray:
    """Bira tačke ravnomerno po površini mreže.

    Trougao se bira sa verovatnoćom srazmernom površini. Unutar trougla
    ABC tačka je (1 - √u)A + √u(1 - v)B + √u·v·C, za u, v ~ U(0, 1);
    koren obezbeđuje da se tačke ne gomilaju oko temena A.
    """
    areas = triangle_areas(vertices, faces)
    total = areas.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Mreža nema površinu pozitivne veličine.")
    chosen = faces[rng.choice(len(faces), size=n_points, p=areas / total)]
    root_u = np.sqrt(rng.random((n_points, 1)))
    v = rng.random((n_points, 1))
    a, b, c = (vertices[chosen[:, i]] for i in range(3))
    return (1 - root_u) * a + root_u * (1 - v) * b + root_u * v * c


def normalize_unit_sphere(points: np.ndarray) -> np.ndarray:
    """Pomera težište u koordinatni početak i skalira najdalju tačku na normu 1."""
    centered = points - points.mean(axis=0)
    radius = np.linalg.norm(centered, axis=1).max()
    return centered / radius if radius > 0 else centered
