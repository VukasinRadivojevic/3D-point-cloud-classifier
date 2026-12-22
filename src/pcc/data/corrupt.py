"""Kontrolisano kvarenje oblaka za ispitivanje otpornosti modela."""

from dataclasses import dataclass

import numpy as np

LEVELS = {
    "points": (1024, 512, 256, 128, 64),  # broj tačaka po objektu
    "noise": (0.0, 0.01, 0.02, 0.05, 0.1),  # standardna devijacija; poluprečnik objekta je 1
    "rotation": (0, 15, 30, 60, 90, 180),  # najveći ugao oko z ose, u stepenima
}


@dataclass(frozen=True)
class Condition:
    kind: str
    level: float


def all_conditions() -> list[Condition]:
    return [Condition(kind, level) for kind, levels in LEVELS.items() for level in levels]


def corrupt(clouds: np.ndarray, condition: Condition, n_points: int = 1024, seed: int = 0) -> np.ndarray:
    """Menja samo jedno svojstvo; isti seed daje iste oblake svim modelima.

    Isti slučajni smer koristi se za sve nivoe, pa se nivoi razlikuju samo jačinom.
    """
    rng = np.random.default_rng(seed)
    if condition.kind == "points":
        return clouds[:, : int(condition.level)].copy()
    points = clouds[:, :n_points]
    if condition.kind == "noise":
        noise = rng.standard_normal(points.shape, dtype=np.float32)
        return points + np.float32(condition.level) * noise
    if condition.kind == "rotation":
        angle = np.deg2rad(condition.level) * rng.uniform(-1, 1, len(points))
        c, s, zero, one = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
        matrix = np.stack([c, s, zero, -s, c, zero, zero, zero, one], axis=1).reshape(-1, 3, 3)
        return (points @ matrix).astype(np.float32)
    raise ValueError(f"Nepoznat uslov: {condition.kind}")
