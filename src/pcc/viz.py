"""Prikaz oblaka tačaka."""

import matplotlib.pyplot as plt
import numpy as np


def plot_clouds(clouds: list[np.ndarray], titles: list[str], columns: int = 5) -> plt.Figure:
    """Crta oblake u mreži; boja prati visinu (z osu)."""
    rows = -(-len(clouds) // columns)
    fig = plt.figure(figsize=(2.6 * columns, 2.8 * rows))
    for i, (cloud, title) in enumerate(zip(clouds, titles, strict=True)):
        ax = fig.add_subplot(rows, columns, i + 1, projection="3d")
        ax.scatter(*cloud.T, c=cloud[:, 2], cmap="viridis", s=2, linewidths=0)
        limit = np.abs(cloud).max()
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit), title=title)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
    fig.tight_layout()
    return fig
