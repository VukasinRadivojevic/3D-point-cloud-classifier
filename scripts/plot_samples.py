"""Crta sintetičke oblike i po jedan ModelNet objekat iz svake klase."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from pcc.data.dataset import load_processed
from pcc.data.synthetic import SHAPES, make_shape
from pcc.viz import plot_clouds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/modelnet10.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    shapes = [make_shape(name, 1024, rng) for name in SHAPES]
    plot_clouds(shapes, list(SHAPES), columns=4).savefig(args.out / "synthetic.png", dpi=130)

    train, _, classes = load_processed(args.data)
    first = [train.points[np.flatnonzero(train.labels == y)[0]] for y in range(len(classes))]
    plot_clouds(first, classes).savefig(args.out / f"{args.data.stem}.png", dpi=130)


if __name__ == "__main__":
    main()
