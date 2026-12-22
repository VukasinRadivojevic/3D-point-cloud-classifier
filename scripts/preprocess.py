"""Pretvara ModelNet arhivu u .npz sa normalizovanim oblacima tačaka."""

import argparse
from pathlib import Path

from pcc.data.dataset import load_processed, preprocess_archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["modelnet10", "modelnet40"])
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    output = args.data / "processed" / f"{args.dataset}.npz"
    archive = args.data / "raw" / f"{args.dataset}.zip"
    preprocess_archive(archive, output, args.points, args.seed, args.workers)
    train, test, classes = load_processed(output)
    print(f"{output}: {len(classes)} klasa, train {train.points.shape}, test {test.points.shape}")


if __name__ == "__main__":
    main()
