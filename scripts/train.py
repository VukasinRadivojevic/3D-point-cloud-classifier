"""Trenira mrežu po YAML konfiguraciji. Ponovno pokretanje nastavlja prekinut trening."""

import argparse
from pathlib import Path

import torch
import yaml

from pcc.data.dataset import load_processed, stratified_split
from pcc.data.synthetic import SHAPES, make_dataset
from pcc.train import TrainConfig, fit


def load_training_data(config: TrainConfig, data: Path):
    if config.dataset == "synthetic":
        return make_dataset(100, 1024, seed=0), make_dataset(25, 1024, seed=1), list(SHAPES)
    train, _, classes = load_processed(data / f"{config.dataset}.npz")
    # Ista podela kao za Random Forest; ne zavisi od seed-a treninga.
    fit_index, val_index = stratified_split(train.labels, 0.1, seed=0)
    return ((train.points[fit_index], train.labels[fit_index]),
            (train.points[val_index], train.labels[val_index]), classes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    options = yaml.safe_load(args.config.read_text())
    options |= {k: v for k in ("seed", "epochs") if (v := getattr(args, k)) is not None}
    config = TrainConfig(**options)
    train, validation, classes = load_training_data(config, args.data)
    out = args.out / f"{args.config.stem}_seed{config.seed}"
    model = fit(config, train, validation, classes, out, args.device)
    print(f"Parametara: {sum(p.numel() for p in model.parameters()):,}; sačuvano u {out}")


if __name__ == "__main__":
    main()
