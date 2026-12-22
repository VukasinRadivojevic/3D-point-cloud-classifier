"""Ocenjuje sačuvan model na zvaničnom test skupu i upisuje rezultat u results/."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from pcc.data.dataset import load_processed
from pcc.data.synthetic import make_dataset
from pcc.metrics import classification_metrics, confusion_matrix
from pcc.train import load_model, predict_logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="direktorijum koji sadrži best.pt")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, config, classes = load_model(args.run / "best.pt", args.device)
    if config.dataset == "synthetic":
        points, labels = make_dataset(50, 1024, seed=2)
    else:
        test = load_processed(args.data / f"{config.dataset}.npz")[1]
        points, labels = test.points, test.labels

    predict_logits(model, points[:32], config.n_points)  # zagrevanje pre merenja vremena
    start = time.perf_counter()
    prediction = predict_logits(model, points, config.n_points).argmax(dim=1).numpy()
    elapsed = time.perf_counter() - start
    result = {
        "run": args.run.name, "dataset": config.dataset, "model": config.model, "seed": config.seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        **classification_metrics(labels, prediction, len(classes)),
        "predict_ms_per_object": 1000 * elapsed / len(points), "device": args.device,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / args.run.name
    Path(f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    matrix = confusion_matrix(labels, prediction, len(classes)).tolist()
    with open(f"{stem}_confusion.csv", "w", newline="") as file:
        rows = [["tačna\\predviđena", *classes], *([c, *row] for c, row in zip(classes, matrix, strict=True))]
        csv.writer(file, lineterminator="\n").writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
