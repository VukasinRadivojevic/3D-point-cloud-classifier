"""Meri tačnost modela na oblacima sa manje tačaka, šumom i rotacijom.

Rezultati se dopisuju u results/robustness_<skup>.csv; ponovno pokretanje istog
modela zamenjuje njegove stare redove.
"""

import argparse
import csv
import json
from pathlib import Path

from pcc.data.corrupt import all_conditions, corrupt
from pcc.data.dataset import load_processed, stratified_split
from pcc.metrics import classification_metrics

FIELDS = ("run", "split", "kind", "level", "accuracy", "mean_class_accuracy", "macro_f1")


def forest_predictor(dataset: str, seed: int, train, fit_index, results: Path, jobs: int):
    """Trenira šumu sa parametrima koje je izabrao run_forest.py."""
    from pcc.features.handcrafted import extract_features
    from pcc.models.random_forest import RandomForest

    chosen = json.loads((results / f"forest_{dataset}.json").read_text())
    x = extract_features(train.points[fit_index, : chosen["points"]])
    forest = RandomForest(chosen["trees"], chosen["max_features"], min_leaf=chosen["min_leaf"], seed=seed, n_jobs=jobs)
    forest.fit(x, train.labels[fit_index])
    return lambda clouds: forest.predict(extract_features(clouds))


def network_predictor(run: Path, dataset: str, device: str):
    from pcc.train import load_model, predict_logits

    model, config, _ = load_model(run / "best.pt", device)
    if config.dataset != dataset:
        raise SystemExit(f"{run} je treniran na skupu {config.dataset}, a ne {dataset}.")
    return lambda clouds: predict_logits(model, clouds, clouds.shape[1]).argmax(dim=1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["modelnet10", "modelnet40"])
    parser.add_argument("runs", nargs="*", type=Path, help="direktorijumi sa best.pt")
    parser.add_argument("--forest-seeds", type=int, default=0, help="broj šuma koje se ocenjuju")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--device", help="podrazumevano cuda ako je dostupna")
    args = parser.parse_args()

    train, test, classes = load_processed(args.data / f"{args.dataset}.npz")
    fit_index, val_index = stratified_split(train.labels, 0.1, seed=0)
    target = test if args.split == "test" else train.subset(val_index)

    predictors = {}
    for seed in range(args.forest_seeds):
        name = f"forest_{args.dataset}_seed{seed}"
        predictors[name] = forest_predictor(args.dataset, seed, train, fit_index, args.results, args.jobs)
    if args.runs:
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        for run in args.runs:
            predictors[run.name] = network_predictor(run, args.dataset, device)
    if not predictors:
        parser.error("Zadati bar jedan model ili --forest-seeds.")

    rows = []
    for condition in all_conditions():
        clouds = corrupt(target.points, condition)
        for name, predict in predictors.items():
            metrics = classification_metrics(target.labels, predict(clouds), len(classes))
            rows.append({"run": name, "split": args.split, "kind": condition.kind, "level": condition.level}
                        | {k: f"{v:.6f}" for k, v in metrics.items()})
            print(f"{name:36s} {condition.kind:9s} {condition.level:<7} {metrics['accuracy']:.4f}", flush=True)

    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / f"robustness_{args.dataset}.csv"
    if path.exists():
        with open(path, newline="") as file:
            old = [r for r in csv.DictReader(file) if not (r["run"] in predictors and r["split"] == args.split)]
        rows = old + rows
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Upisano: {path}")


if __name__ == "__main__":
    main()
