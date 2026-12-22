"""Bira parametre Random Forest-a na validaciji i ocenjuje izabrani model na testu."""

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np

from pcc.data.dataset import load_processed, stratified_split
from pcc.features.handcrafted import FEATURE_NAMES, extract_features
from pcc.metrics import classification_metrics, confusion_matrix
from pcc.models.random_forest import RandomForest

MAX_FEATURES = (10, 20, 40)
MIN_LEAF = (1, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["modelnet10", "modelnet40"])
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--compare-sklearn", action="store_true", help="referentna provera na validaciji")
    args = parser.parse_args()

    train, test, classes = load_processed(args.data / f"{args.dataset}.npz")
    start = time.perf_counter()
    x_all = extract_features(train.points[:, : args.points])
    x_test = extract_features(test.points[:, : args.points])
    feature_ms = 1000 * (time.perf_counter() - start) / (len(x_all) + len(x_test))
    fit_index, val_index = stratified_split(train.labels, 0.1, seed=0)
    x, y = x_all[fit_index], train.labels[fit_index]
    x_val, y_val = x_all[val_index], train.labels[val_index]
    print(f"Obeležja: {x.shape[1]}, {feature_ms:.2f} ms po objektu; trening {len(y)}, validacija {len(y_val)}")

    def fit(seed: int, max_features: int, min_leaf: int) -> RandomForest:
        forest = RandomForest(args.trees, max_features, min_leaf=min_leaf, seed=seed, n_jobs=args.jobs)
        return forest.fit(x, y)

    best, best_score = None, -1.0
    for max_features, min_leaf in itertools.product(MAX_FEATURES, MIN_LEAF):
        forest = fit(0, max_features, min_leaf)
        score = classification_metrics(y_val, forest.predict(x_val), len(classes))
        print(f"m={max_features:2d} min_leaf={min_leaf}  OOB {forest.oob_accuracy_:.4f}  "
              f"val {score['accuracy']:.4f}  macro-F1 {score['macro_f1']:.4f}")
        if score["accuracy"] > best_score:
            best, best_score = (max_features, min_leaf), score["accuracy"]
    print(f"Izabrano: max_features={best[0]}, min_leaf={best[1]}")

    runs, val_scores, importances = [], [], []
    for seed in range(args.seeds):
        start = time.perf_counter()
        forest = fit(seed, *best)
        fit_s = time.perf_counter() - start
        val_scores.append(float((forest.predict(x_val) == y_val).mean()))
        start = time.perf_counter()
        prediction = forest.predict(x_test)
        predict_ms = 1000 * (time.perf_counter() - start) / len(x_test)
        metrics = classification_metrics(test.labels, prediction, len(classes))
        runs.append(metrics | {"fit_seconds": fit_s, "predict_ms_per_object": predict_ms})
        importances.append(forest.feature_importances_)
        if seed == 0:
            matrix = confusion_matrix(test.labels, prediction, len(classes))

    summary = {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))}
               for k in runs[0]} if args.seeds > 1 else runs[0]
    result = {
        "dataset": args.dataset, "points": args.points, "trees": args.trees, "seeds": args.seeds,
        "max_features": best[0], "min_leaf": best[1], "feature_ms_per_object": feature_ms,
        "validation_accuracy": float(np.mean(val_scores)), "test": summary,
    }
    if args.compare_sklearn:
        from sklearn.ensemble import RandomForestClassifier

        reference = [
            RandomForestClassifier(args.trees, max_features=best[0], min_samples_leaf=best[1],
                                   random_state=s, n_jobs=args.jobs).fit(x, y).score(x_val, y_val)
            for s in range(args.seeds)
        ]
        result["sklearn_validation_accuracy"] = float(np.mean(reference))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"forest_{args.dataset}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with open(f"{stem}_confusion.csv", "w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([["tačna\\predviđena", *classes], *([c, *row] for c, row in zip(classes, matrix.tolist()))])
    mean_importance = np.mean(importances, axis=0)
    with open(f"{stem}_importance.csv", "w", newline="") as file:
        order = np.argsort(-mean_importance)
        csv.writer(file, lineterminator="\n").writerows([["obeležje", "važnost"], *((FEATURE_NAMES[i], f"{mean_importance[i]:.5f}") for i in order)])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
