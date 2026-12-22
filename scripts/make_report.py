"""Pravi tabelu i grafike od svih dostupnih rezultata za jedan skup podataka."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from pcc import report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["modelnet10", "modelnet40", "synthetic"])
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    results, dataset = args.results, args.dataset
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    def save(figure, name: str) -> None:
        path = figures / f"{name}_{dataset}.png"
        figure.savefig(path, dpi=180, facecolor="white")
        print(path)

    rows = report.summarize(results, dataset)
    if rows:
        table = report.markdown_table(rows)
        (results / f"summary_{dataset}.md").write_text(table)
        print(table)

    logs = {m: report.read_csv(p) for m in report.MODELS if (p := results / f"{m}_{dataset}_seed0_log.csv").exists()}
    if logs:
        save(report.plot_learning_curves(logs), "learning_curves")

    robustness = results / f"robustness_{dataset}.csv"
    if robustness.exists():
        test_rows = [r for r in report.read_csv(robustness) if r["split"] == "test"]
        if test_rows:
            save(report.plot_robustness(test_rows), "robustness")

    for model in report.MODELS:
        run = f"forest_{dataset}" if model == "forest" else f"{model}_{dataset}_seed0"
        if (path := results / f"{run}_confusion.csv").exists():
            save(report.plot_confusion(*report.read_confusion(path), report.label(model)), f"confusion_{model}")

    if (path := results / f"forest_{dataset}_importance.csv").exists():
        importance = report.read_csv(path)
        save(report.plot_importance([r["obeležje"] for r in importance], [float(r["važnost"]) for r in importance]), "importance")


if __name__ == "__main__":
    main()
