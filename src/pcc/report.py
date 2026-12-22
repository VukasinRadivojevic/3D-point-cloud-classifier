"""Učitavanje sačuvanih rezultata i grafici za dokumentaciju."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
METRICS = ("accuracy", "mean_class_accuracy", "macro_f1")

# Boja i oznaka pripadaju modelu, pa su iste na svim graficima.
MODELS = {
    "forest": ("Random Forest", "#257de0", "o"),
    "local_net": ("Sopstvena mreža", "#f47230", "s"),
    "pointwise": ("Bez susedstva", "#00b894", "^"),
    "transformer": ("Transformer", "#f2a600", "D"),
}
ABLATIONS = {
    "local_net_k8": "Sopstvena mreža, k = 8",
    "local_net_k32": "Sopstvena mreža, k = 32",
    "local_net_nodilation": "Sopstvena mreža, bez dilatacije",
    "local_net_rotate": "Sopstvena mreža, trening sa rotacijom",
    "transformer_plain": "Transformer, obična pažnja",
}


def split_run_name(run: str) -> tuple[str, str]:
    """"local_net_modelnet10_seed0" -> ("local_net", "modelnet10")."""
    match = re.fullmatch(r"(.+)_(modelnet10|modelnet40|synthetic)(?:_seed\d+)?", run)
    if match is None:
        raise ValueError(f"Neočekivano ime rezultata: {run}")
    return match[1], match[2]


def label(model: str) -> str:
    return MODELS[model][0] if model in MODELS else ABLATIONS.get(model, model)


def summarize(results: Path, dataset: str) -> list[dict]:
    """Po jedan red za svaki model: srednja vrednost i std po seed-ovima na test skupu."""
    rows, networks = [], defaultdict(list)
    forest = results / f"forest_{dataset}.json"
    if forest.exists():
        data = json.loads(forest.read_text())
        values = {m: data["test"][m] if isinstance(data["test"][m], dict)
                  else {"mean": data["test"][m], "std": float("nan")} for m in METRICS}
        rows.append({"model": "forest", "seeds": data["seeds"], "parameters": None}
                    | {f"{m}_{s}": values[m][s] for m in METRICS for s in ("mean", "std")})
    for path in sorted(results.glob(f"*_{dataset}_seed*.json")):
        networks[split_run_name(path.stem)[0]].append(json.loads(path.read_text()))
    order = [*MODELS, *ABLATIONS]
    for model in sorted(networks, key=lambda m: (order.index(m) if m in order else len(order), m)):
        runs = networks[model]
        row = {"model": model, "seeds": len(runs), "parameters": runs[0]["parameters"]}
        for m in METRICS:
            values = [r[m] for r in runs]
            row |= {f"{m}_mean": float(np.mean(values)),
                    f"{m}_std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")}
        rows.append(row)
    return rows


def markdown_table(rows: list[dict]) -> str:
    def cell(row: dict, metric: str) -> str:
        mean, std = 100 * row[f"{metric}_mean"], 100 * row[f"{metric}_std"]
        return (f"{mean:.1f}" if np.isnan(std) else f"{mean:.1f} ± {std:.1f}").replace(".", ",")

    lines = ["| Model | Pokretanja | Parametri | Tačnost (%) | Prosek po klasi (%) | Macro-F1 (%) |", "|---|---|---|---|---|---|"]
    for row in rows:
        parameters = "–" if row["parameters"] is None else f"{row['parameters']:,}".replace(",", ".")
        cells = [label(row["model"]), str(row["seeds"]), parameters, *(cell(row, m) for m in METRICS)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _style(ax: plt.Axes, grid: str = "y") -> None:
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def plot_learning_curves(logs: dict[str, list[dict]]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, column, title in zip(axes, ("train_accuracy", "val_accuracy"), ("Trening (sa augmentacijom)", "Validacija"), strict=True):
        for model, log in logs.items():
            name, color, _ = MODELS[model]
            ax.plot([int(r["epoch"]) for r in log], [100 * float(r[column]) for r in log], color=color, linewidth=1.8, label=name)
        ax.set(title=title, xlabel="Epoha")
        _style(ax)
    axes[0].set_ylabel("Tačnost (%)")
    if len(logs) > 1:
        axes[1].legend(frameon=False, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    return fig


def plot_robustness(rows: list[dict]) -> plt.Figure:
    """Srednja tačnost po seed-ovima za svaki uslov; koriste se samo glavni modeli."""
    values = defaultdict(list)
    for row in rows:
        values[split_run_name(row["run"])[0], row["kind"], float(row["level"])].append(100 * float(row["accuracy"]))
    models = [m for m in MODELS if any(key[0] == m for key in values)]
    panels = (("points", "Broj tačaka"), ("noise", "Šum (standardna devijacija)"), ("rotation", "Najveća rotacija oko z ose (°)"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (kind, title) in zip(axes, panels, strict=True):
        levels = sorted({key[2] for key in values if key[1] == kind}, reverse=kind == "points")
        for model in models:
            name, color, marker = MODELS[model]
            means = [np.mean(values[model, kind, level]) for level in levels]
            # Nivoi nisu ravnomerni, pa su prikazani kao kategorije, od najlakšeg ka najtežem.
            ax.plot(range(len(levels)), means, color=color, marker=marker, markersize=7, linewidth=2,
                    markeredgecolor="white", label=name)
        ax.set_xticks(range(len(levels)), [f"{level:g}".replace(".", ",") for level in levels])
        ax.set(title=title, ylim=(0, 102))
        _style(ax)
    axes[0].set_ylabel("Tačnost (%)")
    if len(models) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=len(models), frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08 if len(models) > 1 else 0, 1, 1))
    return fig


def plot_confusion(matrix: np.ndarray, classes: list[str], title: str) -> plt.Figure:
    """Boja je udeo u tačnoj klasi (red), a broj u polju je broj objekata."""
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    n = len(classes)
    size = max(5.0, 0.52 * n) if n <= 15 else 0.27 * n
    fig, ax = plt.subplots(figsize=(size + 1.2, size))
    image = ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    font = 8 if n <= 15 else 5
    for i, j in zip(*np.nonzero(matrix), strict=True):
        ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=font, color="white" if share[i, j] > 0.5 else INK)
    ax.set_xticks(range(n), classes, rotation=45 if n <= 15 else 90, ha="right" if n <= 15 else "center", fontsize=font + 1)
    ax.set_yticks(range(n), classes, fontsize=font + 1)
    ax.set(xlabel="Predviđena klasa", ylabel="Tačna klasa", title=title)
    _style(ax)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    bar.set_label("Udeo tačne klase", color=MUTED)
    fig.tight_layout()
    return fig


def plot_importance(names: list[str], values: list[float], top: int = 15) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 0.3 * top + 1))
    ax.barh(names[:top][::-1], [100 * v for v in values[:top]][::-1], color=MODELS["forest"][1], height=0.65)
    ax.set(xlabel="Udeo u ukupnom smanjenju Gini nečistoće (%)", title="Najvažnija obeležja šume")
    _style(ax, grid="x")
    fig.tight_layout()
    return fig


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def read_confusion(path: Path) -> tuple[np.ndarray, list[str]]:
    with open(path, newline="") as file:
        header, *rows = csv.reader(file)
    return np.array([[int(v) for v in row[1:]] for row in rows]), header[1:]
