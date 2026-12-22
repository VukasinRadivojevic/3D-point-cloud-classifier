"""Prikazuje tačke koje mreža bira u globalnom maksimumu i primere pogrešnih predikcija."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pcc.data.dataset import load_processed
from pcc.data.synthetic import make_dataset
from pcc.models.local_net import LocalNet
from pcc.train import load_model, predict_logits
from pcc.viz import plot_clouds


@torch.no_grad()
def critical_points(model: LocalNet, cloud: np.ndarray) -> np.ndarray:
    """Indeksi tačaka koje daju maksimum bar jednog kanala (kritične tačke iz PointNet rada)."""
    device = next(model.parameters()).device
    features = model.point_features(torch.from_numpy(cloud[None]).to(device))
    return features[0].argmax(dim=1).unique().cpu().numpy()


def plot_critical(model: LocalNet, clouds: np.ndarray, titles: list[str]) -> plt.Figure:
    columns = min(5, len(clouds))
    rows = -(-len(clouds) // columns)
    fig = plt.figure(figsize=(2.6 * columns, 2.8 * rows))
    for i, (cloud, title) in enumerate(zip(clouds, titles, strict=True)):
        chosen = critical_points(model, cloud)
        ax = fig.add_subplot(rows, columns, i + 1, projection="3d")
        ax.scatter(*np.delete(cloud, chosen, axis=0).T, c="#c2c2c2", s=2, linewidths=0)
        ax.scatter(*cloud[chosen].T, c="#f47230", s=7, linewidths=0, depthshade=False)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        ax.set_title(f"{title}\n{len(chosen)} od {len(cloud)} tačaka", fontsize=9)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="direktorijum koji sadrži best.pt")
    parser.add_argument("--errors", type=int, default=10)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config, classes = load_model(args.run / "best.pt", device)
    if config.dataset == "synthetic":
        points, labels = make_dataset(50, 1024, seed=2)
    else:
        test = load_processed(args.data / f"{config.dataset}.npz")[1]
        points, labels = test.points, test.labels
    points = points[:, : config.n_points]
    probability = predict_logits(model, points, config.n_points).softmax(dim=1).numpy()
    prediction = probability.argmax(axis=1)
    args.out.mkdir(parents=True, exist_ok=True)

    if isinstance(model, LocalNet):
        # Prvi tačno prepoznat objekat svake klase, najviše deset klasa.
        correct = [np.flatnonzero((labels == y) & (prediction == y)) for y in range(len(classes))]
        index = [group[0] for group in correct if len(group)][:10]
        figure = plot_critical(model, points[index], [classes[labels[i]] for i in index])
        figure.savefig(args.out / f"critical_{args.run.name}.png", dpi=180, facecolor="white", bbox_inches="tight")

    wrong = np.flatnonzero(prediction != labels)
    # Najpre greške u koje je model najsigurniji.
    wrong = wrong[np.argsort(-probability[wrong, prediction[wrong]])][: args.errors]
    if len(wrong):
        titles = [f"{classes[labels[i]]} → {classes[prediction[i]]}\n({100 * probability[i, prediction[i]]:.0f}%)" for i in wrong]
        figure = plot_clouds(list(points[wrong]), titles)
        figure.savefig(args.out / f"errors_{args.run.name}.png", dpi=180, facecolor="white", bbox_inches="tight")
    print(f"Grešaka: {(prediction != labels).sum()} od {len(labels)}; slike su u {args.out}")


if __name__ == "__main__":
    main()
