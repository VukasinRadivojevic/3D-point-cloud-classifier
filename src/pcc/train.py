"""Zajednički postupak treniranja za sve neuronske mreže."""

import csv
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from pcc.data.augment import AugmentConfig, augment, subsample
from pcc.metrics import classification_metrics
from pcc.models.local_net import LocalNet
from pcc.models.transformer import PointTransformer

MODELS = {"local_net": LocalNet, "transformer": PointTransformer}
LOG_FIELDS = ("epoch", "lr", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
              "val_mean_class_accuracy", "val_macro_f1", "seconds")


@dataclass
class TrainConfig:
    dataset: str = "modelnet10"  # modelnet10, modelnet40 ili synthetic
    model: str = "local_net"
    model_args: dict = field(default_factory=dict)
    augment: dict = field(default_factory=dict)
    n_points: int = 1024
    epochs: int = 100
    warmup_epochs: int = 5
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.1
    seed: int = 0


def build_model(config: TrainConfig, n_classes: int) -> nn.Module:
    return MODELS[config.model](n_classes, **config.model_args)


def learning_rate(config: TrainConfig, epoch: int) -> float:
    """Linearno zagrevanje, zatim kosinusno opadanje do 1% početne vrednosti."""
    if epoch < config.warmup_epochs:
        return config.lr * (epoch + 1) / config.warmup_epochs
    progress = (epoch - config.warmup_epochs) / max(1, config.epochs - config.warmup_epochs)
    return config.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def predict_logits(model: nn.Module, points: np.ndarray, n_points: int, batch_size: int = 32) -> Tensor:
    """Koristi prvih n_points tačaka; one su već slučajan uzorak, pa je ocena ponovljiva."""
    model.eval()
    device = next(model.parameters()).device
    parts = []
    for start in range(0, len(points), batch_size):
        batch = torch.from_numpy(points[start : start + batch_size, :n_points]).to(device)
        parts.append(model(batch).float().cpu())
    return torch.cat(parts)


def train_epoch(
    model: nn.Module, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
    points: Tensor, labels: Tensor, config: TrainConfig,
) -> tuple[float, float]:
    model.train()
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    augment_config = AugmentConfig(**config.augment)
    use_amp = points.device.type == "cuda"
    order = torch.randperm(len(points), device=points.device)
    total_loss, correct, seen = 0.0, 0, 0
    for index in order.split(config.batch_size):
        if len(index) < 2:  # BatchNorm zahteva bar dva primera
            continue
        x, y = augment(subsample(points[index], config.n_points), augment_config), labels[index]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(points.device.type, enabled=use_amp):
            logits = model(x)
        loss = criterion(logits.float(), y)
        if not torch.isfinite(loss):
            raise RuntimeError("Funkcija gubitka više nije konačna; smanjiti lr.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(index)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += len(index)
    return total_loss / seen, correct / seen


def _save(path: Path, state: dict) -> None:
    # Preimenovanje je atomično, pa prekid sesije ne može da ošteti stari checkpoint.
    partial = path.with_suffix(".tmp")
    torch.save(state, partial)
    partial.replace(path)


def fit(
    config: TrainConfig,
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    classes: list[str],
    out: Path,
    device: str = "cpu",
    stop_after: int | None = None,
) -> nn.Module:
    """Trenira model i čuva last.pt, best.pt i log.csv; nastavlja ako last.pt postoji.

    Najbolja epoha se bira po tačnosti na validaciji. stop_after prekida
    trening posle zadate epohe, bez promene rasporeda učenja.
    """
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    model = build_model(config, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    log, best, start_epoch = [], -1.0, 0

    last_path = out / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["config"] != asdict(config):
            raise ValueError(f"{last_path} pripada drugoj konfiguraciji; izabrati drugi izlazni direktorijum.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        log, best, start_epoch = state["log"], state["best"], state["epoch"] + 1
        print(f"Nastavak od epohe {start_epoch + 1}")

    points = torch.from_numpy(train[0]).to(device)
    labels = torch.from_numpy(train[1]).to(device)
    val_labels = torch.from_numpy(validation[1])
    for epoch in range(start_epoch, min(config.epochs, stop_after or config.epochs)):
        started = time.perf_counter()
        # Seed zavisi od epohe, pa prekinut i neprekinut trening koriste iste slučajne brojeve.
        torch.manual_seed(config.seed * 100_003 + epoch + 1)
        lr = learning_rate(config, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_loss, train_accuracy = train_epoch(model, optimizer, scaler, points, labels, config)

        logits = predict_logits(model, validation[0], config.n_points, config.batch_size)
        val_loss = nn.functional.cross_entropy(logits, val_labels).item()
        metrics = classification_metrics(validation[1], logits.argmax(dim=1).numpy(), len(classes))
        row = (epoch + 1, lr, train_loss, train_accuracy, val_loss, *metrics.values(), time.perf_counter() - started)
        log.append(dict(zip(LOG_FIELDS, row, strict=True)))
        print(f"{epoch + 1:3d}/{config.epochs}  loss {train_loss:.3f}  train {train_accuracy:.3f}  "
              f"val {metrics['accuracy']:.4f}  {log[-1]['seconds']:.1f}s", flush=True)

        improved = metrics["accuracy"] > best
        best = max(best, metrics["accuracy"])
        state = {"config": asdict(config), "classes": classes, "epoch": epoch, "best": best, "log": log,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}
        if improved:
            _save(out / "best.pt", {k: state[k] for k in ("config", "classes", "epoch", "best", "model")})
        _save(last_path, state)
        with open(out / "log.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, LOG_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(log)

    return load_model(out / "best.pt", device)[0]


def load_model(path: Path, device: str = "cpu") -> tuple[nn.Module, TrainConfig, list[str]]:
    state = torch.load(path, map_location=device, weights_only=True)
    config = TrainConfig(**state["config"])
    model = build_model(config, len(state["classes"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), config, state["classes"]
