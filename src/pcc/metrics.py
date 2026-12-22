"""Metrike klasifikacije."""

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Redovi su tačne klase, kolone predviđene."""
    flat = np.bincount(np.asarray(y_true) * n_classes + np.asarray(y_pred), minlength=n_classes**2)
    return flat.reshape(n_classes, n_classes)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, float]:
    """Klase koje se ne javljaju u y_true ne ulaze u proseke po klasi."""
    matrix = confusion_matrix(y_true, y_pred, n_classes)
    correct, actual, predicted = np.diag(matrix), matrix.sum(axis=1), matrix.sum(axis=0)
    present = actual > 0
    recall = correct[present] / actual[present]
    f1 = 2 * correct[present] / (actual + predicted)[present]
    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "mean_class_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }
