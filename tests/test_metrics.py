import numpy as np
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from pcc.metrics import classification_metrics, confusion_matrix


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(5, size=400)
    p = np.where(rng.random(400) < 0.6, y, rng.integers(5, size=400))
    result = classification_metrics(y, p, 5)
    assert result["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert result["mean_class_accuracy"] == pytest.approx(balanced_accuracy_score(y, p))
    assert result["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))


def test_confusion_matrix_orientation():
    np.testing.assert_array_equal(confusion_matrix([0, 0, 1], [0, 1, 1], 2), [[1, 1], [0, 1]])
