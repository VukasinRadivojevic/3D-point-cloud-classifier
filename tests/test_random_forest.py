import numpy as np
import pytest
from sklearn.datasets import load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier

from pcc.models.random_forest import RandomForest, best_split


def test_best_split_matches_exhaustive_search():
    rng = np.random.default_rng(0)
    gini = lambda y: 1 - ((np.bincount(y, minlength=3) / len(y)) ** 2).sum()
    for _ in range(50):
        binned, y = rng.integers(6, size=(30, 4)), rng.integers(3, size=30)
        gains = []
        for column in range(4):
            for b in range(5):
                mask = binned[:, column] <= b
                if min(mask.sum(), (~mask).sum()) >= 3:
                    children = mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])
                    gains.append(30 * gini(y) - children)
        assert best_split(binned, y, 3, 6, min_leaf=3)[0] == pytest.approx(max(gains))


def test_single_tree_fits_xor():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 10, dtype=float) + np.random.default_rng(0).normal(0, 0.01, (40, 2))
    y = np.array([0, 1, 1, 0] * 10)
    forest = RandomForest(n_trees=20, seed=0).fit(x, y)
    np.testing.assert_array_equal(forest.predict(x), y)


@pytest.mark.parametrize("load", [load_digits, load_wine])
def test_accuracy_is_close_to_sklearn(load):
    x, y = load(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(y))
    train, test = order[: len(y) // 2], order[len(y) // 2 :]
    ours = RandomForest(n_trees=100, seed=0).fit(x[train], y[train])
    reference = RandomForestClassifier(100, random_state=0, oob_score=True).fit(x[train], y[train])
    accuracy = (ours.predict(x[test]) == y[test]).mean()
    assert accuracy == pytest.approx(reference.score(x[test], y[test]), abs=0.025)
    assert ours.oob_accuracy_ == pytest.approx(reference.oob_score_, abs=0.025)
    assert np.corrcoef(ours.feature_importances_, reference.feature_importances_)[0, 1] > 0.9


def test_result_does_not_depend_on_number_of_jobs():
    x, y = load_wine(return_X_y=True)
    a = RandomForest(n_trees=6, seed=5).fit(x, y)
    b = RandomForest(n_trees=6, seed=5, n_jobs=2).fit(x, y)
    np.testing.assert_array_equal(a.predict_proba(x), b.predict_proba(x))


def test_limits_are_respected():
    x, y = load_wine(return_X_y=True)
    forest = RandomForest(n_trees=5, max_depth=1, seed=0).fit(x, y)
    assert max(len(tree.feature) for tree in forest.trees_) <= 3
