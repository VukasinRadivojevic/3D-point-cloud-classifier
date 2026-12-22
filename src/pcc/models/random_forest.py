"""Random Forest (Breiman, 2001) implementiran od nule u NumPy-ju.

Obeležja se jednom diskretizuju po kvantilima, pa se najbolja podela čvora
traži nad histogramima klasa umesto sortiranjem u svakom čvoru.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

LEAF = -1


@dataclass
class Tree:
    feature: np.ndarray  # (čvorovi,), LEAF za list
    threshold: np.ndarray  # levo ide x <= threshold
    left: np.ndarray
    right: np.ndarray
    probability: np.ndarray  # (čvorovi, klase)
    importance: np.ndarray  # (obeležja,), ukupno smanjenje Gini nečistoće

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        node = np.zeros(len(x), dtype=np.int64)
        active = np.flatnonzero(self.feature[node] != LEAF)
        while active.size:
            current = node[active]
            go_left = x[active, self.feature[current]] <= self.threshold[current]
            node[active] = np.where(go_left, self.left[current], self.right[current])
            active = active[self.feature[node[active]] != LEAF]
        return self.probability[node]


def quantile_edges(x: np.ndarray, max_bins: int) -> list[np.ndarray]:
    """Kandidati za pragove svakog obeležja; najviše max_bins - 1 po obeležju."""
    edges = []
    for column in x.T:
        values = np.unique(column)
        middle = (values[:-1] + values[1:]) / 2
        if middle.size > max_bins - 1:
            middle = np.unique(np.quantile(column, np.linspace(0, 1, max_bins + 1)[1:-1]))
        edges.append(middle)
    return edges


def best_split(
    binned: np.ndarray, y: np.ndarray, n_classes: int, n_bins: int, min_leaf: int
) -> tuple[float, int, int] | None:
    """Traži podelu koja najviše smanjuje Gini nečistoću G = 1 - Σ p_k².

    Vraća (dobitak pomnožen brojem primera, kolona, bin); levo idu primeri
    čiji je bin manji ili jednak vraćenom.
    """
    n, m = binned.shape
    code = (np.arange(m) * n_bins + binned) * n_classes + y[:, None]
    histogram = np.bincount(code.ravel(), minlength=m * n_bins * n_classes)
    left = histogram.reshape(m, n_bins, n_classes).cumsum(axis=1)[:, :-1]
    total = np.bincount(y, minlength=n_classes)
    right = total - left
    n_left = left.sum(axis=2)
    n_right = n - n_left
    valid = (n_left >= min_leaf) & (n_right >= min_leaf)
    if not valid.any():
        return None

    # n·G = n - Σ n_k² / n, pa je dobitak razlika zbirova kvadrata.
    score = (left**2).sum(axis=2) / np.maximum(n_left, 1)
    score = score + (right**2).sum(axis=2) / np.maximum(n_right, 1)
    gain = np.where(valid, score - (total**2).sum() / n, -np.inf)
    column, split_bin = np.unravel_index(np.argmax(gain), gain.shape)
    if gain[column, split_bin] <= 1e-9:
        return None
    return float(gain[column, split_bin]), int(column), int(split_bin)


def grow_tree(
    binned: np.ndarray,
    y: np.ndarray,
    edges: list[np.ndarray],
    n_classes: int,
    max_features: int,
    max_depth: int | None,
    min_leaf: int,
    rng: np.random.Generator,
) -> Tree:
    n_features = binned.shape[1]
    n_bins = max(len(e) for e in edges) + 1
    feature, threshold, left, right, probability = [], [], [], [], []
    importance = np.zeros(n_features)

    def add_node(index: np.ndarray) -> int:
        feature.append(LEAF)
        threshold.append(0.0)
        left.append(LEAF)
        right.append(LEAF)
        probability.append(np.bincount(y[index], minlength=n_classes) / len(index))
        return len(feature) - 1

    root = np.arange(len(y))
    stack = [(add_node(root), root, 0)]
    while stack:
        node, index, depth = stack.pop()
        too_small = len(index) < 2 * min_leaf
        if too_small or probability[node].max() == 1.0 or depth == max_depth:
            continue

        # Ako nijedno od izabranih obeležja ne deli čvor, probaju se preostala.
        order = rng.permutation(n_features)
        for start in range(0, n_features, max_features):
            candidates = order[start : start + max_features]
            split = best_split(binned[np.ix_(index, candidates)], y[index], n_classes, n_bins, min_leaf)
            if split is not None:
                break
        else:
            continue

        gain, column, split_bin = split
        chosen = candidates[column]
        go_left = binned[index, chosen] <= split_bin
        importance[chosen] += gain
        feature[node], threshold[node] = chosen, edges[chosen][split_bin]
        for side, child_index in ((left, index[go_left]), (right, index[~go_left])):
            side[node] = add_node(child_index)
            stack.append((side[node], child_index, depth + 1))

    return Tree(
        np.array(feature), np.array(threshold), np.array(left), np.array(right),
        np.array(probability), importance / len(y),
    )


def _grow_many(args: tuple) -> list[tuple[Tree, np.ndarray]]:
    seeds, binned, y, edges, n_classes, max_features, max_depth, min_leaf = args
    grown = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        sample = rng.integers(len(y), size=len(y))
        tree = grow_tree(binned[sample], y[sample], edges, n_classes, max_features, max_depth, min_leaf, rng)
        out_of_bag = np.ones(len(y), dtype=bool)
        out_of_bag[sample] = False
        grown.append((tree, np.flatnonzero(out_of_bag)))
    return grown


class RandomForest:
    """Ansambl stabala nad bootstrap uzorcima, sa slučajnim podskupom obeležja u čvoru.

    Oznake moraju biti celi brojevi 0..K-1. Predikcija je prosek verovatnoća stabala.
    """

    def __init__(
        self,
        n_trees: int = 200,
        max_features: int | None = None,
        max_depth: int | None = None,
        min_leaf: int = 1,
        max_bins: int = 64,
        seed: int = 0,
        n_jobs: int = 1,
    ) -> None:
        if not 2 <= max_bins <= 256:
            raise ValueError("max_bins mora biti između 2 i 256.")
        self.n_trees = n_trees
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.max_bins = max_bins
        self.seed = seed
        self.n_jobs = n_jobs

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RandomForest":
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int64)
        n_classes = int(y.max()) + 1
        max_features = self.max_features or max(1, int(np.sqrt(x.shape[1])))
        edges = quantile_edges(x, self.max_bins)
        binned = np.column_stack(
            [np.searchsorted(e, column, side="left") for e, column in zip(edges, x.T, strict=True)]
        ).astype(np.uint8)

        # Svako stablo ima svoj seed, pa rezultat ne zavisi od broja procesa.
        seeds = np.random.SeedSequence(self.seed).spawn(self.n_trees)
        shared = (binned, y, edges, n_classes, max_features, self.max_depth, self.min_leaf)
        if self.n_jobs == 1:
            grown = _grow_many((seeds, *shared))
        else:
            size = -(-self.n_trees // self.n_jobs)
            jobs = [(seeds[i : i + size], *shared) for i in range(0, self.n_trees, size)]
            with ProcessPoolExecutor(self.n_jobs, mp_context=get_context("spawn")) as pool:
                grown = [item for part in pool.map(_grow_many, jobs) for item in part]

        self.trees_ = [tree for tree, _ in grown]
        self.oob_accuracy_ = self._out_of_bag_accuracy(x, y, n_classes, grown)
        importance = np.mean([tree.importance for tree in self.trees_], axis=0)
        self.feature_importances_ = importance / max(importance.sum(), 1e-12)
        return self

    @staticmethod
    def _out_of_bag_accuracy(x, y, n_classes, grown) -> float:
        """Svaki primer ocenjuju samo stabla koja ga nisu videla u svom bootstrap uzorku."""
        votes = np.zeros((len(y), n_classes))
        for tree, index in grown:
            votes[index] += tree.predict_proba(x[index])
        seen = votes.sum(axis=1) > 0
        return float((votes[seen].argmax(axis=1) == y[seen]).mean()) if seen.any() else float("nan")

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.mean([tree.predict_proba(x) for tree in self.trees_], axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)
