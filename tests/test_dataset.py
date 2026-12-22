import zipfile

import numpy as np
import pytest

from pcc.data.dataset import load_processed, preprocess_archive, stratified_split

TETRAHEDRON = "OFF4 4 0\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n"


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "mini.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for class_name in ("table", "chair"):
            for split, count in (("train", 20), ("test", 3)):
                for i in range(count):
                    zf.writestr(f"Mini/{class_name}/{split}/{class_name}_{i}.off", TETRAHEDRON)
        zf.writestr("Mini/README.txt", "nije model")
        zf.writestr("__MACOSX/chair/train/._chair_0.off", "nije model")
    return path


def test_preprocess_roundtrip_does_not_depend_on_workers(archive, tmp_path):
    preprocess_archive(archive, tmp_path / "a.npz", n_points=64, workers=1)
    preprocess_archive(archive, tmp_path / "b.npz", n_points=64, workers=2)
    train, test, classes = load_processed(tmp_path / "a.npz")
    assert classes == ["chair", "table"]
    assert train.points.shape == (40, 64, 3) and test.points.shape == (6, 64, 3)
    for name, label in zip(train.names, train.labels, strict=True):
        assert classes[label] in name and "/train/" in name
    assert not np.array_equal(train.points[0], train.points[1])
    np.testing.assert_array_equal(train.points, load_processed(tmp_path / "b.npz")[0].points)


def test_stratified_split():
    labels = np.repeat([0, 1, 2], [100, 50, 10])
    train, validation = stratified_split(labels, 0.1, seed=0)
    np.testing.assert_array_equal(np.sort(np.r_[train, validation]), np.arange(160))
    np.testing.assert_array_equal(np.bincount(labels[validation]), [10, 5, 1])
