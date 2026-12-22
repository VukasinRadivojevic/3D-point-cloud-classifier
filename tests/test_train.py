import pytest
import torch

from pcc.data.synthetic import SHAPES, make_dataset
from pcc.train import TrainConfig, fit, learning_rate, predict_logits

SMALL = {"k": 4, "channels": [16, 16, 32], "embedding": 32}


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)


def test_interrupted_training_gives_identical_model(tmp_path):
    config = TrainConfig(model_args=SMALL, n_points=64, epochs=4, warmup_epochs=1, batch_size=8)
    train, val = make_dataset(6, 128, seed=0), make_dataset(3, 128, seed=1)
    fit(config, train, val, list(SHAPES), tmp_path / "a")
    fit(config, train, val, list(SHAPES), tmp_path / "b", stop_after=2)
    fit(config, train, val, list(SHAPES), tmp_path / "b")
    a, b = (torch.load(tmp_path / run / "last.pt", weights_only=True) for run in "ab")
    assert a["epoch"] == b["epoch"] == 3 and len(b["log"]) == 4
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    with pytest.raises(ValueError):
        fit(TrainConfig(seed=9), train, val, list(SHAPES), tmp_path / "b")


@pytest.mark.parametrize(
    ("model", "model_args"),
    [
        ("local_net", SMALL),
        ("local_net", SMALL | {"use_neighbors": False}),
        ("transformer", {"channels": 32, "n_layers": 2, "centers": [32, 16], "k": 8, "embedding": 32}),
    ],
    ids=["local", "pointwise", "transformer"],
)
def test_network_can_overfit_32_objects(tmp_path, model, model_args):
    data = make_dataset(8, 128, seed=0)
    config = TrainConfig(
        model=model, model_args=model_args | {"dropout": 0.0}, n_points=128, epochs=40, batch_size=16,
        lr=5e-3, label_smoothing=0.0, augment={"scale": 1, "shift": 0, "jitter": 0},
    )
    trained = fit(config, data, data, list(SHAPES), tmp_path)
    accuracy = (predict_logits(trained, data[0], 128).argmax(1).numpy() == data[1]).mean()
    assert accuracy >= 0.97


def test_learning_rate_schedule():
    config = TrainConfig(lr=1.0, epochs=50, warmup_epochs=5)
    rates = [learning_rate(config, e) for e in range(50)]
    assert rates[0] == pytest.approx(0.2) and rates[5] == pytest.approx(1.0)
    assert rates[4:] == sorted(rates[4:], reverse=True) and rates[-1] < 0.02
