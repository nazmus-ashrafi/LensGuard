"""The LPIPS weights that ship with LensGuard are complete, unchanged and always loaded.

PyTorch 2.16 refuses the weights file inside the `lpips` package, which is in the format used
before PyTorch 1.6. Without these weights LPIPS still returns a number, but a meaningless one.
"""

import pickle
from pathlib import Path

import numpy as np
import pytest

WEIGHTS = Path(__file__).resolve().parent.parent / "lensguard/candidates/lpips_weights"

# Channels of the layers that LPIPS compares, as defined in the `lpips` package.
CHANNELS = {
    "alex": [64, 192, 384, 256, 256],
    "vgg": [64, 128, 256, 512, 512],
    "squeeze": [64, 128, 256, 384, 384, 512, 512],
}


def _shipped(net: str) -> dict[str, np.ndarray]:
    with np.load(WEIGHTS / f"{net}.npz") as layers:
        return {name: layers[name] for name in layers.files}


@pytest.mark.parametrize("net", CHANNELS)
def test_every_layer_ships_in_the_right_size(net):
    assert {name: layer.shape for name, layer in _shipped(net).items()} == {
        f"{i}.model.1.weight": (1, channels, 1, 1) for i, channels in enumerate(CHANNELS[net])
    }


@pytest.mark.parametrize("net", CHANNELS)
def test_the_numbers_are_those_of_the_lpips_package(net):
    torch = pytest.importorskip("torch")
    lpips = pytest.importorskip("lpips")
    original = torch.load(
        Path(lpips.__file__).parent / f"weights/v0.1/{net}.pth",
        map_location="cpu",
        weights_only=False,
    )
    shipped = _shipped(net)
    assert len(shipped) == len(original)
    for name, layer in original.items():
        np.testing.assert_array_equal(shipped[name.removeprefix("lin")], layer.numpy())


@pytest.fixture
def metrics(monkeypatch):
    """The metrics module on a PyTorch that refuses the old file, without any download."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("lpips")
    import torchvision

    from lensguard.candidates import metrics
    from lensguard.config import settings

    def refuse(*args, **kwargs):
        raise pickle.UnpicklingError("a checkpoint that is not in the zipfile format")

    alexnet = torchvision.models.alexnet
    monkeypatch.setattr(torchvision.models, "alexnet", lambda **kwargs: alexnet(weights=None))
    monkeypatch.setattr(torch, "load", refuse)
    monkeypatch.setattr(settings, "lpips_net", "alex")
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(metrics, "_lpips", None)
    return metrics


def test_lpips_loads_without_the_file_of_the_package(metrics):
    net = metrics._load_lpips()
    for i, layer in enumerate(net.lins):
        np.testing.assert_array_equal(
            layer.model[1].weight.detach().numpy(), _shipped("alex")[f"{i}.model.1.weight"]
        )
    assert not net.training


@pytest.mark.parametrize("damage", ["one layer missing", "no file"])
def test_lpips_never_runs_without_its_weights(metrics, monkeypatch, tmp_path, capsys, damage):
    from lensguard.cli import main

    if damage == "one layer missing":
        layers = _shipped("alex")
        layers.popitem()
        np.savez(tmp_path / "alex.npz", **layers)
    monkeypatch.setattr(metrics, "_LPIPS_WEIGHTS", tmp_path, raising=False)

    for _ in range(2):  # a second attempt must not find a network left over from the first
        assert not main._fetch_weights(["lpips"])
        out = capsys.readouterr().out
        assert "The LPIPS weights shipped with LensGuard are missing or incomplete" in out
        assert "Nothing has been frozen" in out
