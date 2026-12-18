"""Only LensGuard settings may change the defaults."""

from pathlib import Path

from lensguard.config import Settings


def test_device_requires_the_prefix(monkeypatch):
    monkeypatch.delenv("LENSGUARD_DEVICE", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    assert Settings(_env_file=None).device == "auto"
    monkeypatch.setenv("LENSGUARD_DEVICE", "cpu")
    assert Settings(_env_file=None).device == "cpu"


def test_example_covers_every_setting():
    example = Path(__file__).parents[1] / ".env.example"
    keys = {line.removeprefix("# ").split("=", 1)[0]
            for line in example.read_text(encoding="utf-8").splitlines() if "=" in line}
    assert keys == {f"LENSGUARD_{key.upper()}" for key in Settings.model_fields}
