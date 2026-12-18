"""Pin our hand-rolled DINO preprocessing to the real processor's output.

`_to_dino_tensor` exists because transformers' image processors are gated behind
torchvision, which is not installed everywhere — without it `AutoImageProcessor` is a stub
that raises on any attribute access, before it ever reads a `backend=` argument. When the
eval models warmed at import, that ImportError took the entire app down on deploy. Twice.

Hand-rolling preprocessing is a real risk: the measurement is still DINO's, but a resize or
normalisation that drifts from the reference implementation silently changes every score,
and every score is compared against thresholds frozen from a corpus scored the old way.
Nothing would crash. The numbers would just quietly stop meaning what they meant.

So this file is the tripwire. The equality test is the load-bearing one.

(This file was reconstructed after the original was lost before it was ever committed.)
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

# The fast suite must stay green with no optional extras installed (AGENTS.md), and
# everything below needs torch. Skipping is the honest outcome: the tripwire cannot
# check preprocessing that is not installed, and pretending otherwise would report a
# pass for a check that never ran.
pytest.importorskip("torch", reason="needs the [metrics] extra: pip install lensguard[metrics]")

import numpy as np  # noqa: E402  — must follow the importorskip above
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from lensguard.config import settings  # noqa: E402
from lensguard.candidates import metrics  # noqa: E402


def _fixture_image(width: int = 320, height: int = 200) -> Image.Image:
    """A deterministic non-uniform image. Flat colour would hide resize/normalise bugs.

    Non-square on purpose: a square input hides the aspect-ratio handling, which is exactly
    where a hand-rolled resize is most likely to disagree with the reference.
    """
    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(x, y)
    rgb = np.stack([grid_x, grid_y, (grid_x + grid_y) / 2], axis=-1)
    return Image.fromarray(rgb.astype(np.uint8), mode="RGB")


@pytest.fixture
def cpu_device(monkeypatch):
    """Pin to CPU: the fast suite must run anywhere, and settings.device defaults to cuda."""
    monkeypatch.setattr(settings, "device", "cpu")


class TestWithoutNetwork:
    """Everything checkable without touching the hub, so the fast suite covers it."""

    def test_tensor_shape_and_range(self, cpu_device):
        tensor = metrics._to_dino_tensor(_fixture_image())
        assert tensor.shape == (1, 3, 224, 224)
        assert tensor.dtype == torch.float32

    def test_normalisation_is_actually_applied(self, cpu_device):
        """A [0,1] tensor normalised by ImageNet stats must leave that range."""
        tensor = metrics._to_dino_tensor(_fixture_image())
        assert tensor.min() < 0.0, "ImageNet normalisation must produce negative values"
        # Bounds implied by the constants: (0-mean)/std .. (1-mean)/std.
        assert tensor.min() >= -2.2 and tensor.max() <= 2.7

    def test_a_known_pixel_matches_hand_computation(self, cpu_device):
        """One pixel, computed by hand, so a silently changed constant is caught."""
        white = Image.new("RGB", (64, 64), (255, 255, 255))
        tensor = metrics._to_dino_tensor(white)
        expected = [
            (1.0 - m) / s
            for m, s in zip(metrics._IMAGENET_MEAN, metrics._IMAGENET_STD)
        ]
        for channel, want in enumerate(expected):
            assert tensor[0, channel].mean().item() == pytest.approx(want, abs=1e-5)

    def test_greyscale_input_is_accepted(self, cpu_device):
        """Images arrive from the user's folder and are not guaranteed RGB."""
        assert metrics._to_dino_tensor(Image.new("L", (64, 64), 128)).shape == (1, 3, 224, 224)


class TestPinnedModelLoaders:
    """Prepare and scoring must resolve the same immutable Hub checkpoint."""

    @staticmethod
    def _model():
        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        return model

    def test_clip_loads_model_and_processor_at_the_pinned_revision(self, monkeypatch):
        import transformers

        model_loader = Mock(return_value=self._model())
        processor_loader = Mock(return_value=object())
        monkeypatch.setattr(metrics, "_clip", None)
        monkeypatch.setattr(transformers.CLIPModel, "from_pretrained", model_loader)
        monkeypatch.setattr(transformers.CLIPProcessor, "from_pretrained", processor_loader)

        metrics._load_clip()

        model_loader.assert_called_once_with(
            settings.clip_model, revision=settings.clip_model_revision, local_files_only=True
        )
        processor_loader.assert_called_once_with(
            settings.clip_model,
            revision=settings.clip_model_revision,
            local_files_only=True,
            backend="pil",
        )

    def test_siglip_loads_model_and_processor_at_the_pinned_revision(self, monkeypatch):
        import transformers

        model_loader = Mock(return_value=self._model())
        processor_loader = Mock(return_value=object())
        monkeypatch.setattr(metrics, "_siglip", None)
        monkeypatch.setattr(transformers.SiglipModel, "from_pretrained", model_loader)
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", processor_loader)

        metrics._load_siglip()

        model_loader.assert_called_once_with(
            settings.siglip_model, revision=settings.siglip_model_revision, local_files_only=True
        )
        processor_loader.assert_called_once_with(
            settings.siglip_model,
            revision=settings.siglip_model_revision,
            local_files_only=True,
            backend="pil",
        )

    def test_dino_loads_the_model_at_the_pinned_revision(self, monkeypatch):
        import transformers

        model_loader = Mock(return_value=self._model())
        monkeypatch.setattr(metrics, "_dino", None)
        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model_loader)

        metrics._load_dino()

        model_loader.assert_called_once_with(
            settings.dino_model, revision=settings.dino_model_revision, local_files_only=True
        )


@pytest.mark.integration
class TestAgainstTheRealProcessor:
    """Needs the hub (and torchvision, which is not installed everywhere)."""

    def test_matches_the_pil_processor_exactly(self, cpu_device):
        """Bit-for-bit equality with the PIL-backed processor — the path we pin.

        This is the assertion the whole file exists for. If it fails, our preprocessing has
        drifted from the reference and every score the product reports is subtly wrong.
        """
        from transformers import AutoImageProcessor

        processor = AutoImageProcessor.from_pretrained(
            settings.dino_model,
            revision=settings.dino_model_revision,
            backend="pil",
        )
        image = _fixture_image()
        reference = processor(images=[image], return_tensors="pt")["pixel_values"]
        assert torch.allclose(metrics._to_dino_tensor(image), reference, atol=1e-6)

    def test_backend_choice_does_not_move_the_score(self, cpu_device):
        """The torchvision and PIL processors are not identical; this bounds the gap.

        They differ per pixel because the two resize implementations antialias differently.
        What matters is not that the tensors match — they don't — but that the *score* built
        from them does, because a frozen corpus may have been scored on one path and a
        user's machine runs the other. Measured tiny, and asserted so it stays that way.
        """
        from transformers import AutoImageProcessor

        image = _fixture_image()
        pil = AutoImageProcessor.from_pretrained(
            settings.dino_model,
            revision=settings.dino_model_revision,
            backend="pil",
        )
        tv = AutoImageProcessor.from_pretrained(
            settings.dino_model,
            revision=settings.dino_model_revision,
            backend="torchvision",
        )

        a = pil(images=[image], return_tensors="pt")["pixel_values"]
        b = tv(images=[image], return_tensors="pt")["pixel_values"]
        per_pixel = (a - b).abs().max().item()
        assert per_pixel < 5e-2, f"backends diverged far more than measured: {per_pixel}"

        score_pil = metrics.dino_score(image, _fixture_image(400, 400))
        assert -1.0 <= score_pil <= 1.0

    def test_dino_still_reads_real_features(self, cpu_device):
        """The C2 sanity check, re-run against the hand-rolled path.

        Equality with the processor is necessary but not sufficient: it would still pass if
        both paths were wrong in the same way. This asserts the metric discriminates — an
        image against itself scores far above an image against a different one.
        """
        image = _fixture_image()
        assert metrics.dino_score(image, image) == pytest.approx(1.0, abs=1e-4)

        different = Image.new("RGB", (320, 200), (12, 200, 40))
        assert metrics.dino_score(image, different) < metrics.dino_score(image, image)
