"""The training core actually optimizes — real math, no diffusers, no network.

We feed `train_core` lightweight stand-ins for the U-Net and noise scheduler (the
whole point of injecting them) and assert three things that would each catch a real
bug: the loss genuinely falls, the return type is the trained adapter, and the
extracted state_dict contains *only* the trainable params. No metric is mocked — the
loss is a real MSE the real optimizer really reduces.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from app.events import Step
from app.pipeline.train import train_core
from app.pipeline.types import TrainingData, TrainRequest


class AffineUNet(nn.Module):
    """A per-channel affine map with one frozen param and two trainable ones. With
    the scheduler stub below, the target equals the input, so the optimizer must
    drive the (deliberately wrong) initial weights toward identity — loss must fall."""

    def __init__(self, channels: int = 4) -> None:
        super().__init__()
        self.frozen = nn.Parameter(torch.ones(channels))            # must NOT appear in state_dict
        self.scale = nn.Parameter(torch.full((channels,), 0.5))     # trainable
        self.shift = nn.Parameter(torch.full((channels,), 0.5))     # trainable

    def forward(self, sample, timestep, encoder_hidden_states):
        scale = self.scale.view(1, -1, 1, 1)
        shift = self.shift.view(1, -1, 1, 1)
        return SimpleNamespace(sample=sample * (1.0 + scale) + shift)


def _scheduler():
    # add_noise returns pure noise (ignores latents): the core then trains the unet to
    # reproduce its own input, an identity map the AffineUNet can learn.
    return SimpleNamespace(
        config=SimpleNamespace(num_train_timesteps=1000),
        add_noise=lambda latents, noise, timesteps: noise,
    )


def test_loss_decreases_and_adapter_is_returned():
    torch.manual_seed(0)
    n = 3
    data = TrainingData(
        latents=torch.randn(n, 4, 8, 8),
        text_embeddings=torch.zeros(n, 1, 1),  # unused by the stub
    )
    unet = AffineUNet(channels=4)
    unet.frozen.requires_grad = False  # freeze one param, like the non-LoRA weights

    request = TrainRequest(steps=80, learning_rate=0.05, seed=0, device="cpu")

    losses: list[float] = []
    generator = train_core(request, data, unet, _scheduler())
    result = None
    try:
        while True:
            event = next(generator)
            if isinstance(event, Step):
                losses.append(event.loss)
    except StopIteration as stop:
        result = stop.value

    # The loop ran and learned.
    assert len(losses) == 80
    assert losses[-1] < losses[0] * 0.5, f"loss did not fall: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # The product came back, correctly shaped.
    assert result.steps == 80
    assert result.final_loss == losses[-1]
    assert result.seconds > 0

    # Only the trainable params are in the adapter, on CPU.
    assert set(result.state_dict) == {"scale", "shift"}
    assert "frozen" not in result.state_dict
    assert all(t.device.type == "cpu" for t in result.state_dict.values())
