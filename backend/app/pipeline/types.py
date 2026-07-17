"""The data-flow contract for the training core — plain, frozen value objects.

These are the *only* things that cross the boundary into and out of
`pipeline/train.py`. Keeping them in one dependency-light module (torch + stdlib)
is what lets the pure core stay pure: it receives a `TrainRequest` + `TrainingData`
and returns a `TrainedAdapter`, and never has to reach for a config object, a
manifest, a GCS URI, or a database handle to do its job.

    shell → [TrainRequest, TrainingData, unet, scheduler] → train_core → TrainedAdapter → shell

The shell (train_baseline.py now, gpu/train.py later) builds the inputs from the
outside world and consumes the output back into it. The core does no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class TrainRequest:
    """The knobs the training loop actually reads — all sourced from config.py.

    Deliberately minimal: only what the loop consumes. Rank, resolution, and the
    base-model name shape the *inputs* (the LoRA'd unet and the cached tensors),
    which the shell prepares — so they are not the loop's concern and are absent here.
    """

    steps: int
    learning_rate: float
    seed: int
    device: str
    sample_every: int = 0  # emit a Sample event every N steps; 0 disables sampling


@dataclass
class TrainingData:
    """Precomputed tensors — the two caches. The core trains on these directly and
    never encodes anything itself (that is `cache.py`'s job, run in the shell)."""

    latents: Tensor          # (N, 4, H/8, W/8) — VAE-encoded, scaled
    text_embeddings: Tensor  # (N, 77, dim)     — one row per image (caption repeated)


@dataclass
class TrainedAdapter:
    """The product, in memory. `state_dict` holds only the trainable (LoRA) tensors,
    detached to CPU float32. The shell serialises it (safetensors), uploads it, and
    writes the run row — none of which the core knows about."""

    state_dict: dict[str, Tensor]
    final_loss: float
    steps: int
    seconds: float
