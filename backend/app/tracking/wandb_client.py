"""Weights & Biases — the sink, and the one sanctioned place we swallow exceptions.

W&B is the historian and visual debugger (architecture §7): the training shell logs
loss, hyperparameters, and sample images here. It is **never** in the live-chart
path — those numbers reach the browser via the event stream, from memory.

The rule that shapes this whole module: **tracking must never fail a training run.**
Every call is wrapped; a W&B outage logs a warning and returns a no-op. This is the
*only* place in the codebase where catching-and-continuing is correct (AGENTS.md),
precisely because the run's real output (the adapter) does not depend on it.

If `WANDB_API_KEY` is unset, `start_run` returns None and every other call is a
silent no-op — the run proceeds untracked, which is a valid degraded mode.
"""

from __future__ import annotations

import logging

from app.config import settings

log = logging.getLogger(__name__)


class Run:
    """A thin, failure-proof handle over a wandb run. All methods swallow errors."""

    def __init__(self, run) -> None:
        self._run = run

    @property
    def url(self) -> str | None:
        try:
            return self._run.url if self._run else None
        except Exception:  # noqa: BLE001 — tracking must never raise
            return None

    def log(self, data: dict, step: int | None = None) -> None:
        if not self._run:
            return
        try:
            self._run.log(data, step=step)
        except Exception:  # noqa: BLE001
            log.warning("wandb log failed; continuing", exc_info=True)

    def log_image(self, key: str, image, step: int | None = None) -> None:
        if not self._run:
            return
        try:
            import wandb

            self._run.log({key: wandb.Image(image)}, step=step)
        except Exception:  # noqa: BLE001
            log.warning("wandb image log failed; continuing", exc_info=True)

    def finish(self) -> str | None:
        url = self.url
        if self._run:
            try:
                self._run.finish()
            except Exception:  # noqa: BLE001
                log.warning("wandb finish failed; continuing", exc_info=True)
        return url


def start_run(name: str, config: dict) -> Run:
    """Begin a tracked run, or a no-op Run if W&B is unconfigured/unreachable."""
    if not settings.wandb_api_key:
        log.info("WANDB_API_KEY unset — training will run untracked")
        return Run(None)
    try:
        import wandb

        wandb.login(key=settings.wandb_api_key, relogin=True)
        run = wandb.init(project=settings.wandb_project, name=name, config=config)
        return Run(run)
    except Exception:  # noqa: BLE001 — an unreachable tracker must not stop a run
        log.warning("wandb init failed; training will run untracked", exc_info=True)
        return Run(None)
