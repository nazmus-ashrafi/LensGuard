<div align="center">

# LensGuard

**Your image-quality metric is probably lying to you. This finds out.**

LensGuard tells you which image-quality metric — or LLM judge — can actually stand in
for human judgement **on your own data**. And it tells you when none of them can.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Why you can trust it](#why-you-can-trust-the-numbers) · [The manual](#the-manual)

</div>

> **Pre-release.** Everything below runs end to end today, from source. Coming to PyPI, where
> `pip install lensguard && lensguard demo` is the ten-second onboarding.

---

## Quick start

The fastest look — a real report on a pre-scored demo corpus, derived live with no models, no
account, no config:

```sh
git clone https://github.com/nazmus-ashrafi/LensGuard && cd LensGuard
uv sync --all-extras && (cd web && pnpm install && pnpm build)
uv run lensguard demo                        # derives live from shipped scores, opens the Studio
```

On **your own** images, the full workflow:

```sh
uv run lensguard init --example my-project   # writes a working lensguard.yaml
cd my-project                                # edit the two paths at the top, then:
uv run lensguard prepare                     # link the corpus, fetch weights, freeze the split
uv run lensguard label                       # blind human verdicts, in your browser
uv run lensguard bake-off                    # fit thresholds, validate once, freeze lensguard.json
uv run lensguard studio                      # read the leaderboard
```

<p align="center">
  <!-- <img src="assets/studio-report.png" alt="The LensGuard Studio — the report" width="760"> -->
  <em>📸 <strong>Screenshot placeholder</strong> — the Studio report: the leaderboard, each
  candidate's held-out J and 95% interval, the ROC curve, and a clickable confusion matrix.</em>
</p>

## The problem

Somewhere in your pipeline is a line like `if clip_score > 0.25`. Nobody has checked whether
it separates good images from bad ones, because there was no easy way to check. **A metric
that correlates with nothing still produces confident numbers** — it never errors, it quietly
passes the wrong images, and the dashboard stays green.

## What LensGuard found on its own data

It grew out of a hosted app that gated image generation on CLIP and DINO. Those thresholds
were fitted to 97 blind human labels, then validated **once** on held-out data:

| Held-out Youden's J | Calibration J — the same rule, on the data it was fitted to |
| --- | --- |
| **−0.052** — no better than chance | +0.582 |

The rule fit its calibration split beautifully and generalised to nothing. We shipped that
finding rather than re-tune it. The second finding stings more: **CLIP, the image↔text metric,
was nearly blind to prompt drift** (J = 0.121) — the exact failure everyone assumes it catches.
*(These two are the only measured numbers on this page; both are from LensGuard's own corpus.)*

## How it works

```
init ──► prepare ──► label ──► bake-off ──► studio
  │        │          │           │            │
  └ YAML   └ freeze   └ BLIND     └ derive +    └ read the
    config   the        human       validate      leaderboard
             split      verdicts    ONCE
```

Point it at a folder of image-to-image generations plus a CSV of prompts. Label ~150 blind —
about twenty-five minutes; you don't need 4,000. Each candidate gets a threshold fitted on the
calibration split and validated once on held-out. Then load the result into your pipeline:

```python
from lensguard import Gate

gate = Gate.load("lensguard.json")   # candidate, threshold and direction — frozen
for image, scores in new_batch:      # scores from your own scoring pass
    if gate.check(scores) == "failed":
        route_to_human_review(image)
```

`check()` takes the scores you already compute, and returns `"not_scored"` rather than
`"failed"` when the winner has no score for an image — a verdict nobody computed is the one
thing it must never produce.

<p align="center">
  <!-- <img src="assets/label-screen.png" alt="The Label screen — blind verdicts" width="760"> -->
  <em>📸 <strong>Screenshot placeholder</strong> — the Label screen: accept/reject with no
  score visible, keyboard-driven and resumable.</em>
</p>

## Why you can trust the numbers

These are the product, not features:

- **Blind labelling** — no score is visible before a human verdict, and the ledger records
  that it was blind, so the claim is auditable rather than merely asserted.
- **The split is frozen before labelling**, and **held-out is used once** — no re-fitting to
  rescue a disappointing number.
- **It refuses to rank inside the noise band** — overlapping confidence intervals are reported
  as indistinguishable, with how many more labels would separate them.
- **It reports J, not accuracy** — real corpora are lopsided (ours ran 84% rejects) and
  accuracy flatters any gate on an imbalanced set.
- **It refuses to report a finding it did not measure** — a run with no scores freezes nothing.

**LensGuard is designed to be able to tell you that every candidate failed.** That outcome is
a successful run.

## Local by default

Everything runs on your machine — a SQLite file, a server bound to `127.0.0.1`, images that
never leave the box. No account, no upload, no telemetry. The metrics (CLIP, DINO, SigLIP,
LPIPS) run locally and free. LLM judges — [Ollama](https://ollama.com) local, OpenAI opt-in —
are planned; until they land, a config naming one is **refused at `prepare`** rather than
failing after you have labelled.

## Deliberate non-goals

No training or image generation · no text-to-image in v1 (every sample needs a source image) ·
no FID (it scores a distribution, and is unstable below ~2,000 samples) · no hosted service ·
no Node at install time (the React bundle ships pre-built in the wheel).

## The manual

A full user + architecture guide will ship as a PDF, attached to each release.

<!-- Placeholder: link the released Manual PDF here. -->

## Development

```sh
uv sync --all-extras                 # omit --all-extras for a scoring-free install
uv run pytest -m "not integration"   # the fast suite: no network, no model downloads
cd web && pnpm install && pnpm build # builds into ../lensguard/static/
```

## License

[MIT](LICENSE).
