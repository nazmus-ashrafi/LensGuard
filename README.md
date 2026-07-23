<div align="center">

# LensGuard

**Your image quality metric is probably lying to you. This finds out.**

LensGuard tells you which image-quality metric — or LLM judge — can actually stand in
for human judgement **on your own data**. And it tells you when none of them can.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

</div>

```bash
pip install lensguard
lensguard demo
```

> **Status: pre-release.** Not on PyPI yet, and the commands below don't all exist.
> Scoring, threshold derivation and the gate are working, tested code; the CLI, the
> local server and the Studio are being built now. **[See what's done →](#status)**
>
> Every *result* in this README was measured. Every *feature* is marked with what it
> currently is.

---

## The problem

Somewhere in your pipeline is a line like `if clip_score > 0.25`. It was written by
someone who has since left. Nobody has ever checked whether it separates good images
from bad ones, because there was no obvious way to check.

Meanwhile support keeps forwarding renders with warped edges that sailed straight
through it. And when someone asks whether an LLM judge would do better, nobody can
answer that either.

**A metric that correlates with nothing still produces confident numbers.** It never
errors. It quietly passes the wrong images, and the dashboard stays green.

## What LensGuard found on its own data

LensGuard grew out of a hosted app that gated image generation on CLIP and DINO. Its
thresholds were fitted to 97 blind human labels on a calibration split, then validated
**once** on held-out data:

| | |
| --- | --- |
| **Held-out Youden's J** | **−0.052** |
| Sensitivity / specificity | 60% / 34.8% |
| Calibration J — the same rule, on the data it was fitted to | +0.582 |

A J at or below zero means **no discrimination on unseen data**. The rule fit its
calibration split beautifully and generalised to nothing.

We didn't re-tune it. Re-fitting after seeing the held-out result is exactly the
self-deception a held-out split exists to prevent — so the gate shipped derived,
displayed, and deliberately **not enforced**, with the thresholds shown beside every
score and no verdict claimed.

The second finding is the one that stings. The largest failure category was prompt
drift — 35 of 81 rejections — and **CLIP, the image↔text metric, was nearly blind to
it** (J = 0.121, specificity 0.12). The metric everyone reaches for to catch *"does
this match the prompt"* was the one that couldn't.

None of that is knowable without human labels to check against. LensGuard exists to
make collecting them cheap enough that you actually do it.

## How it works

```
init ──► prepare ──► label ──► bake-off ──► studio
  │         │          │           │           │
  └ YAML    └ freeze   └ BLIND     └ derive    └ read the
    config    the        human       + validate   leaderboard
              split      verdicts    ONCE
```

**1 · Point it at a folder.** Images plus a CSV of prompts. Nine lines of YAML, and
`lensguard init --example` writes a working one you edit rather than author.

```yaml
images:   ./renders
metadata: ./metadata.csv

sample: 150        # 150 ≈ "does this work at all", 250 ≈ "which is better"
split:  0.7        # calibration / held-out — frozen at prepare time, never recomputed

candidates:
  - clip
  - dino
  - siglip
```

**2 · Label ~150 images blind**, in a local browser UI. Accept or reject, plus a
failure tag. Scores stay hidden until you decide — a verdict made while looking at
`DINO 0.94` is anchored to the machine's opinion, and a threshold fitted to anchored
labels is circular. Keyboard-driven, resumable, every verdict committed before the
next image renders.

**You don't need to label 4,000.** Around 150 tells you whether a candidate works at
all; ~250 starts to tell you which of two is better. Call it twenty-five minutes.

**3 · Run the bake-off.** Every candidate gets a threshold fitted on the calibration
split and validated once on held-out data. Paid judges show a cost estimate and ask
before spending anything.

**4 · Read the leaderboard.** Illustrative shape of the report — *these are example
numbers, not a measured result*:

| Candidate | Held-out J | Cost/1k | Speed | Verdict |
| --- | --- | --- | --- | --- |
| `openai:gpt-4o-mini` | +0.74 (0.58–0.89) | ~$0.73 | 0.5 s | ✅ best, but priced |
| `siglip` | +0.61 (0.38–0.78) | free | 0.25 s | ✅ usable, local |
| `dino` | +0.56 (0.32–0.74) | free | 0.2 s | ⚠️ ties siglip |
| `clip` | −0.05 (−0.30–0.20) | free | 0.2 s | ❌ no better than chance |

*(The only numbers in this README that are real measurements are the −0.052 held-out J
and the CLIP prompt-drift result above — both from LensGuard's own corpus.)*

Every confusion-matrix cell is clickable, showing the images behind it — including
each one the gate would have passed that you rejected.

**5 · Load the result into your pipeline.**

```python
from lensguard import Gate

gate = Gate.load("lensguard.json")

for image, prompt in new_batch:
    if gate.check(image, prompt=prompt) == "failed":
        route_to_human_review(image)
```

`lensguard.json` is frozen and carries its own provenance — candidate, model snapshot,
n, split sizes, J, confidence interval, derivation date. `Gate.load()` fails loudly if
it came from a different version.

## Why you can trust the numbers

These are the product, not features:

- **Blind labelling.** No score is visible before a human verdict, and the ledger
  records that it was blind, so the claim is auditable rather than merely asserted.
- **The split is frozen before labelling** and never reshaped afterwards.
- **Held-out data is used once.** No re-fitting to rescue a disappointing number.
- **It refuses to rank inside the noise band.** When two candidates' confidence
  intervals overlap it says they're indistinguishable and how many more labels would
  separate them, instead of crowning one.
- **It discloses the selection effect.** Picking the winner by its held-out score makes
  that score an upper bound, and the report says so unprompted.
- **It reports J, not accuracy.** Real corpora are lopsided — ours ran 84% rejects —
  and accuracy flatters any gate on an imbalanced set.
- **Skipped candidates are reported with a reason.** LPIPS needs a source image; if 60%
  of your set has none, you're told, not silently handed a shorter list.

**LensGuard is designed to be able to tell you that every candidate failed.** That
outcome is a successful run.

## Local by default

Everything runs on your machine. A SQLite file in your project directory, a server
bound to `127.0.0.1`, and images that never leave the box. No account, no upload, no
telemetry — a tool that polices honesty can't phone home quietly.

The default judge is [Ollama](https://ollama.com), because it's free and local. Hosted
providers are opt-in, bring-your-own-key, and always ask before they spend.

## Deliberate non-goals

- **No training, no image generation.** v2 ambitions at most.
- **No FID.** It scores a *distribution*, not an image, and is unstable below roughly
  two thousand samples. On a 150-image corpus it would be theatre.
- **No hosted service.** Local, single-user, one process, one port.
- **No Node.** The React bundle is pre-built into the wheel, so installing LensGuard
  never touches npm.

## Status

| Area | State |
| --- | --- |
| Threshold derivation (Youden's J, Wilson CIs) | ✅ working — 21 tests |
| The gate's decision boundaries | ✅ working — 12 tests |
| CLIP / DINO / LPIPS scoring | ✅ working, ran in production — see note |
| Studio (React) — Label + Report screens | 🚧 components exist, being ported |
| SQLite ledger | 🚧 in progress |
| FastAPI server | ⏳ not started |
| CLI (`init` `prepare` `label` `bake-off` `studio` `demo`) | ⏳ not started |
| SigLIP candidate | ⏳ planned for v1 |
| LLM judges (Ollama, OpenAI) | ⏳ planned for v1 |
| Self-contained `report.html` export | ⏳ planned |
| PyPI release | ⏳ not published |

**On the scoring tests, precisely:** the fast suite has 37 tests. Metric coverage is 4
tests pinning DINO's hand-rolled preprocessing bit-for-bit against the reference
processor — a real guard, since a silent drift there would change every score the tool
reports while nothing crashed. **The `clip_score` / `dino_score` / `lpips_score`
functions themselves have no unit tests.** They were exercised in production by the
app the −0.052 result came from, which is evidence but not coverage. That gap is known
and closes as the candidate plugin interface lands.

## Development

```bash
uv sync                             # Python deps + the venv
uv run pytest -m "not integration"  # the fast suite: no network, no model downloads
uv run ruff check .

cd web && pnpm install && pnpm build   # builds into ../lensguard/static/
```

```text
lensguard/          the Python package
├── core/           derivation + the gate — shared by cli/ and server/
├── candidates/     the plugin layer: anything scoring an image on [0, 1]
├── ledger/         local SQLite
├── server/         the local FastAPI app
├── cli/            the command surface
└── static/         the built React bundle (generated, not in git)
web/                React SPA source
tests/
```

## License

[MIT](LICENSE).
