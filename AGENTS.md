# Agent Instructions

This file is the source of truth for any coding agent (Claude Code, Codex,
Antigravity, Cursor) working in this repo. Read it before touching code.

**Project:** LensGuard — a visual asset quality gate. It fine-tunes an
open-weight image model on a small product dataset with LoRA, edits reference
photos into new asset variations, scores every generated asset on three automated
visual metrics (CLIP / LPIPS / DINO), gates model promotion on those scores, and
routes rejected assets into a failure pool whose aggregate trends say what the
dataset is missing.

**Read before writing code:** `docs/TODO.md` (the current open work item),
`docs/prd.md` (what we're building), `docs/architecture.md` (how). These are
working documents and are not tracked in git.

---

## 🔴 The rules

**1. Real math, never simulation.** Every number the UI shows is computed. No
mocked losses, no fabricated metric scores, no fake progress bars, no `sleep()`
standing in for work. If it cannot be computed for real inside the budget, the
feature is cut — not faked. **A simulated metric is the single most destructive
thing you can add to this codebase**, because the entire product is a claim about
measurement.

**2. Zero ongoing cost.** Every service is free at our usage level, permanently.
Never introduce a paid service, a **paid** GPU tier, a paid API, or anything that
depends on trial credits. (The free ZeroGPU tier is fine; a paid GPU is not.) If a
task seems to require paid compute, stop and report it.

**3. The repo tracks code and product only.** Working documents — plans, specs,
notes, scratch material — stay untracked. See `.gitignore`. Keep commits, code
comments, and the README about the software itself.

**4. Honesty in the UI.** Long operations are narrated with specific, truthful
detail. Limits are stated, not hidden. Errors surface real information. No
spinner is ever a substitute for an explanation.

**5. Scope discipline.** `docs/TODO.md` holds exactly **one open work item**.
Work only that item. No speculative work, no building ahead, no starting the next
item because it seems efficient — later items are deliberately underspecified and
are expected to change once the current one lands. **When the open item is done,
stop and report. Do not open the next one yourself.**

**6. Version control is driver-operated.** Do not `commit`, `push`, or `pull`
unless explicitly asked to. Prepare the change, say it's ready, and wait.

**7. Drift is reported, never silently fixed.** If `scripts/check_drift.py` — or
your own reading — finds active files describing a retired architecture (or any
inconsistency between the code and the docs), **surface the specific findings to
the driver and wait.** Do not auto-rewrite them. A wrong "fix" to the control plane
(AGENTS.md, README, config) is as dangerous as the drift itself, and a sweep of
"corrections" the driver hasn't seen is exactly what we must avoid. Detect → report
→ wait for the go-ahead.

---

## Stack

- **Frontend:** Vite + React SPA + TypeScript, Tailwind, shadcn/ui, Recharts — on Vercel
- **Backend + compute:** **native Gradio** + PyTorch + Diffusers — on Hugging Face **ZeroGPU** (free, metered NVIDIA GPU). Every function (data + GPU) is a Gradio endpoint; the frontend calls them via `@gradio/client`. **No FastAPI.**
- **Object storage:** Google Cloud Storage (dataset, LoRA adapters, generated assets)
- **Analytics:** Google BigQuery (runs, assets, failure_pool, human_evals, active_version)
- **Experiment tracking:** Weights & Biases
- **Package management:** `uv` (backend), `pnpm` (frontend)

Stack is locked unless explicitly changed. Don't propose alternatives without a
stated reason.

### The constraint that explains every decision

**ZeroGPU: a fast, free NVIDIA GPU, borrowed per call and rationed by a daily
quota** (~2 min/day anonymous, ~5 min logged-in, charged to the visitor). The GPU
is powerful (measured: ~0.1s/training-step, ~0.4s/generation, ~6GB of 47GB VRAM) —
so we are not rationing *power*, we are rationing *seconds*. Every performance
decision descends from the quota, not from weak compute.

Two structural consequences (read `docs/architecture.md` §1–§3):
- The GPU is only available inside a `@spaces.GPU` function, borrowed then released
  — so live training is a **streaming generator**, never a background task, and
  there is no process-wide lock (ZeroGPU's scheduler handles concurrency).
- The FastAPI-mounted-on-Gradio pattern **breaks ZeroGPU detection** — verified.
  The backend is therefore **100% native Gradio**. Never introduce FastAPI, SSE, or
  a self-run server.

*(CPU / `segmind/tiny-sd` survive only as a documented degraded-mode fallback if
ZeroGPU ever goes paid — never the primary path.)*

## Repo layout

```text
LensGuard/
├── AGENTS.md           # this file
├── CLAUDE.md           # imports this file (Claude Code reads CLAUDE.md, not AGENTS.md)
├── README.md           # public product README
├── NEXT.md             # cross-agent handoff baton (gitignored)
├── docs/               # PRD, architecture, notes (gitignored)
├── backend/            # native Gradio + PyTorch (see backend/AGENTS.md)
└── frontend/           # React SPA (see frontend/AGENTS.md)
```

---

## Working across agents

Multiple agents work this repo in turns. Continuity comes from git and one file.

- **`NEXT.md` is the baton.** Before you stop working, update it: what you
  finished, what is in flight, what is blocked, what the next agent should pick
  up, and any decision that was made and should not be relitigated.
- **Read `NEXT.md` first**, before planning anything.
- **Commit your work.** A turn that ends with uncommitted changes hands the next
  agent a mess. Small, focused commits.
- **After every `git push`, wait and then `git pull --rebase origin main`.** A
  GitHub Action timestamps each pushed commit (OpenTimestamps) and commits the
  proof back into `ots-proofs/` on `main`. That means `origin/main` moves ahead
  of you after every push. Skip the pull and your next push is rejected.
- Decisions belong in `NEXT.md` or `docs/`, never only in a chat transcript — the
  next agent cannot see your conversation.

---

## Dependency policy

**Default: write it yourself. Reach for a library only when the alternative would
be non-trivial, error-prone, or reinvention of a standard.** Every dependency is a
liability — bundle size, supply-chain risk, future upgrade work.

OK to depend on:

- Things that are genuinely hard to get right (HTTP clients, ASGI servers, ML
  frameworks, cloud SDKs, model libraries).
- The declared stack (Gradio, PyTorch, Diffusers, `spaces`, React, Vite, the GCP
  clients, W&B, Recharts, shadcn/ui).

Not OK:

- Helper libraries that wrap 5–20 lines of stdlib or platform APIs.
- Frameworks where a function would do.
- "Nicer API" layers on top of an already-present dependency.
- **Anything that adds a runtime cost or a service dependency.** (Rule 2.)

Before adding a runtime dep, answer in the commit message:

1. What exactly does it do that we can't write in <30 lines of clear code?
2. How often does it get used?
3. What's its maintenance / transitive-dep footprint?

Per-stack specifics live in `backend/AGENTS.md` and `frontend/AGENTS.md`.

## Configuration

A single settings module is the source of truth for environment per service
(`backend/app/config.py`, `frontend/src/lib/env.ts`). Do not call `os.getenv` /
read `import.meta.env` directly in app code. Do not call `load_dotenv` anywhere.
If a third-party SDK reads env vars directly, mirror them in the settings module
— don't sprinkle `setdefault` elsewhere.

Fail fast on startup if required config is missing. No silent fallbacks that hide
real config errors.

**Every threshold, hyperparameter, and limit is configuration**, not a magic
number in a function body. The metric thresholds in particular *are* the product
logic — they belong in settings, and they are shown in the UI.

## Code style (universal)

- **Small, obvious functions.** A 15-line function with clear names beats a
  three-class abstraction.
- **No premature abstraction.** Three similar lines is better than a badly-named
  base class. Extract when there's a third caller, not a hypothetical one.
- **No error handling for cases that can't happen.** Trust internal callers and
  framework guarantees. Validate only at boundaries: HTTP input, external APIs,
  cloud writes, untrusted parsing.
- **Never swallow an exception to make a failure look like a success.** Catch to
  add context, to release a lock, or to degrade *visibly*. A caught exception
  that hides a real error is a bug. (The one exception: W&B failures are logged
  and swallowed — tracking must never fail a training run.)
- **No backwards-compat shims** unless explicitly asked for.
- **No feature flags** added speculatively. (`TRAINING_ENABLED` is a deliberate
  kill switch, not a speculative flag.)
- **Comments:** explain *why* when non-obvious, never *what*. Remove stale TODOs.
- **Keep files focused.** Prefer small modules.
