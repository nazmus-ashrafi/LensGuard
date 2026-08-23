# Agent Instructions

This file is the source of truth for any coding agent (Claude Code, Codex,
Antigravity, Cursor) working in this repo. Read it before touching code.

**Project:** LensGuard — a bake-off harness that tells you which image-quality
metric, or LLM judge, can actually stand in for human judgement **on your own
data**. And it tells you when none of them can.

You give it labelled images. It collects blind human verdicts, fits a threshold per
candidate on a frozen calibration split, validates each one **once** on held-out
data, and reports which candidates beat chance — refusing to rank the ones it cannot
statistically separate. Output is a frozen `lensguard.json` you can load in six lines
in your own pipeline.

**It does not train models and it does not generate images.** That was the previous
incarnation of this repo (see *History*, below) and is a v2 ambition at most.

**Read before writing code:** `docs/oss/00-the-story.md` (the intent — it outranks
the spec), `docs/oss/01-user-flow.md` (the spec), `docs/oss/02-tasks.md` (the task
list and schedule), `docs/oss/open-questions.md` (the deferral register). All
gitignored working documents.

## Collaboration style

Explain unfamiliar commands and design decisions briefly in plain language. State what
something does, why it is needed, and how it connects to the product.

Work in small, reviewable units. Give the next actionable step after the overall direction
is clear, avoid unnecessary walls of text, and expand when asked or when an important risk
requires explanation.

---

## 🔴 The rules

**1. Real math, never simulation.** Every number the UI shows is computed. No mocked
scores, no fabricated confidence intervals, no fake progress bars, no `sleep()`
standing in for work. If it cannot be computed for real inside the budget, the
feature is cut — not faked. **A simulated metric is the single most destructive
thing you can add to this codebase**, because the entire product is a claim about
measurement. A tool that lies about measurement while accusing other tools of lying
about measurement is worse than useless.

**2. Zero ongoing cost, and local-first by default.** A default install talks to no
paid service, requires no account, and needs no API key. The local judge (Ollama) is
the default path precisely because it is free and the images never leave the
machine. Paid providers are **opt-in, BYO key, and must show a cost estimate and get
consent before spending a cent.** Never introduce a paid dependency, and never make
one load-bearing.

**3. The repo tracks code and product only.** Working documents — plans, specs,
notes, scratch material — stay untracked. See `.gitignore`. Keep commits, code
comments, and the README about the software itself.

**4. Honesty in the UI.** Long operations are narrated with specific, truthful
detail. Limits are stated, not hidden. Errors surface real information. No spinner
is ever a substitute for an explanation. **Show a percentage only when you can
compute one** — elapsed time is honest, a fabricated progress bar is not.

**5. Scope discipline.** `docs/oss/02-tasks.md` holds the task list; work the **one**
item the driver has opened. No speculative work, no building ahead, no starting the
next task because it seems efficient — later tasks are deliberately underspecified
and are expected to change once the current one lands. **When the open item is done,
stop and report. Do not open the next one yourself.**

**6. Version control is driver-operated.** Do not `commit`, `push`, or `pull` unless
explicitly asked to. Prepare the change, say it's ready, and wait.

**7. Drift is reported, never silently fixed.** If your reading finds active files
describing a retired architecture (or any inconsistency between the code and the
docs), **surface the specific findings to the driver and wait.** Do not auto-rewrite
them. A wrong "fix" to the control plane (AGENTS.md, README, config) is as dangerous
as the drift itself, and a sweep of "corrections" the driver hasn't seen is exactly
what we must avoid. Detect → report → wait for the go-ahead.

*(`scripts/check_drift.py` automated the detection half of this rule until
2026-07-23. It was retired to `graveyard/` because its forbidden-term list banned
FastAPI, uvicorn and SSE — all three now required — making it a tripwire aimed at the
correct architecture. The rule stands without it. Its successor is expected to assert
the dependency layering described below.)*

---

## 🔴 The methodology — the rules a deadline will tempt you to break

These are not style preferences. They are the reason anyone would trust the output,
and each one is individually load-bearing. **Breaking any of them silently produces
numbers that look better and mean less.**

- **Labels are collected blind.** A human never sees a candidate's score before
  giving a verdict. A verdict anchored to `DINO 0.94` produces a threshold fitted to
  anchored labels, which is circular. The ledger records `scores_were_blind` because
  the claim has to be auditable, not merely asserted.
- **The split is frozen before labelling** and never reshaped afterwards. Not
  re-sampled, not re-balanced, not "just re-run with a different seed."
- **Held-out data is used once.** Fitting a threshold, seeing the held-out result,
  and adjusting is the exact self-deception the split exists to prevent.
- **Never re-fit to rescue a bad number.** A candidate that fails validation is a
  finding, and reporting it is the product. A legitimate v2 is a *new derivation on
  more data* — the evidence changing, not the outcome.
- **Refuse to rank inside the noise band.** If two candidates' Wilson intervals
  overlap, the report says they are indistinguishable and says how many more labels
  would separate them. It does not pick one.
- **Disclose the selection effect.** Choosing the winner by its held-out result
  makes that winner's score an upper bound. Say so, every time, unprompted.
- **Report `J`, not accuracy.** Real corpora are heavily imbalanced (ours ran 84%
  rejects), and accuracy flatters any gate on an imbalanced set.
- **A skipped candidate is reported with its reason**, never silently dropped.

---

## Stack

- **Package:** `lensguard` on PyPI — `pip install lensguard`, Python 3.12+
- **Server:** **FastAPI** + uvicorn, bound to `127.0.0.1` only, serving both the
  Studio and its JSON API from **one process on one port**
- **Studio:** Vite + React + TypeScript, Tailwind, shadcn/ui, Recharts — **pre-built
  at release time** into `lensguard/static/` and shipped inside the wheel
- **Store:** **SQLite** (stdlib `sqlite3`), one file per project. No server, no ORM
- **Scoring:** PyTorch + `transformers` (CLIP, SigLIP, DINO), `lpips`
- **Judges:** Ollama (default, local, free) · OpenAI (opt-in, BYO key)
- **Config:** user-authored `lensguard.yaml` (promptfoo-style) + `pydantic-settings`
  for internals
- **Package management:** `uv` (Python), `pnpm` (web)

Stack is locked unless explicitly changed. Don't propose alternatives without a
stated reason.

### The constraint that explains every technical decision

> **`pip install lensguard` must give a stranger a working tool in under a minute,
> with no account, no cloud project, no API key, no Node, and no GPU.**

Almost every structural choice descends from that one sentence:

- **SQLite, not a database server** — zero core dependencies, and the ledger is
  thousands of rows, not millions.
- **The React bundle is pre-built and shipped as package data.** Our users have
  Python and very often no Node at all, and must never need it. `pip install` must
  never invoke npm. This is why `web/` builds into `lensguard/static/` and why the
  release is a two-stage build.
- **One process, one port.** A local single-user tool does not need a separate API
  server; the FastAPI app serves the bundle and the JSON API together.
- **Cloud is an optional extra, lazy-imported, never a core dependency.** GCS,
  BigQuery, and anything Hugging Face live behind extras. Core must import and run
  with none of them installed.
- **Ollama is the default judge** because it is free, local, and keeps the promise
  that images never leave the machine.

**The dependency layering is a hard boundary, not a preference:** nothing under
`lensguard/core/` may import a web framework, a cloud SDK, or an optional extra.
`core/` and `candidates/` are consumed by *both* `cli/` and `server/` — neither
surface owns the logic. Optional extras are imported **inside functions**, so a
missing extra is a clear error at the point of use rather than an ImportError at
startup.

### Known ceiling, recorded so nobody is surprised

Single process + SQLite + in-memory jobs is correct for a local single-user tool and
is exactly what has to be replaced the day someone proposes hosting this
multi-tenant. That is not a reason to build differently today.

## Repo layout

```text
LensGuard/
├── AGENTS.md           # this file
├── CLAUDE.md           # imports this file (Claude Code reads CLAUDE.md, not AGENTS.md)
├── README.md           # public product README
├── NEXT.md             # cross-agent handoff baton (gitignored)
├── pyproject.toml      # the `lensguard` package
├── docs/               # story, user flow, tasks, open questions (gitignored)
├── lensguard/          # THE PACKAGE — what `pip install lensguard` installs
│   ├── config.py       #   internal settings (pydantic-settings)
│   ├── core/           #   derivation + gate: shared by cli/ and server/, owned by neither
│   ├── candidates/     #   the plugin layer — anything scoring an image on [0, 1]
│   ├── ledger/         #   local SQLite: projects, images, splits, labels, scores, runs
│   ├── server/         #   the local FastAPI app (Studio + JSON API)
│   ├── cli/            #   the `lensguard` command surface
│   └── static/         #   the built React bundle, package data (gitignored; built from web/)
├── tests/
├── web/                # React SPA source (see web/AGENTS.md) — builds into lensguard/static/
└── graveyard/          # retired demo-app code, reference only (gitignored)
```

**`lensguard/` is the importable package**, which is why the old `backend/app/` had
to be renamed: `app` is too generic to ship on PyPI.

## The command surface

Six commands. Three open the browser; the terminal owns what is genuinely files.

| Command | What |
| --- | --- |
| `lensguard demo` | Studio on a working demo project — the ten seconds that earn the install |
| `lensguard init --example` | writes a **working** `lensguard.yaml`, not a blank one |
| `lensguard prepare` | link metadata, report orphans, freeze the split |
| `lensguard label` | Studio → **Label** screen (blind verdicts) |
| `lensguard bake-off` | score, derive, validate once, freeze `lensguard.json` |
| `lensguard studio` | Studio → **Report** screen |

**The human writes the config.** `lensguard.yaml` is authoritative and hand-edited;
the Studio never generates it. That is why there is no round-trip problem.

---

## Working across agents

Multiple agents work this repo in turns. Continuity comes from git and one file.

- **`NEXT.md` is the baton.** Before you stop working, update it: what you finished,
  what is in flight, what is blocked, what the next agent should pick up, and any
  decision that was made and should not be relitigated.
- **Read `NEXT.md` first**, before planning anything.
- **Commit your work.** A turn that ends with uncommitted changes hands the next
  agent a mess.
- **Commits are prefixed with the task and scoped to it: `P0.4: <what changed>`.**
  A task is the *scope* of a commit series, not the unit — **one task normally
  produces several small, focused commits**, each doing one thing. Split by what
  changed, not by what is convenient to stage. Work that belongs to no task
  (control-plane edits, doc rewrites) uses a plain prefix like `docs:` rather
  than borrowing a task number it did not do.
- **After every `git push`, wait and then `git pull --rebase origin main`.** A GitHub
  Action timestamps each pushed commit (OpenTimestamps) and commits the proof back
  into `ots-proofs/` on `main`. That means `origin/main` moves ahead of you after
  every push. Skip the pull and your next push is rejected.
- Decisions belong in `NEXT.md` or `docs/`, never only in a chat transcript — the
  next agent cannot see your conversation.

---

## Dependency policy

**Default: write it yourself. Reach for a library only when the alternative would be
non-trivial, error-prone, or reinvention of a standard.** Every dependency is a
liability — install size, supply-chain risk, future upgrade work. For a tool whose
pitch is "one pip install, no setup," it is also a direct cost to the product.

OK to depend on:

- Things that are genuinely hard to get right (HTTP clients, ASGI servers, ML
  frameworks, model libraries).
- The declared stack (FastAPI, uvicorn, PyTorch, `transformers`, `lpips`,
  pydantic-settings, React, Vite, Recharts, shadcn/ui).

Not OK:

- Helper libraries that wrap 5–20 lines of stdlib or platform APIs.
- Frameworks where a function would do.
- "Nicer API" layers on top of an already-present dependency.
- **Anything that adds a runtime cost or a service dependency.** (Rule 2.)
- **Anything that makes a default install heavier** without earning it. A cloud SDK,
  a GPU library, or a provider client belongs behind an extra.

Before adding a runtime dep, answer in the commit message:

1. What exactly does it do that we can't write in <30 lines of clear code?
2. How often does it get used?
3. What's its maintenance / transitive-dep footprint?
4. **Core or extra?** If it isn't needed to derive a threshold from labelled images,
   it is an extra.

Frontend specifics live in `web/AGENTS.md`. *(The backend equivalent went to the
graveyard on 2026-07-23 — it was entirely about native Gradio and ZeroGPU. Its
replacement gets written when the FastAPI server lands.)*

## Configuration — three layers, do not confuse them

| Layer | Who writes it | Where |
| --- | --- | --- |
| **Project config** | **the user, by hand** | `lensguard.yaml` in their project dir |
| **Internal settings** | us | `lensguard/config.py`, `web/src/lib/env.ts` |
| **The frozen artifact** | **the derivation, once** | `lensguard.json` — read-only forever |

- Never `os.getenv` / read `import.meta.env` directly in app code. Never call
  `load_dotenv` anywhere. If a third-party SDK reads env vars directly, mirror them
  in the settings module — don't sprinkle `setdefault` elsewhere.
- Fail fast when required config is missing. No silent fallbacks that hide real
  config errors. **But the package must import with no config present at all** — a
  required-by-default setting makes `import lensguard` fail for every user who
  hasn't configured anything yet.
- **Every hyperparameter and limit is configuration**, not a magic number in a
  function body.
- 🔴 **Thresholds are the exception, and it is the important one.** A derived
  threshold is **not** a setting and must never be a default in `config.py`. It is
  *fitted evidence*, and it lives in the frozen artifact with its full provenance —
  candidate, model snapshot, n, split sizes, J, CI, derivation date. A threshold a
  human can edit is a threshold a human can fudge.

## Code style (universal)

- **Small, obvious functions.** A 15-line function with clear names beats a
  three-class abstraction.
- **No premature abstraction.** Three similar lines is better than a badly-named base
  class. Extract when there's a third caller, not a hypothetical one.
- **No error handling for cases that can't happen.** Trust internal callers and
  framework guarantees. Validate only at boundaries: HTTP input, external APIs,
  user-supplied paths, untrusted parsing.
- **Never swallow an exception to make a failure look like a success.** Catch to add
  context, to release a resource, or to degrade *visibly*. A caught exception that
  hides a real error is a bug. *(There are currently no sanctioned swallows. The old
  W&B carve-out went with the training code.)*
- **No backwards-compat shims** unless explicitly asked for.
- **No feature flags** added speculatively.
- **Comments:** explain *why* when non-obvious, never *what*. Remove stale TODOs.
- **Keep files focused.** Prefer small modules.

## Tests

- **Prefer unit over integration.** Mock at the service boundary.
- The fast suite (`pytest -m "not integration"`) stays green with **no network, no
  model download, and no optional extras installed**.
- Integration tests go behind `@pytest.mark.integration`.
- **Required coverage:** threshold derivation, the gate's decision boundaries, the
  ledger writers, and the candidate contract. These are where a bug is silent and
  expensive — a wrong score poisons every number downstream of it and nothing
  crashes.
- **Do not mock a candidate's *value* in a gate test and call it covered.** The gate
  is the product; test its real decision boundaries — above, below, and exactly at.
- **A verification the broken version also passes is not a verification.** When you
  add a guard, confirm it fails against the bug it exists to catch.

---

## History — what this repo was, and why the graveyard exists

LensGuard began as a hosted demo: a LoRA fine-tune of Stable Diffusion 1.5 on a small
product dataset, served as a native Gradio app on Hugging Face ZeroGPU, gating asset
promotion on CLIP/LPIPS/DINO. That app is real, was deployed, and is preserved at tag
**`known-good-2026-07-20b`**.

**It is also where this product came from.** Its gate was derived from 97 blind human
labels and then failed its held-out validation — **Youden's J = −0.052**, no better
than chance — and shipping that failure honestly, rather than re-tuning until the
number looked good, is the decision the OSS generalises. A second finding from the
same corpus: CLIP, the image↔text metric, was nearly blind to prompt drift (J=0.121),
the very failure mode it is universally assumed to catch.

The training, generation, cloud, and Gradio code moved to `graveyard/` on 2026-07-23.
It is gitignored reference material; the authoritative copy is git history. **Do not
reintroduce any of it without an explicit instruction** — in particular, the old
`backend/AGENTS.md` forbids FastAPI, which is now required.
