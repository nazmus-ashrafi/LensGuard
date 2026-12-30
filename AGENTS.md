# Contributing to LensGuard

This file is the guide for anyone changing LensGuard's code, human contributors and
coding agents alike. Read it before touching code.

If an `AGENTS.local.md` sits beside this file, read it too. It holds local
instructions for this machine and is not tracked.

**Project:** LensGuard, a bake-off harness that measures how well each
image-quality metric, or local LLM judge, agrees with blind human judgements
**on images it has not seen**, and screens out the ones that do not beat chance.

Given labelled images, it collects blind human verdicts, fits a threshold per
candidate on a frozen calibration split, validates each one **once** on held-out
data, and reports every candidate's held-out J and interval. It ranks none and selects
none. Output is a frozen `lensguard.json`. A gate the researcher selects in the Studio
is saved as `lensguard-gate.json` and loads in a few lines in another pipeline.

**It does not train models and it does not generate images.**

---

## 🔴 The rules

**1. Real math, never simulation.** Every number the UI shows is computed. No mocked
scores, no fabricated confidence intervals, no fake progress bars, no `sleep()`
standing in for work. If it cannot be computed for real inside the budget, the
feature is cut, not faked. **A simulated metric is the most damaging thing a change
can add to this codebase**, because the entire product is a claim about measurement.
A tool that measures other metrics has to meet the standard it applies to them.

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
- **Report, do not choose.** List every candidate in the order of `lensguard.yaml`
  (for an imported corpus without one, the order of its score columns) with its
  held-out J and interval. Never rank candidates, select a gate automatically or
  describe one candidate as better than another. The only screen is factual: whether
  a held-out J interval lies entirely above zero. A gate is the researcher's explicit
  choice among the candidates that pass it. The Studio's gate dialog states that choosing
  the highest held-out J tends to overstate that candidate's performance.
- **Report `J`, not accuracy.** Real corpora are heavily imbalanced (ours ran 84%
  rejects), and accuracy flatters any gate on an imbalanced set.
- **Every candidate scores every image, or the run stops.** A candidate that failed to
  score an image is named with its reason before held-out is read; nothing is reported on a
  subset, and nothing is silently dropped. The same holds for a split without both verdicts.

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
├── LICENSE.txt
├── pyproject.toml      # the `lensguard` package
├── uv.lock             # pinned Python dependencies
├── .env.example        # the optional internal settings, all with working defaults
├── .github/workflows/  # CI, and the timestamp action that writes ots-proofs/
├── assets/             # the README's images
├── examples/           # an example project with its own guide (not part of the wheel)
├── tools/              # scripts that assembled the ImagenHub evaluation corpus
├── ots-proofs/         # OpenTimestamps proofs for pushed commits (written by CI)
├── lensguard/          # THE PACKAGE — what `pip install lensguard` installs
│   ├── config.py       #   internal settings (pydantic-settings)
│   ├── core/           #   derivation + gate: shared by cli/ and server/, owned by neither
│   ├── candidates/     #   the plugin layer — anything scoring an image on [0, 1]
│   ├── ledger/         #   local SQLite: projects, images, splits, labels, scores, runs
│   ├── server/         #   the local FastAPI app (Studio + JSON API)
│   ├── cli/            #   the `lensguard` command surface
│   └── static/         #   the built React bundle, package data (gitignored; built from web/)
├── tests/
└── web/                # React SPA source (see web/AGENTS.md) — builds into lensguard/static/
```

**`lensguard/` is the importable package**, which is why the old `backend/app/` had
to be renamed: `app` is too generic to ship on PyPI.

## The command surface

Six commands. Three open the browser; the terminal owns what is genuinely files.

| Command | What |
| --- | --- |
| `lensguard demo` | Studio on a working demo project — the ten seconds that earn the install |
| `lensguard init` | writes a **working** `lensguard.yaml`, not a blank one |
| `lensguard prepare` | link metadata, report orphans, freeze the split |
| `lensguard label` | Studio → **Label** screen (blind verdicts) |
| `lensguard bake-off` | score, derive, validate once, freeze `lensguard.json` |
| `lensguard studio` | Studio → **Report** screen |

One more command sits outside the main path: `lensguard import` loads a CSV whose scores
and human verdicts already exist, in place of `prepare` and `label`. It records those
verdicts as imported, because it cannot verify they were collected blind.

**The human writes the config.** `lensguard.yaml` is authoritative and hand-edited;
the Studio never generates it. That is why there is no round-trip problem.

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

Frontend specifics live in `web/AGENTS.md`.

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
  hides a real error is a bug. *(There are currently no sanctioned swallows.)*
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

