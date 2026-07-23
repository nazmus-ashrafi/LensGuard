# The Studio (React) — agent notes

The React SPA for LensGuard. Read [../AGENTS.md](../AGENTS.md) first — the rules, the
methodology, and the universal conventions live there. This file adds Studio-specific
rules.

**Two screens in v1**, and they are the two that cannot be a CLI:

- **Label** — blind human verdicts. This *is* the ground-truth collection step.
- **Report** — the leaderboard, the confusion matrices, the separation plots, and the
  honesty blocks.

Setup screens (project, split, candidates) are **v1.1** — setup is nine lines of
hand-written YAML. Read `docs/oss/00-the-story.md` for the intent behind both screens.

> 🔴 **The Studio is load-bearing in a way most tool UIs are not.** promptfoo's web UI
> visualises a finished run and its rating is optional; ours sits in the *middle* of
> the pipeline and is mandatory. If the Label screen is unpleasant, nobody finishes
> labelling and the product produces nothing at all.

---

## Stack

- **Plain React SPA** (Vite + TypeScript, strict). **Not Next.js** — do not suggest
  Next, SSR, server components, or file-based routing. The bundle is built at release
  time and served as static package data by the Python server; there is no Node
  process in production.
- **Tailwind CSS** for styling. No CSS modules, styled-components, Emotion, or
  `.module.css` for component styles. Global theme tokens live in `src/index.css`.
- **shadcn/ui** for UI primitives. Add with `pnpm dlx shadcn@latest add <name>` —
  don't hand-roll what shadcn already ships.
- **React Router** for routing.
- **Recharts** for charts (separation plots, score distributions).
- **No auth library.** There is no login and no account. LensGuard is a local,
  single-user tool talking to a server on `127.0.0.1`.
- **Build output goes to `../lensguard/static/`** (`vite.config.ts`), where the wheel
  picks it up. `pip install lensguard` must never invoke npm.

## 🚧 Backend transport — being replaced, do not write new transport code

The Studio previously spoke to a Gradio backend over `@gradio/client`. The OSS backend
is a local FastAPI server, so the transport is being repointed to REST (**task P3.1**).

**Until P3.1 lands:**

- Don't add new calls in `src/lib/api.ts` or `src/lib/client.ts` — they are about to
  be rewritten, and anything added now is rework.
- Don't "fix" the existing Gradio calls to REST piecemeal. One deliberate pass.
- `fetch` to the local API is the *intended* destination, not an anti-pattern. The
  old rule banning it was written for the Gradio backend and no longer applies.

**When P3.1 lands, this section gets written properly** — the typed-wrapper shape, the
error contract, and how bake-off progress is streamed (SSE or polling; open in P2.6).
Whoever does P3.1 owns writing it. Do not write it speculatively.

**Already known and settled**, so record it here rather than rediscovering it:

- The server binds `127.0.0.1` only, serves the UI and the JSON API from **one origin
  on one port**, so there is no CORS story and no `VITE_API_BASE_URL` — same-origin
  relative paths.
- **Images are served by the local server from local files.** No cloud URLs, no
  signed URLs, no upload step. Nothing leaves the machine.
- **Every label write is committed before the next image renders.** No batching, no
  save button. A crash must never cost a verdict, and resumability is not optional.

---

## 🔴 The UI is the documentation

The product does the explaining. This is a product requirement, not a nicety, and for
this product it is also the differentiation.

- **Narrate long work truthfully.** Name what is actually happening — scoring 150
  images with SigLIP, deriving on 105 calibration samples, validating once on 45
  held-out. **A spinner is never an acceptable substitute for an explanation.**
- **Never fake progress.** No indeterminate bar pretending to be determinate. Show
  elapsed time, which is honest, rather than a percentage you cannot compute. Every
  number on screen was computed by the backend. (Rule 1.)
- **State costs before incurring them.** A paid judge shows its estimated cost and
  gets consent before the run, never after.
- **Explain every candidate in place.** Each one carries a one-sentence explanation of
  what it measures *and what it misses*. Show the threshold beside the score.
- **Surface the honesty blocks, don't bury them.** The selection-effect disclosure and
  the "these candidates are statistically indistinguishable" verdict are not footnotes
  — they are the reason to trust the leaderboard above them. A user who misses them
  has been misled by the layout.
- **Never show a score before a verdict on the Label screen.** A label anchored to
  `DINO 0.94` is circular, and the whole derivation rests on it not happening. This is
  a correctness constraint that happens to live in the UI.

## Dependency policy

See universal policy in [../AGENTS.md](../AGENTS.md). Studio-specific:

- **Charts:** Recharts only. Don't add a second charting library.
- **Dates:** native `Date` and `Intl.DateTimeFormat`. No moment, dayjs, date-fns.
- **Utilities:** native `Array` / `Object` / `Map`. No lodash, ramda.
- **State:** `useState` / `useReducer` / `useContext` first. Only reach for an external
  state library when the pain is real.
- **UI components:** shadcn primitives. Don't hand-roll what shadcn ships.
- **Bundle size is now a product concern.** The bundle ships inside the wheel that
  users `pip install`, so a heavy dependency is weight on every install.

Before adding a package: is there a native API? Does shadcn cover it? Is it worth the
maintenance cost? If you add it, justify it in the commit message.

## Package manager

**`pnpm` only.** Not `npm install`, not `yarn add`. The lockfile is `pnpm-lock.yaml`.
If `package-lock.json` or `yarn.lock` appears, that's a bug — delete it.

**Minimum release age: 7 days**, configured in `.npmrc` (`minimum-release-age=10080`).
pnpm refuses any package version published less than 7 days ago. This defends against
typosquat and compromised-release attacks, where a malicious version of a popular
package goes live and is pulled within hours. It matters more now than it did as a
private demo: this bundle ships to strangers inside a wheel they cannot inspect as
easily as a lockfile. If a fresh package is genuinely required, override per-install
and justify it in the commit message — **don't lower the global threshold.**

## Layout

⚠️ **In flux.** The tree below is what exists today, carried over from the demo app.
P3.4 (Label), P3.6 (Report) and P3.8 (Studio shell) reshape `pages/` and
`components/`; several current files have no place in the OSS and will go.

```text
web/
├── src/
│   ├── components/        # app components; shadcn primitives under components/ui/
│   │   └── evaluation/    # AssetTable, CorpusGallery, SeparationPlot, ScoreHUD, VerdictPanel
│   ├── lib/               # env, api, client, utils, hooks
│   ├── pages/             # Calibrate (→ Label), Calibration (→ Report), + demo-app pages
│   ├── App.tsx            # router
│   ├── main.tsx
│   └── index.css          # Tailwind directives + global theme tokens
├── index.html
├── vite.config.ts         # build.outDir → ../lensguard/static/
├── tsconfig.json
└── package.json
```

**The two screens are largely ports, not new work** — that is why they are cheap and
why the components above are worth reading before writing anything: `Calibrate.tsx` is
the Label screen; `Calibration.tsx` + `CorpusGallery` + `SeparationPlot` + `AssetTable`
are the Report screen.

Keep imports on the `@/*` alias (e.g. `@/lib/api`, `@/components/ui/button`).

## Code style

- **TypeScript strict.** No `any` unless there's no alternative; prefer `unknown` and
  narrow.
- **Small, composable components.** One component = one file. Components stay small
  enough to fit on one screen.
- **Tailwind classes inline.** No CSS modules or styled-components.
- All env reads go through `src/lib/env.ts`, which validates required vars at boot.
  Never read `import.meta.env.X` directly in a component.

## Testing — ⏸️ an open decision, do not resolve it yourself

**Current rule: no frontend tests.** No `*.test.ts` / `*.test.tsx`, no test runner.
Verification is the browser plus `pnpm tsc -b` and `pnpm lint`.

**That rule was made when the frontend was a thin skin over Gradio and all correctness
lived in the backend. The OSS inverts that premise**, and the rule has not been
re-decided. The Label screen carries real client-side logic where a bug is silent and
corrupts ground truth rather than crashing — the undo stack, the resumable queue, and
the keyboard contract in particular:

> `A` accepts, `R` rejects, `←` goes back, `U` undoes. **No arrow key is bound to
> accept/reject**, because a mis-tap must never silently write a false label into
> ground truth.

That invariant is stated in `docs/oss/00-the-story.md` and is currently guarded by
nothing.

**Flagged to the driver, awaiting a decision, due before P3.4.** Until then the rule
above stands — do not add a test runner, and do not quietly overturn it. (Rule 7.)

## Anti-patterns (rejected)

- Reading `import.meta.env.X` outside `lib/env.ts`.
- A spinner where a narration belongs.
- Any displayed number that didn't come from the backend.
- **Showing a candidate's score before the human has given a verdict.**
- Burying an honesty block below the fold while the leaderboard sits above it.
- Mixing client state libraries (Zustand + Jotai + Redux) in one project.
- `any` annotations to silence the type-checker.
- Custom CSS files alongside Tailwind.
- Re-implementing a shadcn primitive by hand.
- Reaching for Next.js, SSR, or any framework needing a Node server in front of the
  SPA — there is no Node in production, only a Python process serving static files.
