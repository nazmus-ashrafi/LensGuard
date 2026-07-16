# Frontend — agent notes

The React SPA for LensGuard. Read [../AGENTS.md](../AGENTS.md) first — the four
rules and the universal conventions live there. This file adds frontend-specific
rules.

Design contract: [../docs/architecture.md](../docs/architecture.md).

## Stack

- **Plain React SPA** (Vite + TypeScript, strict). **Not Next.js** — do not
  suggest Next, SSR, server components, or file-based routing.
- **Tailwind CSS** for styling. No CSS modules, styled-components, Emotion, or
  `.module.css` for component styles. Global theme tokens live in `src/index.css`.
- **shadcn/ui** for UI primitives. Add with `pnpm dlx shadcn@latest add <name>` —
  don't hand-roll what shadcn already ships.
- **React Router** for routing.
- **Recharts** for the live training loss chart.
- **`@gradio/client`** — the *only* transport to the backend. Every backend
  function (data + GPU) is a Gradio endpoint; `@gradio/client` calls them and
  consumes the streaming generators (train/generate). **No REST, no `fetch` to a
  custom API, no SSE/`EventSource`** — the backend is native Gradio, not FastAPI.
- **No auth library.** There is no login. Identity is an anonymous
  `owner_session_id` UUID in `localStorage` (see `src/lib/session.ts`), passed as
  an argument to the Gradio calls.
- **Hosting:** Vercel (static build).

---

## 🔴 The UI is the documentation

The repo ships no explanatory docs — **the product does the explaining.** This is
a product requirement, not a nicety.

- **Narrate long work truthfully.** The training console names what is actually
  happening — caching latents, injecting adapters into cross-attention layers,
  step 40/300 with real loss and real ETA, streamed from the Gradio generator. **A
  spinner is never an acceptable substitute for an explanation.**
- **State costs before incurring them.** If a generation takes a couple of seconds,
  or the daily GPU quota is nearly spent, say so before the user clicks.
- **Explain every metric in place.** Each metric name carries a one-sentence
  explanation of what it measures *and what it misses*. Show the threshold next
  to the score, so PASS/FAIL is self-evident.
- **State limits plainly.** The 30-day retention policy, the ZeroGPU queue
  position, the daily GPU quota. Stated limitations beat discovered ones.
- **Never fake progress.** No indeterminate bar pretending to be determinate, no
  animation implying work that isn't happening. Every number on screen came from
  the backend. (Rule 1.)

## Backend integration (Gradio, not REST)

- One typed wrapper in `src/lib/client.ts` over `@gradio/client`: connect to the
  Space (`VITE_SPACE_ID`), call each endpoint, and consume streaming generators.
  `src/lib/api.ts` exposes product-level calls on top of it.
- **`owner_session_id`** is minted once in `localStorage` and passed as an argument
  to every Gradio call. Never thread it through component props.
- **GPU calls (train/generate) go from the browser directly**, so ZeroGPU charges
  the visitor's own quota. Never route them through a server we control.
- **The Space cold-starts** and GPU calls may queue. Handle both with truthful
  "waking up" / "position N in queue" states, not a hung spinner.
- **Images are read directly from public GCS URLs**, not proxied through the
  backend — the backend's GPU seconds are for inference, not for serving files.

## Streaming (the training console)

- The `train` endpoint is a **Gradio generator**: `@gradio/client` yields its
  progress events as they arrive. There is no SSE and no `EventSource`.
- Events are discriminated on `type` (`phase` | `step` | `sample` | `done` |
  `error`) — see architecture §4. `step` events feed the Recharts chart; `phase`
  events feed the narrated console.
- Handle a run that dies with the Space honestly — do not hide it behind a spinner.

## Dependency policy

See universal policy in [../AGENTS.md](../AGENTS.md). Frontend-specific:

- **Backend transport:** `@gradio/client` only. **No axios/ky/got, no `fetch` to a
  custom API, no `EventSource`.** (Plain `fetch` is fine for reading public GCS
  URLs directly.)
- **Charts:** Recharts only. Don't add a second charting library.
- **Dates:** native `Date` and `Intl.DateTimeFormat`. No moment, dayjs, date-fns.
- **Utilities:** native `Array` / `Object` / `Map`. No lodash, ramda.
- **State:** `useState` / `useReducer` / `useContext` first. Only reach for an
  external state library when the pain is real.
- **UI components:** shadcn primitives. Don't hand-roll what shadcn ships.

Before adding a package: is there a native API? Does shadcn cover it? Is it worth
the maintenance cost? If you add it, justify it in the commit message.

## Package manager

**`pnpm` only.** Not `npm install`, not `yarn add`. The lockfile is
`pnpm-lock.yaml`. If `package-lock.json` or `yarn.lock` appears, that's a bug —
delete it.

**Minimum release age: 7 days**, configured in `.npmrc`
(`minimum-release-age=10080`). pnpm refuses any package version published less
than 7 days ago. This defends against typosquat / compromised-release attacks
where a malicious version of a popular package goes live and is pulled within
hours. If a fresh package is genuinely required, override per-install and justify
it in the commit message — don't lower the global threshold.

## Layout

```text
frontend/
├── src/
│   ├── components/        # app components; shadcn primitives under components/ui/
│   │   ├── training/      # narrated console, live loss chart
│   │   ├── evaluation/    # metric HUD, threshold badges, explanations
│   │   └── failures/      # ledger, trend chart, rejection modal
│   ├── lib/               # env, session, client (@gradio/client), api
│   ├── pages/             # Landing, Dataset, Monitor, Verify, FailurePool
│   ├── App.tsx            # router
│   ├── main.tsx
│   └── index.css          # Tailwind directives + global theme tokens
├── index.html
├── vite.config.ts
├── tsconfig.json
└── package.json
```

Keep imports on the `@/*` alias (e.g. `@/lib/api`, `@/components/ui/button`).

## Code style (frontend-specific)

- **TypeScript strict.** No `any` unless there's no alternative; prefer `unknown`
  and narrow.
- **Small, composable components.** One component = one file. Components stay
  small enough to fit on one screen.
- **Tailwind classes inline.** No CSS modules or styled-components.
- All env reads go through `src/lib/env.ts`, which validates required vars at
  boot. Never read `import.meta.env.X` directly in a component.

## Testing

**No frontend tests.** Do not write `*.test.ts` / `*.test.tsx` files or introduce
a test runner. We verify the frontend in the browser plus `pnpm tsc --noEmit` and
`pnpm lint`. If you find yourself reaching for vitest, Playwright, or Cypress —
stop. Correctness for shared logic comes from keeping it simple and well-typed.

(The *backend* has tests, and the gate logic there is thoroughly tested. That's
where correctness is enforced.)

## Anti-patterns (rejected)

- Reading `import.meta.env.X` outside `lib/env.ts`.
- Any backend transport other than `@gradio/client` — REST clients, `fetch` to a
  custom API, `EventSource`/SSE. (The backend is Gradio; there is no REST API.)
- A spinner where a narration belongs.
- Any displayed number that didn't come from the backend.
- Mixing client state libraries (Zustand + Jotai + Redux) in one project.
- `any` annotations to silence the type-checker.
- Custom CSS files alongside Tailwind.
- Re-implementing a shadcn primitive by hand.
- Reaching for Next.js, SSR, or any framework needing a Node server in front of
  the SPA.
