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
- **Native `EventSource`** for SSE. No SSE library.
- **No auth library.** There is no login. Identity is an anonymous
  `owner_session_id` UUID in `localStorage` (see `src/lib/session.ts`).
- **Hosting:** Vercel (static build).

---

## 🔴 The UI is the documentation

The repo ships no explanatory docs — **the product does the explaining.** This is
a product requirement, not a nicety.

- **Narrate long work truthfully.** Training takes minutes. The console names
  what is actually happening — caching latents, injecting adapters into
  cross-attention layers, step 12/120 with real loss and real ETA. **A spinner is
  never an acceptable substitute for an explanation.**
- **State costs before incurring them.** If a generation takes 40 seconds, say so
  before the user clicks.
- **Explain every metric in place.** Each metric name carries a one-sentence
  explanation of what it measures *and what it misses*. Show the threshold next
  to the score, so PASS/FAIL is self-evident.
- **State limits plainly.** The 60-day retention policy, the queue position, the
  daily cap, the CPU budget. Stated limitations beat discovered ones.
- **Never fake progress.** No indeterminate bar pretending to be determinate, no
  animation implying work that isn't happening. Every number on screen came from
  the backend. (Rule 1.)

## Backend integration

- Talks to the FastAPI backend over JSON. Base URL from `VITE_API_BASE_URL`.
- Always use the `api` client from `@/lib/api` — it handles base URL, JSON, the
  session header, timeouts, and typed `ApiError`s (including the `isNetworkError`
  flag that distinguishes CORS/network from HTTP failures).
- **`owner_session_id`** is minted once in `localStorage` and attached to every
  request by the http client. Never thread it through component props.
- **The Space cold-starts.** The first request after idle can take a while.
  Handle it with a truthful "waking up" state, not a hung spinner.
- **Images are read directly from public GCS URLs**, not proxied through the
  backend — the backend's CPU is needed for inference.

## SSE

- One typed wrapper in `src/lib/sse.ts` over native `EventSource`. Events are
  discriminated on `type` (`log` | `phase` | `step` | `artifact` | `done` |
  `error`) — see architecture §4.
- `step` events feed the Recharts chart; `log` and `phase` events feed the
  narrated console.
- Handle reconnection, and handle a run that dies with the Space. Surface it
  honestly — do not hide an orphaned run behind a spinner.

## Dependency policy

See universal policy in [../AGENTS.md](../AGENTS.md). Frontend-specific:

- **HTTP:** native `fetch` via `src/lib/http.ts`. **No axios, ky, got, superagent.**
- **SSE:** native `EventSource`. No library.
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
│   ├── lib/               # env, session, http, api, sse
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
- An HTTP or SSE library when the native API would do.
- A spinner where a narration belongs.
- Any displayed number that didn't come from the backend.
- Mixing client state libraries (Zustand + Jotai + Redux) in one project.
- `any` annotations to silence the type-checker.
- Custom CSS files alongside Tailwind.
- Re-implementing a shadcn primitive by hand.
- Reaching for Next.js, SSR, or any framework needing a Node server in front of
  the SPA.
