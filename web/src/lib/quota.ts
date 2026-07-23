// ZeroGPU quota, made honest. Hugging Face exposes NO API to read remaining quota
// (open feature request huggingface_hub#2842/#3362), so a live counter is impossible.
// What we CAN do without fabricating a number:
//   - state the real policy limits (constants below, from the ZeroGPU docs),
//   - keep a clearly-labelled ESTIMATE from this browser's own generations, and
//   - snap to the REAL remaining/retry the instant a quota rejection reports one
//     (the only place a true quota number is ever exposed — the error string).
// Every value this module surfaces is exactly one of those three; none is invented.

import type { ParsedQuota } from "@/lib/api"

// Official daily quotas (HF ZeroGPU docs). Reset is 24h after first use, not a calendar day.
export const ANON_LIMIT_SEC = 120 // unauthenticated: 2 min/day
export const SIGNEDIN_LIMIT_SEC = 300 // free signed-in: 5 min/day
export const WINDOW_SEC = 24 * 60 * 60

// Per-generation cost, in the seconds ZeroGPU actually schedules (which is what a visitor is
// charged, not the wall-clock — the real work measured 4.3s).
//
// ⚠️ This MIRRORS a backend value across the boundary, so it drifts if only one side changes:
//   backend `get_generate_duration()` currently asks for 15s
//   x ZeroGPU's `duration_factor` of 1.5 for non-'xlarge' GPUs  =>  ~23s scheduled
// If backend/app/config.py's gpu_generate_* values change, change this with them.
//
// Rounded up rather than down: over-estimating usage is the honest error — it never tells a
// visitor they have more left than they do.
export const PER_GEN_EST_SEC = 23

export type QuotaTier = "anonymous" | "signed-in"
export type QuotaSource = "estimate" | "measured"

export interface QuotaState {
  tier: QuotaTier
  limitSec: number
  /** Best current view of seconds left: measured when we have it, else the estimate. */
  remainingSec: number
  perGenSec: number
  /** When the window resets (epoch ms), or null when it can't be determined. */
  resetsAt: number | null
  source: QuotaSource
}

const EPOCHS_KEY = "lensguard_quota_epochs" // this browser's own generation times (ms)
const MEASURED_KEY = "lensguard_quota_measured" // last real number parsed from a rejection
export const TOKEN_KEY = "lensguard_hf_token" // set by lib/token.ts; read here to pick the tier
const EVENT = "lensguard:quota"

interface Measured {
  remainingSec: number
  retryAt: number | null // epoch ms, or null when HF gave 0:00:00 / no time
  at: number // when we measured it
}

function read<T>(key: string): T | null {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : null
  } catch {
    return null
  }
}

function tier(): QuotaTier {
  return localStorage.getItem(TOKEN_KEY) ? "signed-in" : "anonymous"
}

function recentEpochs(): number[] {
  const now = Date.now()
  return (read<number[]>(EPOCHS_KEY) ?? []).filter((t) => now - t < WINDOW_SEC * 1000)
}

/** Record a successful generation. Also clears any stale "0 left" measurement — a success
 *  proves quota was available, so the old rejection number no longer describes reality. */
export function recordGeneration(): void {
  const epochs = [...recentEpochs(), Date.now()]
  localStorage.setItem(EPOCHS_KEY, JSON.stringify(epochs))
  localStorage.removeItem(MEASURED_KEY)
  window.dispatchEvent(new Event(EVENT))
}

/** Store the real numbers parsed from a quota rejection — this overrides the estimate. */
export function recordMeasured(quota: ParsedQuota): void {
  if (quota.remainingSec === undefined) return
  const measured: Measured = {
    remainingSec: quota.remainingSec,
    retryAt: quota.retrySec && quota.retrySec > 0 ? Date.now() + quota.retrySec * 1000 : null,
    at: Date.now(),
  }
  localStorage.setItem(MEASURED_KEY, JSON.stringify(measured))
  window.dispatchEvent(new Event(EVENT))
}

export function getQuotaState(): QuotaState {
  const t = tier()
  const limitSec = t === "signed-in" ? SIGNEDIN_LIMIT_SEC : ANON_LIMIT_SEC

  // A measurement is only trustworthy inside the window it was taken in.
  const measured = read<Measured>(MEASURED_KEY)
  if (measured && Date.now() - measured.at < WINDOW_SEC * 1000) {
    return {
      tier: t,
      limitSec,
      remainingSec: Math.max(0, measured.remainingSec),
      perGenSec: PER_GEN_EST_SEC,
      resetsAt: measured.retryAt,
      source: "measured",
    }
  }

  const epochs = recentEpochs()
  const usedSec = Math.min(limitSec, epochs.length * PER_GEN_EST_SEC)
  return {
    tier: t,
    limitSec,
    remainingSec: Math.max(0, limitSec - usedSec),
    perGenSec: PER_GEN_EST_SEC,
    resetsAt: epochs.length ? Math.min(...epochs) + WINDOW_SEC * 1000 : null,
    source: "estimate",
  }
}

export const QUOTA_EVENT = EVENT
