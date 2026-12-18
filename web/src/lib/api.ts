/**
 * The transport. Plain `fetch` against the local server, same origin.
 *
 * There is no base URL and no API key because the Studio and its API are one process on
 * one port — `lensguard studio` serves this bundle from the same origin it answers from.
 * In development, Vite proxies `/api` to that server, so the code path is identical.
 *
 * Replaces the `@gradio/client` transport the demo app used. That backend is gone, and the
 * rules that came with it — "no `fetch` to a custom API", "no REST" — went with it.
 */

/** One candidate measured on one split. */
export interface Performance {
  n: number
  accepts: number
  rejects: number
  sensitivity: number | null
  specificity: number | null
  youden_j: number | null
  j_low: number | null
  j_high: number | null
  /** Wilson bounds on each component — the ROC dot's error bars. */
  sens_low: number | null
  sens_high: number | null
  spec_low: number | null
  spec_high: number | null
  /** True only when the whole interval sits above zero — not just the point estimate. */
  beats_chance: boolean
}

/** One achievable operating point on the calibration sweep. */
export interface RocPoint {
  fpr: number
  tpr: number
  threshold: number
  youden_j: number
}

export interface Roc {
  /** The calibration staircase — every trade-off we swept before choosing one. */
  curve: RocPoint[]
  /** Where the fitted threshold landed on that curve. */
  chosen: { fpr: number | null; tpr: number | null; threshold: number }
  /** Held-out is ONE point by construction, with an interval on each axis. */
  heldout: {
    fpr: number | null
    tpr: number | null
    fpr_low: number | null
    fpr_high: number | null
    tpr_low: number | null
    tpr_high: number | null
  }
}

export interface LeaderboardEntry {
  candidate: string
  threshold: number | null
  applicable: boolean
  /** Why this candidate was not ranked. Never null when `applicable` is false. */
  skipped_reason: string | null
  coverage: number
  total: number
  calibration: Performance
  heldout: Performance
  /** null for a skipped candidate and for the composite, which has no score axis. */
  roc: Roc | null
  /** Candidates whose intervals overlap this one's — they cannot be ordered. */
  ties_with: string[]
  /** True for the conjunction row: measured, not fitted as a whole. */
  composite: boolean
  /** The candidates a composite conjoins. Empty for a real candidate. */
  components: string[]
}

export interface Sample {
  sample_id: string
  split: "calibration" | "heldout"
  image: string
  /** The img2img origin image path, or "" / null when the corpus recorded none. */
  reference: string | null
  /** Provenance the corpus carried — generation model, seed, source, raw rating. */
  metadata: Record<string, string>
  prompt: string | null
  verdict: "ACCEPT" | "REJECT"
  failure_tag: string | null
  note: string | null
  /** What each candidate's frozen threshold decided. null = it never scored this sample. */
  gate: Record<string, boolean | null>
  /** `<candidate>_score` keys, absent when that candidate did not score this sample. */
  [key: string]: unknown
}

export interface HoldoutQuery {
  id: number
  run_id: string
  inputs_hash: string
  n_candidates: number
  n_heldout: number
  queried_at: string
}

/**
 * How `prepare` froze the split.
 *
 * `grouped` is the one that changes how the numbers should be read: when several images
 * share a group, the effective sample size is `groups`, but the intervals are computed on
 * `units`. That gap is disclosed, not silently corrected — cluster-robust intervals are a
 * v2 problem, and a half-done version inside the derivation would be worse than a caveat.
 */
export interface SplitFreeze {
  group_by: string | null
  seed: number
  heldout_fraction: number
  groups: number
  units: number
  grouped: boolean
  frozen_at: string
}

export type ScoreProvenance = Record<string, {
  origin: "imported" | "lensguard" | "unknown"
  source: string | null
}>

export interface Report {
  score_provenance?: ScoreProvenance
  artifact_version: number
  derived_at: string
  project: string | null
  /** True only for the curated project assembled by `lensguard demo`. */
  demo: boolean
  run_id?: string
  corpus: {
    total: number
    labelled: number
    calibration: number
    heldout: number
    verdicts: Record<string, number>
    /** Who collected the verdicts. null when nothing is labelled yet. */
    label_provenance: LabelProvenance
    all_labels_blind: boolean
    /** How the split was frozen. null for a ledger that took its split from a CSV. */
    split_freeze: SplitFreeze | null
  }
  leaderboard: LeaderboardEntry[]
  chosen: {
    candidate: string
    threshold: number
    youden_j: number | null
    j_low: number | null
    j_high: number | null
    enforceable: boolean
    caveat: string | null
  } | null
  honesty: {
    selection_effect: string | null
    labels_to_separate: string | null
    majority_baseline: number | null
    no_candidate_beat_chance: boolean
  }
  samples: Sample[]
  holdout_queries: HoldoutQuery[]
}

/**
 * Who collected the verdicts — and therefore what can honestly be claimed about them.
 *
 * `"studio"` means LensGuard ran the session, so `all_labels_blind` is a fact it checked.
 * `"imported"` means the verdicts arrived in a CSV: blindness is the source's claim, not
 * something this tool can verify. The two must never be shown as the same thing.
 */
export type LabelProvenance = "studio" | "imported" | "mixed" | null

/** A candidate's account of itself, declared in lensguard.yaml. */
export interface CandidateExplanation {
  candidate: string
  measures: string
  /** The half that matters. A score shown without its blind spot overstates itself. */
  misses: string
  higher_is_better: boolean
}

export interface Project {
  score_provenance?: ScoreProvenance
  name: string | null
  root: string
  candidates: string[]
  coverage: Record<string, number>
  samples: number
  labelled: number
  splits: Record<string, number>
  verdicts: Record<string, number>
  label_provenance: LabelProvenance
  all_labels_blind: boolean
  description: string
  /** Empty when the project declared no explanations — never a fabricated one. */
  explanations: CandidateExplanation[]
}

/** Carries the server's own explanation rather than a generic status string. */
export class ApiError extends Error {
  // Written out rather than declared as a constructor parameter property: the project
  // builds with `erasableSyntaxOnly`, which forbids syntax that needs more than type
  // stripping to compile.
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = "ApiError"
    this.status = status
  }
}

async function get<T>(path: string): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, { headers: { Accept: "application/json" } })
  } catch {
    // A stopped server is by far the likeliest cause, and it is fixable — so say that
    // rather than surfacing the browser's "Failed to fetch".
    throw new ApiError(
      "Couldn't reach the LensGuard server. Is `lensguard studio` still running?",
      0,
    )
  }

  if (!response.ok) {
    // FastAPI puts the actionable text in `detail`, and ours names the command to run.
    const detail = await response
      .json()
      .then((body) => body?.detail)
      .catch(() => null)
    throw new ApiError(detail || `Request to ${path} failed (${response.status})`, response.status)
  }
  return response.json() as Promise<T>
}

/** One row of the corpus, labelled or not. Independent of any derivation. */
export interface CorpusSample {
  sample_id: string
  split: "calibration" | "heldout"
  image: string
  /** The img2img origin image path, or "" / null when the corpus recorded none. */
  reference: string | null
  /** Provenance the corpus carried — generation model, seed, source, raw rating. */
  metadata: Record<string, string>
  prompt: string | null
  /** null when nobody has judged it — an absence, not a third verdict. */
  verdict: "ACCEPT" | "REJECT" | null
  failure_tag: string | null
  note: string | null
  scores: Record<string, number>
}

export interface FailureTag {
  tag: string
  count: number
  share: number | null
  notes: { sample_id: string; note: string }[]
}

export interface FailureSummary {
  labelled: number
  rejected: number
  accepted: number
  untagged: number
  tags: FailureTag[]
}

/**
 * One sample awaiting a verdict.
 *
 * 🔴 There is no score field, and adding one would break the product rather than the
 * build. The server's queue never joins the scores table — see `store.unlabelled_samples`
 * — so a blind verdict is blind because the number is unreachable, not because this
 * screen chooses not to draw it. `split` is withheld for the same reason.
 */
export interface QueuedSample {
  sample_id: string
  prompt: string | null
  has_reference: boolean
}

/** A reject reason. Author-declared per project in `lensguard.yaml`. */
export interface FailureTagOption {
  value: string
  label: string
  hint: string
}

/** Progress as the ledger sees it — never as this tab remembers it. */
export interface LabelCounts {
  samples: number
  labelled: number
  verdicts: Record<string, number>
}

export interface LabelQueue {
  queue: QueuedSample[]
  /** 'rating' projects carry no reject vocabulary — a rating states no reason. */
  label_type: "verdict" | "rating"
  failure_tags: FailureTagOption[]
  counts: LabelCounts
}

export const getLabelQueue = () => get<LabelQueue>("/api/label/queue")

async function post<T>(path: string, body?: unknown): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError(
      "Couldn't reach the LensGuard server. Is it still running?",
      0,
    )
  }
  if (!response.ok) {
    const detail = await response.json().then((b) => b?.detail).catch(() => null)
    throw new ApiError(detail || `Request to ${path} failed (${response.status})`, response.status)
  }
  return response.json() as Promise<T>
}

/**
 * Commit one verdict. Resolves only once it is on disk.
 *
 * The screen waits for this before rendering the next image — no batching and no save
 * button — so a crash can never cost a verdict that appeared to be recorded.
 */
export const submitLabel = (
  sampleId: string,
  body: { verdict: "accept" | "reject"; failure_tag?: string | null; note?: string },
) => post<LabelCounts>(`/api/labels/${encodeURIComponent(sampleId)}`, body)

/** Retract a verdict. Appends; the ledger keeps what was decided and then undone. */
export const undoLabel = (sampleId: string) =>
  post<LabelCounts>(`/api/labels/${encodeURIComponent(sampleId)}/undo`)

export const getReport = () => get<Report>("/api/report")
export const getProject = () => get<Project>("/api/project")
export const getSamples = () => get<CorpusSample[]>("/api/samples")

/** Attach or replace a human's comment. Empty clears it. */
export async function putNote(sampleId: string, note: string): Promise<void> {
  const response = await fetch(`/api/samples/${encodeURIComponent(sampleId)}/note`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ note }),
  })
  if (!response.ok) {
    const detail = await response.json().then((b) => b?.detail).catch(() => null)
    throw new ApiError(detail || "Couldn't save that comment.", response.status)
  }
}
export const getFailures = () => get<FailureSummary>("/api/failures")

/** Images are addressed by sample id — the client never names a path. */
export const imageUrl = (sampleId: string) => `/api/images/${encodeURIComponent(sampleId)}`
export const referenceUrl = (sampleId: string) =>
  `/api/images/${encodeURIComponent(sampleId)}/reference`

/** Everything the image hover card shows, normalised from either sample shape. */
export interface SampleDetails {
  prompt: string | null
  split: "calibration" | "heldout"
  verdict: "ACCEPT" | "REJECT" | null
  failureTag: string | null
  note: string | null
  /** True when an img2img origin image exists to show beside the generated one. */
  hasReference: boolean
  /** Provenance the corpus carried — generation model, seed, source, raw rating. */
  metadata: Record<string, string>
  /** One per candidate that scored it. `passed` is null unless a bake-off has run. */
  scores: { candidate: string; value: number; passed: boolean | null }[]
}

/** True for a non-empty reference path; "" and null are the same absence. */
const hasRef = (reference: string | null) => Boolean(reference)

/** From the ledger-shaped row the Dataset and Failure screens hold. */
export function corpusSampleDetails(s: CorpusSample): SampleDetails {
  return {
    prompt: s.prompt,
    split: s.split,
    verdict: s.verdict,
    failureTag: s.failure_tag,
    note: s.note,
    hasReference: hasRef(s.reference),
    metadata: s.metadata,
    scores: Object.entries(s.scores)
      .map(([candidate, value]) => ({ candidate, value, passed: null }))
      .sort((a, b) => a.candidate.localeCompare(b.candidate)),
  }
}

/** From the report-shaped sample, which carries per-candidate gate decisions too. */
export function reportSampleDetails(s: Sample): SampleDetails {
  const scores = Object.keys(s)
    .filter((k) => k.endsWith("_score"))
    .map((k) => ({
      candidate: k.slice(0, -"_score".length),
      value: s[k] as number,
      // The frozen gate's decision, computed server-side. null = never scored it.
      passed: s.gate?.[k.slice(0, -"_score".length)] ?? null,
    }))
    .filter((x) => typeof x.value === "number")
    .sort((a, b) => a.candidate.localeCompare(b.candidate))
  return {
    prompt: s.prompt,
    split: s.split,
    verdict: s.verdict,
    failureTag: s.failure_tag,
    note: s.note,
    hasReference: hasRef(s.reference),
    metadata: s.metadata,
    scores,
  }
}

/** `clip_score` → number | null, without leaking the key convention into components. */
export function scoreOf(sample: Sample, candidate: string): number | null {
  const value = sample[`${candidate}_score`]
  return typeof value === "number" ? value : null
}
