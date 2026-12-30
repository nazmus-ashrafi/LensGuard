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
  fitted: { fpr: number | null; tpr: number | null; threshold: number }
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
  model_snapshot?: string | null
  rating_rule?: string
  judge?: {
    /** Everything the model read. `{{prompt}}` stands for the description of each image. */
    full_prompt: string
    images: string[]
    digest: string
    ollama_version: string
    options: { temperature: number }
  }
  candidate: string
  threshold: number | null
  applicable: boolean
  /** Why this candidate was not measured. Never null when `applicable` is false. */
  skipped_reason: string | null
  coverage: number
  total: number
  calibration: Performance
  heldout: Performance
  /** null for a skipped candidate. */
  roc: Roc | null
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
  /** What each candidate's frozen threshold decided. null = it never scored this sample. */
  gate: Record<string, boolean | null>
  ratings?: Record<string, number>
  /** `<candidate>_score` keys, absent when that candidate did not score this sample. */
  [key: string]: unknown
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
  /** "supplied": read from a file the project froze at prepare. */
  origin: "imported" | "lensguard" | "supplied" | "unknown"
  source: string | null
}>

export interface Deployment {
  directions: Record<string, boolean>
  selected: string | null
  error: string | null
}

export interface MeasurementMethods {
  versions: { python: string; numpy: string; scipy: string; "scikit-learn": string }
  calibration: string
  threshold: string
  validation: string
  intervals: string
  selection: string
}

export interface Report {
  methods?: MeasurementMethods
  lensguard_version?: string
  deployment?: Deployment
  score_provenance?: ScoreProvenance
  artifact_version: number
  /** How the J intervals were computed. Absent from reports frozen before it was recorded. */
  interval_method?: string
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
    /** "random" when `prepare` drew the labelling order. Absent from reports frozen earlier. */
    label_order?: "random" | null
    /** The acceptance criterion from lensguard.yaml. Absent from results of LensGuard 0.1.0. */
    criterion?: string | null
    /** How the split was frozen. null for a ledger that took its split from a CSV. */
    split_freeze: SplitFreeze | null
  }
  /** Every candidate, in the project's order. LensGuard ranks none and selects none. */
  leaderboard: LeaderboardEntry[]
  honesty: {
    no_candidate_beat_chance: boolean
  }
  samples: Sample[]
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
  screen: "label" | "report"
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

async function getResponse(path: string, accept: string): Promise<Response> {
  let response: Response
  try {
    response = await fetch(path, { headers: { Accept: accept } })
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
  return response
}

async function get<T>(path: string): Promise<T> {
  const response = await getResponse(path, "application/json")
  return response.json() as Promise<T>
}

export async function downloadFigure(options: {
  run_id: string
  candidate: string
  chart: string
  split: string
  style: string
  format: string
  dark: string
}) {
  const mime = options.format === "pdf" ? "application/pdf" : "image/svg+xml"
  const response = await getResponse(`/api/figure?${new URLSearchParams(options)}`, mime)
  const file = await response.blob()
  if (!file.type.startsWith(mime)) throw new Error("Studio returned an unexpected file type.")
  const url = URL.createObjectURL(file)
  const link = document.createElement("a")
  const split = options.chart === "matrix" ? `-${options.split}` : ""
  link.href = url
  link.download = `lensguard-${options.candidate}-${options.chart}${split}-${options.style}.${options.format}`
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/** Only the selected image carries judgement context. */
export interface QueuedSample {
  sample_id: string
  prompt: string | null
  has_reference: boolean
}

/** Progress as the ledger sees it — never as this tab remembers it. */
export interface LabelCounts {
  samples: number
  labelled: number
  verdicts: Record<string, number>
}

export type Verdict = "accept" | "reject"

export interface LabelQueue {
  /** `filename` is null until verdicts are locked, because a name can reveal the model. */
  images: { sample_id: string; filename: string | null; thumbnail_url: string; verdict: Verdict | null }[]
  criterion?: string | null
  index: number
  page_size: number
  sample: QueuedSample | null
  counts: LabelCounts
  locked: boolean
  lock_reason: string | null
  /** null for a project without a drawn order, whose queue follows the file names. */
  label_order: "random" | null
}

export const getLabelQueue = (index?: number) =>
  get<LabelQueue>("/api/label/queue" + (index === undefined ? "" : `?index=${index}`))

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
  body: { verdict: Verdict },
) => post<LabelQueue>(`/api/labels/${encodeURIComponent(sampleId)}`, body)

export const exportGate = (runId: string, candidate: string) =>
  post<Deployment>("/api/gate", { run_id: runId, candidate })

export async function getReport(): Promise<Report | null> {
  try {
    return await get<Report>("/api/report")
  } catch (error) {
    // The project has loaded, but a first bake-off may still be pending.
    if (error instanceof ApiError && error.status === 404) return null
    throw error
  }
}

export const getProject = () => get<Project>("/api/project")

/** Images are addressed by sample id — the client never names a path. */
export const imageUrl = (sampleId: string) => `/api/images/${encodeURIComponent(sampleId)}`
export const referenceUrl = (sampleId: string) =>
  `/api/images/${encodeURIComponent(sampleId)}/reference`

/** Details from the frozen report for the image hover card. */
export interface SampleDetails {
  prompt: string | null
  split: "calibration" | "heldout"
  verdict: "ACCEPT" | "REJECT" | null
  /** True when an img2img origin image exists to show beside the output. */
  hasReference: boolean
  /** Provenance the corpus carried — generation model, seed, source, raw rating. */
  metadata: Record<string, string>
  /** One per candidate that scored it. `passed` is null unless a bake-off has run. */
  scores: { candidate: string; value: number; rating?: number; passed: boolean | null }[]
}

/** From the report-shaped sample, which carries per-candidate gate decisions too. */
export function reportSampleDetails(s: Sample): SampleDetails {
  const scores = Object.keys(s)
    .filter((k) => k.endsWith("_score"))
    .map((k) => ({
      candidate: k.slice(0, -"_score".length),
      value: s[k] as number,
      rating: s.ratings?.[k.slice(0, -"_score".length)],
      // The frozen gate's decision, computed server-side. null = never scored it.
      passed: s.gate?.[k.slice(0, -"_score".length)] ?? null,
    }))
    .filter((x) => typeof x.value === "number")
    .sort((a, b) => a.candidate.localeCompare(b.candidate))
  return {
    prompt: s.prompt,
    split: s.split,
    verdict: s.verdict,
    hasReference: Boolean(s.reference),
    metadata: s.metadata,
    scores,
  }
}

/** `clip_score` → number | null, without leaking the key convention into components. */
export function scoreOf(sample: Sample, candidate: string): number | null {
  const value = sample[`${candidate}_score`]
  return typeof value === "number" ? value : null
}
