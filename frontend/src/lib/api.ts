// Product-level calls over the six Gradio endpoints. Components call these, never
// @gradio/client directly. owner_session_id is injected here — never threaded through props.

import { getClient, handle_file } from "@/lib/client"
import { getSessionId } from "@/lib/session"
import { EDIT_MODE, type GenerateMode } from "@/lib/constants"

export interface GalleryItem {
  url: string
  caption: string
}

// A Gradio file output is a FileData ({ url, path, ... }); a gallery cell that was fed a
// plain URL string can also come back as the string itself. Handle both.
function fileUrl(f: unknown): string | null {
  if (typeof f === "string") return f
  if (f && typeof f === "object" && "url" in f && typeof (f as { url: unknown }).url === "string") {
    return (f as { url: string }).url
  }
  return null
}

function galleryItems(value: unknown): GalleryItem[] {
  if (!Array.isArray(value)) return []
  const out: GalleryItem[] = []
  for (const item of value) {
    let file: unknown
    let caption = ""
    if (Array.isArray(item)) {
      file = item[0]
      caption = String(item[1] ?? "")
    } else if (item && typeof item === "object") {
      file = (item as { image?: unknown }).image ?? item
      caption = String((item as { caption?: unknown }).caption ?? "")
    }
    const url = fileUrl(file)
    if (url) out.push({ url, caption })
  }
  return out
}

async function readEndpoint(api: string): Promise<unknown[]> {
  const client = await getClient()
  const result = await client.predict(api, [])
  return (result.data as unknown[]) ?? []
}

export async function getProvenance(): Promise<string> {
  const data = await readEndpoint("/provenance")
  return String(data[0] ?? "")
}

export async function getDataset(): Promise<GalleryItem[]> {
  const data = await readEndpoint("/dataset")
  return galleryItems(data[0])
}

export async function getProduced(): Promise<GalleryItem[]> {
  const data = await readEndpoint("/produced")
  return galleryItems(data[0])
}

export async function getBrief(): Promise<string> {
  const data = await readEndpoint("/brief")
  return String(data[0] ?? "")
}

export interface FailureBrief {
  /** Live rejection counts per failure mode. Empty if the markdown could not be parsed. */
  counts: { failure_vector: string; count: number }[]
  /** The plain-English request to whoever produces the training images. */
  brief: string
  /** The original markdown, rendered verbatim when parsing fails. */
  raw: string
}

/** Recover structure from the brief's markdown.
 *
 * ⚠️ This parses a **presentation layer** — `/brief` returns rendered markdown, not data,
 * because the backend has no endpoint that serves failure rows. That inverts the usual
 * layering and it is fragile by construction: change the table's format on the backend and
 * this silently stops matching.
 *
 * So it fails *visibly*. An unparseable brief yields empty `counts`, and the caller falls
 * back to rendering `raw` — the reader still sees every number, just without the table. The
 * real fix is an endpoint that returns the rows; until then this is the honest shape of the
 * compromise, written down rather than hidden.
 */
export function parseBrief(markdown: string): FailureBrief {
  const counts: { failure_vector: string; count: number }[] = []
  for (const line of markdown.split("\n")) {
    // `| NAME | 12 |` — skipping the header row and the `| --- |` separator.
    const match = /^\|\s*([A-Z_]+)\s*\|\s*(\d+)\s*\|$/.exec(line.trim())
    if (match) counts.push({ failure_vector: match[1], count: Number(match[2]) })
  }
  const fenced = /```\s*([\s\S]*?)```/.exec(markdown)
  return { counts, brief: (fenced?.[1] ?? "").trim(), raw: markdown }
}

// --- generate: a @spaces.GPU call, so it may queue. Surface real status, never a fake bar.

// ZeroGPU rejects a call at admission when the visitor is out of quota. The message is the
// ONLY place a real remaining-quota number is exposed (there is no read API), so we parse it.
// Example: "You have exceeded your ZeroGPU quota (90s requested vs. 0s left). Try again in 0:00:00."
export interface ParsedQuota {
  requestedSec?: number
  remainingSec?: number
  retrySec?: number
}

export class QuotaError extends Error {
  quota: ParsedQuota
  constructor(message: string, quota: ParsedQuota) {
    super(message)
    this.name = "QuotaError"
    this.quota = quota
  }
}

export function parseQuotaError(message: string): ParsedQuota | null {
  if (!/quota/i.test(message)) return null
  const requested = message.match(/(\d+)\s*s requested/)
  const left = message.match(/(\d+)\s*s left/)
  const retry = message.match(/(\d+):(\d{2}):(\d{2})/)
  return {
    requestedSec: requested ? Number(requested[1]) : undefined,
    remainingSec: left ? Number(left[1]) : undefined,
    retrySec: retry ? Number(retry[1]) * 3600 + Number(retry[2]) * 60 + Number(retry[3]) : undefined,
  }
}

// Gradio delivers an error as a string, a ValidationError[], OR (in the browser submit path)
// a plain object whose text lives on .message/.error/.output — dig it out so the UI never shows
// "[object Object]". JSON-stringify is the last resort, still readable.
function errorMessage(value: unknown): string {
  if (value == null) return ""
  if (value instanceof Error) return value.message
  if (typeof value === "string") return value
  if (Array.isArray(value)) return value.map(errorMessage).filter(Boolean).join(" ")
  if (typeof value === "object") {
    const o = value as Record<string, unknown>
    for (const key of ["message", "error", "detail", "output"]) {
      if (typeof o[key] === "string" && o[key]) return o[key] as string
      if (o[key] && typeof o[key] === "object") {
        const nested = errorMessage(o[key])
        if (nested) return nested
      }
    }
    try {
      const json = JSON.stringify(value)
      if (json && json !== "{}") return json
    } catch {
      /* unserialisable — fall through */
    }
  }
  return String(value)
}

// A quota rejection becomes a QuotaError (carrying the parsed numbers); anything else stays an Error.
function normalizeError(value: unknown): Error {
  const message = errorMessage(value) || "The generation failed on the Space."
  const quota = parseQuotaError(message)
  return quota ? new QuotaError(message, quota) : value instanceof Error ? value : new Error(message)
}

export interface GenerateStatus {
  stage: "connecting" | "queued" | "running" | "complete" | "error"
  position?: number
  eta?: number
  message?: string
}

/** Measured scores for one asset. A metric absent from this map was NOT measured — which
 *  is different from scoring zero, and stays different all the way to the screen. */
export type Scores = Partial<Record<"clip" | "dino" | "lpips", number>>

export interface GenerateResult {
  assetUrl: string | null
  comparisonUrl: string | null
  version: string
  assetId: string
  scores: Scores
}

export interface GenerateArgs {
  prompt: string
  referenceUrl: string | null
  mode: GenerateMode
  seed: number
}

export async function generate(
  args: GenerateArgs,
  onStatus?: (status: GenerateStatus) => void,
): Promise<GenerateResult> {
  onStatus?.({ stage: "connecting" })
  const client = await getClient()

  // Only edit mode uses the reference; from-scratch ignores it server-side. Rebuilt per call
  // because handle_file() produces a one-shot upload command that can't be replayed.
  const inputs = () => [
    args.prompt,
    args.mode === EDIT_MODE && args.referenceUrl ? handle_file(args.referenceUrl) : null,
    args.mode,
    getSessionId(),
    args.seed,
  ]

  // Phase 1 — submit(), for the live queue/eta narration. Best-effort: on a ZeroGPU admission
  // rejection it either yields an EMPTY stream (node) or rejects with an opaque object (browser),
  // so we record whether it emitted anything at all rather than trusting it for the error.
  let payload: unknown[] | null = null
  let sawEvent = false
  let submitError: unknown = null
  try {
    const job = client.submit("/generate", inputs())
    for await (const msg of job) {
      sawEvent = true
      if (msg.type === "status") {
        if (msg.stage === "error") {
          throw normalizeError(msg.message)
        } else if (msg.stage === "pending" && typeof msg.position === "number" && msg.position > 0) {
          onStatus?.({ stage: "queued", position: msg.position, eta: msg.eta })
        } else {
          onStatus?.({ stage: "running", eta: msg.eta })
        }
      } else if (msg.type === "data") {
        payload = (msg.data as unknown[]) ?? []
      }
    }
  } catch (err) {
    submitError = err
    console.error("[generate] submit failed:", err)
  }

  // Phase 2 — retry through predict() ONLY when the stream was completely silent. That silence is
  // the proven signature of an admission rejection, where no GPU ran and a retry costs nothing.
  // If the job emitted anything it may already have executed, and re-running would charge the
  // visitor a second time for one click — against a quota measured in a handful of calls a day.
  if (payload === null && !sawEvent) {
    try {
      const result = await client.predict("/generate", inputs())
      payload = (result.data as unknown[]) ?? []
    } catch (err) {
      const e = normalizeError(err)
      onStatus?.({ stage: "error", message: e.message })
      throw e
    }
  }

  // Events but no result: a real failure mid-run. Surface it instead of silently re-running.
  if (payload === null) {
    const e = normalizeError(submitError ?? "The generation produced no result.")
    onStatus?.({ stage: "error", message: e.message })
    throw e
  }

  const assetUrl = fileUrl(payload[0])
  const comparisonUrl = fileUrl(payload[1])
  const version = String(payload[2] ?? "")

  // A resolved-but-empty payload is a failure, not a result — never let the UI render an empty
  // "Model version used: —" card.
  if (!assetUrl && !comparisonUrl && !version) {
    onStatus?.({ stage: "error" })
    throw new Error(
      "The Space returned no image. Your ZeroGPU quota may be exhausted — it resets 24 hours after your first use.",
    )
  }

  onStatus?.({ stage: "complete" })
  return {
    assetUrl,
    comparisonUrl,
    version,
    assetId: String(payload[3] ?? ""),
    // Only finite numbers survive. A metric the backend could not measure arrives absent
    // or null, and must stay absent — rendering it as 0 would claim we measured something
    // terrible when in fact we measured nothing.
    scores: Object.fromEntries(
      Object.entries((payload[4] ?? {}) as Record<string, unknown>).filter(
        ([, v]) => typeof v === "number" && Number.isFinite(v),
      ),
    ) as Scores,
  }
}

// --- the calibration report (public) ------------------------------------------------
// How the thresholds were derived, and why they are not enforced. Read from the frozen
// artifact, never recomputed — a page that re-derives what it displays can drift from
// what was actually shipped.

/** A proportion with the uncertainty attached. At n=5 the interval is the honest part. */
export interface Rate {
  estimate: number | null
  ci_low: number
  ci_high: number
  successes: number
  n: number
}

export interface SplitResult {
  n: number
  agreement: Rate
  sensitivity: Rate
  specificity: Rate
  youden_j: number | null
  majority_baseline_agreement: number | null
  false_accepts: string[]
  false_rejects: string[]
  samples: {
    sample_id: string
    mode: string
    human: "ACCEPT" | "REJECT"
    gate_passed: boolean
    agrees: boolean
    clip_score: number
    dino_score: number
    lpips_score: number | null
  }[]
}

export interface CalibrationReport {
  version: string
  created_at: string
  criterion: string
  promoted: boolean
  promotion_rule: string
  decision: string
  thresholds: Record<string, number>
  gated_metrics: string[]
  reported_metrics: string[]
  lpips_note: string
  calibration: SplitResult
  heldout: SplitResult
  limitations: string[]
}

/** The frozen artifact, or null if no derivation has been run. */
export async function getCalibrationReport(): Promise<CalibrationReport | null> {
  const data = await readEndpoint("/calibration_report")
  const report = data[0] as CalibrationReport | Record<string, never> | null
  return report && "thresholds" in report ? (report as CalibrationReport) : null
}

/** One labelled corpus sample: only facts that were RECORDED, never anything derived.
 *
 *  The gate outcome and whether it agreed with the human live in the frozen artifact and
 *  are joined on `sample_id`. That split is deliberate — it is why the gallery could be
 *  added without re-running the derivation. */
export interface CorpusSample {
  sample_id: string
  mode: string
  prompt: string
  split: "CALIBRATION" | "HELDOUT"
  verdict: "ACCEPT" | "REJECT"
  /** Empty for an ACCEPT: an accepted failure is a contradiction the backend rejects. */
  failure_vector: string
  image_url: string
}

/** The labelled corpus, as browsable evidence behind the thresholds.
 *
 *  Public and read-only. Blindness protected the *labelling*, which is finished and frozen;
 *  showing the corpus afterwards is how the threshold's provenance becomes checkable
 *  instead of asserted. */
export async function getCalibrationCorpus(): Promise<CorpusSample[]> {
  const data = await readEndpoint("/calibration_corpus")
  const rows = (Array.isArray(data[0]) ? data[0] : data) as CorpusSample[]
  return rows.filter((r) => r.image_url)
}

// --- produced assets, with whatever provenance we can honestly attach -----------------

/** One produced asset and everything the ledger knows about it.
 *
 *  Served whole by the backend's `/produced_provenance`, joined in SQL. This replaced a
 *  three-endpoint join done in the browser, which could only see what those three endpoints
 *  happened to expose — and so rendered dashes over scores, verdicts and notes that existed
 *  in BigQuery the entire time.
 *
 *  `null` still means **not knowable**, and is rendered as such — never as a zero, a false,
 *  or a blank that reads like an answer. */
export interface AssetProvenance {
  asset_id: string
  image_url: string
  prompt: string
  model_version: string
  created_at: string
  /** "edit" or "scratch" — derived from whether a reference photo was used. */
  mode: string
  denoise_strength: number | null
  clip_score: number | null
  dino_score: number | null
  lpips_score: number | null
  /** Where the score came from: scored in the GPU borrow, or offline into the corpus. */
  score_source: "live_generation" | "calibration_corpus" | null
  /** Set if this asset is also part of the frozen calibration corpus. */
  calibration_split: string
  /** What the MACHINE decided. NULL on every row — the gate is derived, not enforced. */
  gate_passed: boolean | null
  /** A LIVE verdict: someone judging an asset the product served them. Null if none. */
  verdict: "ACCEPT" | "REJECT" | null
  failure_vector: string
  /** The free-text reason. The most actionable thing in the whole row. */
  note: string
  /** Were the scores hidden when this verdict was given? Only blind ones are evidence. */
  scores_were_blind: boolean | null
  judged_at: string
  /** A BLIND calibration label on the same image — the owner judging the frozen corpus with
   *  scores hidden, to derive the thresholds. Deliberately separate from `verdict`: same
   *  image, different protocol and population. Merging them would misrepresent both. */
  calibration_verdict: "ACCEPT" | "REJECT" | null
  calibration_failure_vector: string
  calibration_note: string
}

/** Every asset with its scores, its human verdict, and the note that came with it. */
export async function getAssetProvenance(): Promise<AssetProvenance[]> {
  const data = await readEndpoint("/produced_provenance")
  const rows = (Array.isArray(data[0]) ? data[0] : data) as AssetProvenance[]
  return rows.filter((r) => r.image_url)
}

// --- calibration corpus (owner-only, dev build) -------------------------------------
// The corpus the gate's thresholds are derived from. These are operator endpoints, not
// product ones, and the /calibrate route that uses them is stripped from the deployed
// bundle — unvetted labels would move the bar the whole product rests on.

export interface CalibrationSample {
  sample_id: string
  mode: string
  prompt: string
  image_url: string
  /** The photo this was edited FROM. Empty for from-scratch: it began at noise. */
  source_url: string
}

/** Unlabelled samples. **Carries no scores** — the backend omits them at the SQL level,
 *  because a labeller who sees what the machine thought is no longer judging independently. */
export async function getCalibrationQueue(): Promise<CalibrationSample[]> {
  const data = await readEndpoint("/calibration_queue")
  return (Array.isArray(data[0]) ? data[0] : data) as CalibrationSample[]
}

export async function submitCalibrationLabel(args: {
  sampleId: string
  verdict: "ACCEPT" | "REJECT"
  failureVector?: string
  note?: string
}): Promise<string> {
  const client = await getClient()
  const result = await client.predict("/calibration_label", [
    args.sampleId,
    args.verdict,
    args.failureVector ?? "",
    args.note ?? "",
  ])
  return String((result.data as unknown[])[0] ?? "")
}

export interface RejectArgs {
  assetId: string
  vector: string
  note: string
  version: string
}

export async function reject(args: RejectArgs): Promise<string> {
  const client = await getClient()
  const result = await client.predict("/reject", [
    args.assetId,
    args.vector,
    args.note,
    getSessionId(),
    args.version,
  ])
  return String((result.data as unknown[])[0] ?? "")
}

export interface VerdictArgs {
  assetId: string
  verdict: "ACCEPT" | "REJECT"
  failureVector?: string
  note?: string
  /** Were the scores hidden when this was decided? See below — do not pass true casually. */
  scoresWereBlind: boolean
}

/** Record a human verdict on a generated asset.
 *
 *  🔴 `scoresWereBlind` describes what the visitor could actually see at the moment they
 *  decided, and it is not a formality. A verdict given with `DINO 0.94` on screen is
 *  anchored to the machine's opinion; a threshold later fitted to anchored labels is
 *  circular and would look rigorous while meaning nothing. Only blind verdicts are eligible
 *  as evidence for a future derivation, so this must report reality, never intent.
 */
export async function submitVerdict(args: VerdictArgs): Promise<string> {
  const client = await getClient()
  const result = await client.predict("/submit_verdict", [
    args.assetId,
    args.verdict,
    args.failureVector ?? "",
    args.note ?? "",
    getSessionId(),
    args.scoresWereBlind,
  ])
  return String((result.data as unknown[])[0] ?? "")
}
