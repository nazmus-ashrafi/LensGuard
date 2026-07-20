import { useState } from "react"
import type { AssetProvenance, CalibrationReport } from "@/lib/api"
import { FAILURE_VECTORS } from "@/lib/constants"
import { PaginationControls } from "@/components/PaginationControls"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

/**
 * Every produced asset, read from the ledger.
 *
 * This table once rendered dashes over data that existed — scores, verdicts and notes sat in
 * BigQuery while the browser joined three endpoints that could not reach them, and the UI
 * said "never judged" over an image the owner had rejected by hand. It now reads
 * `/produced_provenance`, which does the join in SQL.
 *
 * **A blank cell means nobody has judged that asset**, which is a fact about the world rather
 * than a gap in the plumbing. The distinction is the whole reason this page exists.
 */

const PAGE_SIZE = 10

const TAG_LABEL = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[0]]))

/** A thumbnail that shows the real image on hover.
 *
 *  There is no thumbnail pipeline — GCS serves the original — so the 44px cell downloads the
 *  full PNG. `loading="lazy"` keeps that off the critical path, and it makes the hover preview
 *  free: the bytes are already here. */
function Thumb({ src, alt }: { src: string; alt: string }) {
  return (
    <HoverCard openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <img
          src={src}
          alt={alt}
          loading="lazy"
          className="h-11 w-11 cursor-zoom-in rounded border border-border object-cover"
        />
      </HoverCardTrigger>
      {/* Left, because the thumbnail is the first column — opening right covers the row's own
          data, which is exactly what the reader is comparing the image against. */}
      <HoverCardContent side="left" align="center" className="w-80 p-1">
        <img src={src} alt={alt} className="w-full rounded-sm object-contain" />
      </HoverCardContent>
    </HoverCard>
  )
}

function Unknown({ children = "—" }: { children?: string }) {
  return <span className="text-muted-foreground">{children}</span>
}

/** A column header that explains itself on hover.
 *
 *  Several of these columns mean something non-obvious — "would have" is a hypothesis about
 *  an unenforced gate, and a score's provenance changes what it can be used for. A header
 *  that needs a paragraph elsewhere to be read correctly is a header that will be misread. */
function Column({
  label,
  help,
  className,
}: {
  label: string
  help: string
  className?: string
}) {
  return (
    <TableHead className={className}>
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="cursor-help underline decoration-dotted underline-offset-4">
            {label}
          </span>
        </TooltipTrigger>
        <TooltipContent className="max-w-xs text-left text-xs font-normal leading-relaxed">
          {help}
        </TooltipContent>
      </Tooltip>
    </TableHead>
  )
}

/** What the gate WOULD have said, had it been enforced.
 *
 *  Computed here rather than read, because there is nothing to read: `assets.gate_passed` is
 *  NULL on every row by design — the gate is derived but not promoted, so it has never
 *  actually decided anything. This applies the derived thresholds to the recorded scores to
 *  answer a hypothetical, which is why every label around it says "would have". Presenting it
 *  as a verdict would claim the gate ran. */
function wouldHavePassed(
  row: AssetProvenance,
  report: CalibrationReport | null,
): boolean | null {
  if (!report) return null
  const gated = (report.gated_metrics ?? []) as ("clip" | "dino")[]
  const scores: Record<string, number | null> = {
    clip: row.clip_score,
    dino: row.dino_score,
  }
  // An unmeasured metric is not a pass. Same rule the backend gate enforces.
  if (gated.some((m) => typeof scores[m] !== "number")) return null
  return gated.every((m) => (scores[m] as number) >= report.thresholds[m])
}

export function AssetTable({
  rows,
  report,
}: {
  rows: AssetProvenance[]
  report: CalibrationReport | null
}) {
  const [page, setPage] = useState(1)

  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE))
  const current = Math.min(page, pageCount)
  const start = (current - 1) * PAGE_SIZE
  const visible = rows.slice(start, start + PAGE_SIZE)

  const live = rows.filter((r) => r.verdict !== null).length
  const blind = rows.filter((r) => r.verdict === null && r.calibration_verdict !== null).length
  const noted = rows.filter((r) => r.note || r.calibration_note).length

  return (
    <div className="space-y-3">
      {/* table-fixed makes the column widths binding — under auto layout a long note simply
          stretches its column and squeezes the rest. min-w keeps the columns legible and lets
          the container scroll instead of crushing them on a narrow screen. */}
      <div className="overflow-x-auto">
        <Table className="w-full min-w-[1150px] table-fixed">
          <TableHeader>
            <TableRow>
              <TableHead className="w-[64px]">Image</TableHead>
              <Column
                label="Prompt"
                className="w-[280px]"
                help="What was asked for, plus how it was made: edit (from a reference photo) or scratch (from pure noise), the model version, and the date. 'corpus' marks an image that is also part of the frozen calibration set the thresholds were fitted to."
              />
              <Column
                label="Human verdict"
                className="w-[300px]"
                help="What a person decided about this image, with the failure tag and any note they wrote. Two kinds appear here and they are never merged: a live verdict from someone judging a served asset, and a 'blind · calibration' label from the owner judging the frozen corpus with the scores hidden. 'not blind' marks a verdict given while the scores were already visible — fine as product feedback, but anchored to the machine's opinion and so not usable as evidence for a future threshold."
              />
              <Column
                label="CLIP"
                className="w-[92px] text-right"
                help="Does the image match the prompt? Higher is better. Blind to identity — a beautiful photo of the wrong duck scores well here."
              />
              <Column
                label="DINO"
                className="w-[110px] text-right"
                help="Is it still the same product? Higher is better. Blind to the prompt — the right duck in completely the wrong scene scores well here. 'scored live' means measured inside the GPU call that made the image; 'scored offline' means measured later, when it was registered into the calibration corpus."
              />
              <Column
                label="Gate would have"
                className="w-[150px]"
                help="A hypothesis, not a record: the derived thresholds applied to these scores. The gate never actually ran on this image. 'disagreed' marks the cases where it would have differed from the person — the honest measure of whether a threshold could replace a judgement."
              />
              <Column
                label="Enforcement"
                className="w-[150px]"
                help="Whether an automated decision was ever acted on. It reads 'none' on every row, because the gate failed its held-out validation (Youden's J = -0.052, no better than chance on unseen data) and was deliberately not promoted. Nothing here has been blocked by a machine."
              />
            </TableRow>
          </TableHeader>
          <TableBody>
            {visible.map((r) => (
              <TableRow key={r.asset_id}>
                <TableCell>
                  <Thumb src={r.image_url} alt={r.prompt || "generated asset"} />
                </TableCell>

                <TableCell className="w-[280px] max-w-[280px] align-top">
                  <div className="line-clamp-2 whitespace-normal break-words text-sm" title={r.prompt}>
                    {r.prompt || <Unknown />}
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
                    <span className="rounded bg-muted px-1.5 py-0.5">{r.mode}</span>
                    {r.calibration_split && (
                      <span className="rounded bg-muted px-1.5 py-0.5">
                        corpus · {r.calibration_split === "HELDOUT" ? "held-out" : "calibration"}
                      </span>
                    )}
                    {r.model_version && <span>{r.model_version}</span>}
                    {r.created_at && <span>{r.created_at.slice(0, 10)}</span>}
                  </div>
                </TableCell>

                {/* Fixed width + break-words: the table is auto-layout, so an unconstrained
                    long note stretches this column and squeezes every other one. */}
                <TableCell className="w-[300px] max-w-[300px] align-top">
                  {r.verdict === null ? (
                    // No live verdict — but 27 of these were judged BLIND during calibration,
                    // and showing "not judged" over a real human judgement was the bug this
                    // column already had once. Different protocol, so it is labelled, not
                    // merged into the live verdict above.
                    r.calibration_verdict ? (
                      <div className="space-y-1">
                        <div className="flex flex-wrap items-center gap-1">
                          <span
                            className={
                              r.calibration_verdict === "ACCEPT"
                                ? "rounded bg-emerald-500/15 px-1.5 py-0.5 text-xs font-medium text-emerald-600 dark:text-emerald-400"
                                : "rounded bg-destructive/15 px-1.5 py-0.5 text-xs font-medium text-destructive"
                            }
                          >
                            {r.calibration_verdict === "ACCEPT" ? "accepted" : "rejected"}
                          </span>
                          {r.calibration_failure_vector && (
                            <span className="rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
                              {TAG_LABEL.get(r.calibration_failure_vector) ?? r.calibration_failure_vector}
                            </span>
                          )}
                          <span
                            className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[11px] text-sky-600 dark:text-sky-400"
                            title="Judged blind during calibration: the scores were hidden, so this verdict is usable as evidence for a threshold."
                          >
                            blind · calibration
                          </span>
                        </div>
                        {r.calibration_note && (
                          <p className="whitespace-normal break-words text-[11px] italic leading-relaxed text-muted-foreground">
                            “{r.calibration_note}”
                          </p>
                        )}
                      </div>
                    ) : (
                      <Unknown>not judged yet</Unknown>
                    )
                  ) : (
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-1">
                        <span
                          className={
                            r.verdict === "ACCEPT"
                              ? "rounded bg-emerald-500/15 px-1.5 py-0.5 text-xs font-medium text-emerald-600 dark:text-emerald-400"
                              : "rounded bg-destructive/15 px-1.5 py-0.5 text-xs font-medium text-destructive"
                          }
                        >
                          {r.verdict === "ACCEPT" ? "accepted" : "rejected"}
                        </span>
                        {r.failure_vector && (
                          <span className="rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
                            {TAG_LABEL.get(r.failure_vector) ?? r.failure_vector}
                          </span>
                        )}
                        {/* An anchored verdict is product feedback but NOT evidence for a
                            future derivation. Saying so here is cheaper than remembering. */}
                        {r.scores_were_blind === false && (
                          <span
                            className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[11px] text-amber-600 dark:text-amber-400"
                            title="The scores were visible when this verdict was given, so it is anchored to the machine's opinion and is not blind evidence."
                          >
                            not blind
                          </span>
                        )}
                      </div>
                      {r.note && (
                        <p className="whitespace-normal break-words text-[11px] italic leading-relaxed text-muted-foreground">
                          “{r.note}”
                        </p>
                      )}
                    </div>
                  )}
                </TableCell>

                <TableCell className="text-right align-top">
                  <div className="font-mono text-xs tabular-nums">
                    {r.clip_score === null ? <Unknown /> : r.clip_score.toFixed(4)}
                  </div>
                </TableCell>
                <TableCell className="text-right align-top">
                  <div className="font-mono text-xs tabular-nums">
                    {r.dino_score === null ? <Unknown /> : r.dino_score.toFixed(4)}
                  </div>
                  {r.score_source && (
                    <div className="text-[10px] text-muted-foreground">
                      {r.score_source === "live_generation" ? "scored live" : "scored offline"}
                    </div>
                  )}
                </TableCell>

                <TableCell className="align-top text-xs">
                  {(() => {
                    const would = wouldHavePassed(r, report)
                    if (would === null) return <Unknown />
                    // Either kind of human judgement can be disagreed with. Ignoring the
                    // calibration label would hide 27 of the comparisons that matter most —
                    // they are the blind ones the thresholds were actually fitted to.
                    const human = r.verdict ?? r.calibration_verdict
                    const agrees = human === null ? null : would === (human === "ACCEPT")
                    return (
                      <>
                        <span className={would ? "text-emerald-600 dark:text-emerald-400" : "text-destructive"}>
                          {would ? "passed" : "failed"}
                        </span>
                        {agrees === false && (
                          <span className="ml-1 text-amber-600 dark:text-amber-400">· disagreed</span>
                        )}
                      </>
                    )
                  })()}
                </TableCell>

                {/* Uniform by construction: the gate is derived but not enforced, so nothing
                    was ever decided automatically. A whole column reading "none" IS the
                    finding, not a placeholder. */}
                <TableCell className="align-top">
                  <span className="rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
                    none — not enforced
                  </span>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>

      <p className="text-xs text-muted-foreground">
        Showing {start + 1}–{Math.min(start + PAGE_SIZE, rows.length)} of {rows.length}.{" "}
        <span className="font-medium text-foreground">{live}</span> were judged live by a
        visitor, <span className="font-medium text-foreground">{blind}</span> were judged blind
        during calibration, <span className="font-medium text-foreground">{noted}</span> carry a
        written note — and <span className="font-medium text-foreground">0</span> were decided by
        the gate, which is derived but not enforced and has never blocked anything.
      </p>

      <PaginationControls current={current} pageCount={pageCount} onChange={setPage} />
    </div>
  )
}
