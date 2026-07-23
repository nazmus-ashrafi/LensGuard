import { Fragment, useMemo, useState } from "react"
import type { CalibrationReport, CorpusSample } from "@/lib/api"
import { FAILURE_VECTORS } from "@/lib/constants"
import { PaginationControls } from "@/components/PaginationControls"
import { Button } from "@/components/ui/button"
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
 * The labelled corpus, browsable as a confusion matrix.
 *
 * Every sample sits in one of four cells: what a human decided, against what the gate would
 * have decided. **Those four cells are not a new claim — they are a decomposition of the
 * sensitivity and specificity reported above**, and a reader can check one against the other
 * on the same screen. 10/11 is the 90.9% sensitivity; 39/58 is the 67.2% specificity.
 *
 * That is also why `gate_passed` is read from the frozen artifact rather than recomputed
 * here. A browser-side recomputation could drift from the numbers it sits beside, and a
 * matrix that contradicts the statistic above it discredits both.
 *
 * **The asymmetry is the finding.** False rejections are 1 and 2; false acceptances are 19
 * and 15. The gate does not block good work — it waves through bad work, which for a quality
 * gate is the worse direction to fail in. Clicking that cell shows you the images.
 */

const PAGE_SIZE = 12

const TAG_LABEL = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[0]]))

type Split = "ALL" | "CALIBRATION" | "HELDOUT"
/** The four cells of the matrix. `null` means no cell is selected — show everything. */
type Cell = { human: "ACCEPT" | "REJECT"; gate: boolean } | null

type Row = CorpusSample & { gate_passed: boolean; agrees: boolean }

/** Plain language, never TP/FP/TN/FN. The jargon hides which direction is dangerous. */
function cellLabel(human: "ACCEPT" | "REJECT", gate: boolean): string {
  if (human === "ACCEPT") return gate ? "Both accepted" : "Gate would have failed it"
  return gate ? "Gate would have passed it" : "Both rejected"
}

function cellHelp(human: "ACCEPT" | "REJECT", gate: boolean): string {
  if (human === "ACCEPT" && gate) return "The human accepted it and the gate agrees. No conflict."
  if (human === "ACCEPT" && !gate)
    return "The gate is stricter than the person: it would have blocked work a human was happy with. Wasteful, but safe."
  if (human === "REJECT" && gate)
    return "The dangerous direction. A human rejected this image and the gate would have shipped it. For a quality gate, failing permissively is the worse failure."
  return "The human rejected it and the gate agrees. No conflict."
}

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
      <HoverCardContent side="left" align="center" className="w-80 p-1">
        <img src={src} alt={alt} className="w-full rounded-sm object-contain" />
      </HoverCardContent>
    </HoverCard>
  )
}

function Column({ label, help, className }: { label: string; help: string; className?: string }) {
  return (
    <TableHead className={className}>
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="cursor-help underline decoration-dotted underline-offset-4">{label}</span>
        </TooltipTrigger>
        <TooltipContent className="max-w-xs text-left text-xs font-normal leading-relaxed">
          {help}
        </TooltipContent>
      </Tooltip>
    </TableHead>
  )
}

export function CorpusGallery({
  samples,
  report,
}: {
  samples: CorpusSample[]
  report: CalibrationReport | null
}) {
  const [split, setSplit] = useState<Split>("ALL")
  const [cell, setCell] = useState<Cell>(null)
  const [page, setPage] = useState(1)

  // Read, never recomputed: the artifact is the authority on what the gate would have said.
  const rows: Row[] = useMemo(() => {
    const derived = new Map<string, { gate_passed: boolean; agrees: boolean }>()
    for (const s of [...(report?.calibration.samples ?? []), ...(report?.heldout.samples ?? [])]) {
      derived.set(s.sample_id, { gate_passed: s.gate_passed, agrees: s.agrees })
    }
    return samples.flatMap((s) => {
      const d = derived.get(s.sample_id)
      return d ? [{ ...s, ...d }] : []
    })
  }, [samples, report])

  const inSplit = useMemo(
    () => (split === "ALL" ? rows : rows.filter((r) => r.split === split)),
    [rows, split],
  )

  const count = (human: "ACCEPT" | "REJECT", gate: boolean) =>
    inSplit.filter((r) => r.verdict === human && r.gate_passed === gate).length

  const selected = useMemo(
    () =>
      cell === null
        ? inSplit
        : inSplit.filter((r) => r.verdict === cell.human && r.gate_passed === cell.gate),
    [inSplit, cell],
  )

  // Default ordering: grouped by outcome, then by split — agreements first, then the two
  // kinds of disagreement, so the dangerous cell is not buried at the bottom.
  const ordered = useMemo(() => {
    if (cell !== null) return selected
    const rank = (r: Row) => {
      const outcome =
        r.verdict === "ACCEPT" && r.gate_passed ? 0
        : r.verdict === "REJECT" && !r.gate_passed ? 1
        : r.verdict === "REJECT" && r.gate_passed ? 2
        : 3
      return outcome * 2 + (r.split === "HELDOUT" ? 1 : 0)
    }
    return [...selected].sort((a, b) => rank(a) - rank(b) || a.sample_id.localeCompare(b.sample_id))
  }, [selected, cell])

  const pageCount = Math.max(1, Math.ceil(ordered.length / PAGE_SIZE))
  const currentPage = Math.min(page, pageCount)
  const start = (currentPage - 1) * PAGE_SIZE
  const visible = ordered.slice(start, start + PAGE_SIZE)

  const groupKey = (r: Row) => `${cellLabel(r.verdict, r.gate_passed)} · ${r.split.toLowerCase()}`

  const reset = (fn: () => void) => () => {
    fn()
    setPage(1) // page 3 of one cell is not page 3 of another
  }

  const MatrixCell = ({ human, gate }: { human: "ACCEPT" | "REJECT"; gate: boolean }) => {
    const n = count(human, gate)
    const active = cell?.human === human && cell?.gate === gate
    const agrees = (human === "ACCEPT") === gate
    return (
      <Tooltip>
        <TooltipTrigger asChild>
          <button
            type="button"
            onClick={reset(() => setCell(active ? null : { human, gate }))}
            className={[
              "flex w-full flex-col items-start gap-0.5 rounded-md border p-3 text-left transition-colors",
              active ? "border-foreground bg-muted" : "border-border hover:bg-muted/50",
              agrees ? "" : "border-amber-500/40",
            ].join(" ")}
          >
            <span className="font-mono text-xl tabular-nums">{n}</span>
            <span className="text-xs font-medium">{cellLabel(human, gate)}</span>
            <span className="text-[11px] text-muted-foreground">
              {agrees ? "agreement" : "disagreement"}
            </span>
          </button>
        </TooltipTrigger>
        <TooltipContent className="max-w-xs text-left text-xs font-normal leading-relaxed">
          {cellHelp(human, gate)}
        </TooltipContent>
      </Tooltip>
    )
  }

  const agree = inSplit.filter((r) => r.agrees).length

  return (
    <section className="space-y-4">
      <div className="space-y-2">
        <h3 className="text-base font-semibold">The corpus these thresholds came from</h3>
        <p className="text-sm text-muted-foreground">
          Every image a human judged, blind, set against what the gate would have decided. The
          four cells below are the same sensitivity and specificity reported above, taken
          apart —{" "}
          <span className="font-medium text-foreground">
            {count("ACCEPT", true)}/{count("ACCEPT", true) + count("ACCEPT", false)}
          </span>{" "}
          is the sensitivity,{" "}
          <span className="font-medium text-foreground">
            {count("REJECT", false)}/{count("REJECT", false) + count("REJECT", true)}
          </span>{" "}
          the specificity. Click a cell to see those images.
        </p>
      </div>

      <div className="flex flex-wrap gap-1">
        {(["ALL", "CALIBRATION", "HELDOUT"] as Split[]).map((s) => (
          <Button
            key={s}
            size="sm"
            variant={split === s ? "default" : "outline"}
            onClick={reset(() => setSplit(s))}
          >
            {s === "ALL" ? "Both splits" : s === "HELDOUT" ? "Held-out" : "Calibration"}
            <span className="ml-1.5 opacity-70">
              {s === "ALL" ? rows.length : rows.filter((r) => r.split === s).length}
            </span>
          </Button>
        ))}
      </div>

      <div className="grid grid-cols-2 gap-2 sm:max-w-2xl">
        <MatrixCell human="ACCEPT" gate={true} />
        <MatrixCell human="ACCEPT" gate={false} />
        <MatrixCell human="REJECT" gate={true} />
        <MatrixCell human="REJECT" gate={false} />
      </div>

      <p className="text-xs text-muted-foreground">
        {agree} of {inSplit.length} agree.{" "}
        <span className="font-medium text-foreground">
          The gate fails almost entirely in one direction:
        </span>{" "}
        it would have blocked {count("ACCEPT", false)} image
        {count("ACCEPT", false) === 1 ? "" : "s"} a human accepted, but waved through{" "}
        {count("REJECT", true)} a human rejected. For a quality gate, passing bad work is the
        worse failure.
        {cell !== null && (
          <>
            {" "}
            <button
              type="button"
              onClick={reset(() => setCell(null))}
              className="underline underline-offset-2"
            >
              Clear cell filter
            </button>
          </>
        )}
      </p>

      <div className="overflow-x-auto">
        <Table className="w-full min-w-[900px] table-fixed">
          <TableHeader>
            <TableRow>
              <TableHead className="w-[64px]">Image</TableHead>
              <Column
                label="Prompt"
                className="w-[300px]"
                help="What was asked for, and how it was made — edit (from a reference photo) or scratch (from pure noise)."
              />
              <Column
                label="Human"
                className="w-[210px]"
                help="Judged blind: the labeller could not see any score when they decided. That is what makes these verdicts usable as the ground truth the thresholds were fitted to."
              />
              <Column
                label="Split"
                className="w-[130px]"
                help="Calibration samples were used to fit the thresholds. Held-out samples were never seen during fitting and were evaluated exactly once — they are the only honest test of whether the thresholds generalise."
              />
              <Column
                label="Gate would have"
                className="w-[190px]"
                help="A hypothesis, not a record: the derived thresholds applied to this image's scores. The gate was never enforced, so it has never actually decided anything."
              />
            </TableRow>
          </TableHeader>
          <TableBody>
            {visible.map((r, i) => {
              // In the default view the rows are grouped; print a header when the group
              // changes so the structure is visible while scrolling.
              const showGroup = cell === null && (i === 0 || groupKey(r) !== groupKey(visible[i - 1]))
              return (
                <Fragment key={r.sample_id}>
                  {showGroup && (
                    <TableRow className="hover:bg-transparent">
                      <TableCell colSpan={5} className="bg-muted/40 py-1.5 text-xs font-medium">
                        {groupKey(r)}
                      </TableCell>
                    </TableRow>
                  )}
                  <TableRow>
                    <TableCell className="align-top">
                      <Thumb src={r.image_url} alt={r.prompt} />
                    </TableCell>
                    <TableCell className="w-[300px] max-w-[300px] align-top">
                      <div className="line-clamp-2 whitespace-normal break-words text-sm" title={r.prompt}>
                        {r.prompt}
                      </div>
                      <span className="mt-0.5 inline-block rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
                        {r.mode}
                      </span>
                    </TableCell>
                    <TableCell className="align-top">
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
                      </div>
                    </TableCell>
                    <TableCell className="align-top text-xs text-muted-foreground">
                      {r.split === "HELDOUT" ? "held-out" : "calibration"}
                    </TableCell>
                    <TableCell className="align-top text-xs">
                      <span className={r.gate_passed ? "text-emerald-600 dark:text-emerald-400" : "text-destructive"}>
                        {r.gate_passed ? "passed" : "failed"}
                      </span>
                      <div
                        className={
                          r.agrees
                            ? "text-[11px] text-muted-foreground"
                            : "text-[11px] font-medium text-amber-600 dark:text-amber-400"
                        }
                      >
                        {r.agrees ? "agrees with the human" : "disagrees with the human"}
                      </div>
                    </TableCell>
                  </TableRow>
                </Fragment>
              )
            })}
          </TableBody>
        </Table>
      </div>

      {ordered.length > 0 && (
        <p className="text-xs text-muted-foreground">
          Showing {start + 1}–{Math.min(start + PAGE_SIZE, ordered.length)} of {ordered.length}
          {cell !== null && ` in “${cellLabel(cell.human, cell.gate)}”`}.
        </p>
      )}

      <PaginationControls current={currentPage} pageCount={pageCount} onChange={setPage} />
    </section>
  )
}
