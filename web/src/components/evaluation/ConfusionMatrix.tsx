import { useMemo, useState } from "react"
import { reportSampleDetails, type Sample } from "@/lib/api"
import { Thumb } from "@/components/Thumb"
import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

/**
 * The labelled corpus as a confusion matrix, one candidate at a time. Every cell is a button.
 *
 * **The four cells are not a new claim — they decompose the sensitivity and specificity
 * reported above**, so a reader can check one against the other on the same screen. That is
 * also why `gate` is read from the frozen artifact rather than recomputed here: a
 * browser-side recomputation could drift from the statistics it sits beside, and a matrix
 * contradicting the number above it discredits both.
 *
 * **The asymmetry is usually the finding.** A gate that blocks good work is wasteful; one
 * that waves bad work through has failed at its only job. Those are different cells, and
 * collapsing them into a single accuracy figure hides which way a metric fails.
 */

type Cell = { human: "ACCEPT" | "REJECT"; gate: boolean } | null
type Split = "all" | "calibration" | "heldout"

/** Plain language, never TP/FP/TN/FN — the jargon hides which direction is dangerous. */
function cellLabel(human: "ACCEPT" | "REJECT", gate: boolean): string {
  if (human === "ACCEPT") return gate ? "Both accepted" : "Gate would have blocked it"
  return gate ? "Gate would have passed it" : "Both rejected"
}

function cellHelp(human: "ACCEPT" | "REJECT", gate: boolean): string {
  if (human === "ACCEPT" && gate) return "The human accepted it and the gate agrees. No conflict."
  if (human === "ACCEPT" && !gate)
    return "The gate is stricter than the person — it would have blocked work a human was happy with. Wasteful, but safe."
  if (human === "REJECT" && gate)
    return "The dangerous direction. A human rejected this and the gate would have shipped it. For a quality gate, failing permissively is the worse failure."
  return "The human rejected it and the gate agrees. No conflict."
}

export function ConfusionMatrix({
  samples,
  candidate,
}: {
  samples: Sample[]
  candidate: string
}) {
  const [cell, setCell] = useState<Cell>(null)
  const [split, setSplit] = useState<Split>("all")

  const scoped = useMemo(
    () =>
      samples.filter(
        (s) => (split === "all" || s.split === split) && typeof s.gate?.[candidate] === "boolean",
      ),
    [samples, candidate, split],
  )

  const inCell = (human: "ACCEPT" | "REJECT", gate: boolean) =>
    scoped.filter((s) => s.verdict === human && s.gate[candidate] === gate)

  const selected = cell ? inCell(cell.human, cell.gate) : []
  const unscored = samples.length - scoped.length

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {(["all", "calibration", "heldout"] as Split[]).map((s) => (
          <Button
            key={s}
            size="sm"
            variant={split === s ? "secondary" : "ghost"}
            onClick={() => {
              setSplit(s)
              setCell(null)
            }}
          >
            {s === "all" ? "Both splits" : s === "heldout" ? "Held-out" : "Calibration"}
          </Button>
        ))}
        <span className="ml-auto text-xs text-muted-foreground">
          {scoped.length} scored by {candidate}
          {unscored > 0 && ` · ${unscored} not scored, so absent from the matrix`}
        </span>
      </div>

      <div className="grid grid-cols-[auto_1fr_1fr] gap-px overflow-hidden rounded-md border border-border bg-border text-sm">
        <div className="bg-background p-2" />
        <div className="bg-background p-2 text-center text-xs font-medium text-muted-foreground">
          Gate would pass
        </div>
        <div className="bg-background p-2 text-center text-xs font-medium text-muted-foreground">
          Gate would fail
        </div>

        {(["ACCEPT", "REJECT"] as const).map((human) => (
          <Row key={human} human={human} inCell={inCell} cell={cell} onPick={setCell} />
        ))}
      </div>

      {cell && (
        <div className="space-y-2 rounded-md border border-border p-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h4 className="text-sm font-semibold">
                {cellLabel(cell.human, cell.gate)} — {selected.length}
              </h4>
              <p className="max-w-prose text-xs text-muted-foreground">
                {cellHelp(cell.human, cell.gate)}
              </p>
            </div>
            <Button size="sm" variant="ghost" onClick={() => setCell(null)}>
              Clear
            </Button>
          </div>
          <div className="flex flex-wrap gap-2">
            {selected.map((s) => (
              <div key={s.sample_id} className="w-11">
                <Thumb
                  sampleId={s.sample_id}
                  alt={s.prompt ?? s.sample_id}
                  side="right"
                  details={reportSampleDetails(s)}
                />
              </div>
            ))}
          </div>
          {selected.length === 0 && (
            <p className="text-xs text-muted-foreground">
              Nothing in this cell — the gate and the human never disagreed this way.
            </p>
          )}
        </div>
      )}
    </div>
  )
}

function Row({
  human,
  inCell,
  cell,
  onPick,
}: {
  human: "ACCEPT" | "REJECT"
  inCell: (h: "ACCEPT" | "REJECT", g: boolean) => Sample[]
  cell: Cell
  onPick: (c: Cell) => void
}) {
  return (
    <>
      <div className="bg-background p-2 text-xs font-medium text-muted-foreground">
        Human {human === "ACCEPT" ? "accepted" : "rejected"}
      </div>
      {[true, false].map((gate) => {
        const rows = inCell(human, gate)
        const agrees = (human === "ACCEPT") === gate
        const active = cell?.human === human && cell?.gate === gate
        return (
          <Tooltip key={String(gate)}>
            <TooltipTrigger asChild>
              <button
                type="button"
                onClick={() => onPick(active ? null : { human, gate })}
                className={[
                  "bg-background p-3 text-center transition-colors",
                  agrees
                    ? "hover:bg-emerald-500/10"
                    : "bg-destructive/5 hover:bg-destructive/15",
                  active ? "ring-2 ring-inset ring-primary" : "",
                ].join(" ")}
              >
                <div className="font-mono text-lg font-semibold tabular-nums">{rows.length}</div>
                <div className="text-[11px] leading-tight text-muted-foreground">
                  {cellLabel(human, gate)}
                </div>
              </button>
            </TooltipTrigger>
            <TooltipContent className="max-w-xs text-left text-xs font-normal leading-relaxed">
              {cellHelp(human, gate)}
            </TooltipContent>
          </Tooltip>
        )
      })}
    </>
  )
}
