import { useState } from "react"
import {
  CartesianGrid,
  ComposedChart,
  ErrorBar,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  type DotItemDotProps,
  XAxis,
  YAxis,
} from "recharts"
import { Help } from "@/components/Help"
import { count, pct, signed } from "@/lib/format"
import type { Performance, Roc, RocPoint } from "@/lib/api"

/**
 * The trade-off curve, and where the fitted threshold actually landed on unseen data.
 *
 * **The shape of this chart is the methodology.** Calibration is a *curve* because we swept
 * every achievable threshold on it. Held-out is a single *dot* because we read it once, at
 * one threshold. Drawing a held-out curve would mean sweeping thresholds on held-out data —
 * precisely the self-deception the split exists to prevent — so the asymmetry is not a
 * stylistic choice, it is the only honest rendering.
 *
 * **Youden's J is the vertical distance from the diagonal.** On these axes the chance line
 * is TPR = FPR, so J = TPR − FPR is height above it. The dashed marker draws that distance
 * at the chosen point, which turns the number in the table above into a length on screen.
 *
 * **It is a staircase, not a curve.** At ~70 calibration samples with 11 accepts there are
 * about a dozen reachable operating points. Every vertex is real; nothing between them is
 * interpolated, because a smooth line would imply a resolution this corpus does not have.
 *
 * There is deliberately no AUROC. You do not ship an area, you ship a point — a metric can
 * separate beautifully at an operating point nobody would deploy. The only numbers that
 * matter are the sensitivity, specificity and J of the threshold actually being frozen.
 */

const fmt = (v: number) => v.toFixed(2)
type Hover = RocPoint | "chosen" | "heldout"

function PointDetails({ point, roc, h }: { point: Hover; roc: Roc; h: Performance }) {
  if (point === "heldout") return (
    <>
      <strong>Held-out · frozen threshold {roc.chosen.threshold}</strong>
      <p>Sensitivity {count(h.sensitivity, h.accepts)}/{h.accepts} · {pct(h.sensitivity)}</p>
      <p>Specificity {count(h.specificity, h.rejects)}/{h.rejects} · {pct(h.specificity)}</p>
      <p>J {signed(h.youden_j)} · 95% CI {signed(h.j_low)} to {signed(h.j_high)}</p>
    </>
  )
  const chosen = point === "chosen"
  const p = chosen ? roc.chosen : point
  if (p.fpr === null || p.tpr === null) return null
  return (
    <>
      <strong>{chosen ? "Fitted threshold" : "Calibration threshold"} {p.threshold}</strong>
      <p>Calibration J {signed(chosen ? p.tpr - p.fpr : point.youden_j)}</p>
      <p>Accepts kept {pct(p.tpr)} · Rejects passed {pct(p.fpr)}</p>
    </>
  )
}

export function RocCurve({
  roc,
  candidate,
  heldoutPerf,
}: {
  roc: Roc
  candidate: string
  /** The held-out Performance, so the diamond's tooltip can show the counts and CI behind J. */
  heldoutPerf: Performance
}) {
  const { curve, chosen, heldout } = roc

  const hasChosen = chosen.fpr !== null && chosen.tpr !== null
  const hasHeldout = heldout.fpr !== null && heldout.tpr !== null

  // Tag every mark with the kind of point it is, so the tooltip can say plainly whether a
  // number came from the calibration sweep or the one held-out reading. The two sit on
  // different data and were being read as if they were the same number.
  const curvePts = curve.map((p) => ({ ...p, kind: "calibration" as const }))

  const chosenPoint = hasChosen
    ? [{ fpr: chosen.fpr, tpr: chosen.tpr, threshold: chosen.threshold, kind: "chosen" as const }]
    : []

  // Recharts ErrorBar takes a span, so the asymmetric Wilson bounds become [below, above].
  const heldoutPoint = hasHeldout
    ? [
        {
          fpr: heldout.fpr,
          tpr: heldout.tpr,
          threshold: chosen.threshold, // held-out is read at the frozen threshold
          kind: "heldout" as const,
          xErr: [
            (heldout.fpr ?? 0) - (heldout.fpr_low ?? heldout.fpr ?? 0),
            (heldout.fpr_high ?? heldout.fpr ?? 0) - (heldout.fpr ?? 0),
          ],
          yErr: [
            (heldout.tpr ?? 0) - (heldout.tpr_low ?? heldout.tpr ?? 0),
            (heldout.tpr_high ?? heldout.tpr ?? 0) - (heldout.tpr ?? 0),
          ],
        },
      ]
    : []

  // Below the diagonal means the gate is worse than a coin flip on unseen data — worth
  // colouring, because it is the finding rather than a detail.
  const collapsed = hasHeldout && (heldout.tpr as number) < (heldout.fpr as number)

  const [showHeld, setShowHeld] = useState(false)
  // Several thresholds can have exactly the same false-positive rate. An x-axis
  // tooltip alone cannot identify which of those points the reader is inspecting.
  const [hover, setHover] = useState<Hover | null>(null)
  const point = hover === "heldout" ? heldout : hover === "chosen" ? chosen : hover

  return (
    <div className="min-w-0 space-y-2">
      <div className="flex items-center gap-1">
        <h4 className="font-semibold">ROC curve</h4>
        <Help title="ROC curve">
          <p>Youden’s J is the height above the chance line, marked in amber at the fitted threshold. The staircase shows the {curve.length} operating points {candidate} reaches on the calibration split. Points between them are not interpolated.</p>
          <p>Held-out is a single diamond at the frozen threshold. Its bars show the 95% interval on each axis.</p>
        </Help>
      </div>
      <div className="relative h-[280px] w-full" onMouseLeave={() => setHover(null)}>
        {hover && <div role="tooltip"
          className={`pointer-events-none absolute top-2 z-10 max-w-[75%] rounded-xl border bg-popover p-3 text-sm shadow-lg ${(point?.fpr ?? 0) > .5 ? "left-0" : "right-0"}`}>
          <PointDetails point={hover} roc={roc} h={heldoutPerf} />
        </div>}
        <ResponsiveContainer width="100%" height="100%">
          {/* The left margin holds the y-axis title, outside the tick numbers. */}
          <ComposedChart margin={{ top: 12, right: 20, bottom: 28, left: 20 }}>
            <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
            <XAxis
              type="number"
              dataKey="fpr"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={fmt}
              className="text-xs" tick={{ fill: "var(--muted-foreground)" }}
              label={{
                value: "Rejects passed →",
                position: "insideBottom",
                offset: -16,
                fontSize: 13, fill: "var(--muted-foreground)",
              }}
            />
            <YAxis
              type="number"
              dataKey="tpr"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={fmt}
              width={44}
              className="text-xs" tick={{ fill: "var(--muted-foreground)" }}
              label={{
                value: "Accepts kept",
                angle: -90,
                position: "left",
                offset: 2,
                style: { textAnchor: "middle" },
                fontSize: 13, fill: "var(--muted-foreground)",
              }}
            />

            {/* Chance. Anything on this line is a coin flip; below it is worse. */}
            <ReferenceLine
              segment={[
                { x: 0, y: 0 },
                { x: 1, y: 1 },
              ]}
              stroke="currentColor"
              strokeDasharray="4 4"
              className="text-muted-foreground/50"
            />

            {/* Youden's J, drawn as the height it literally is. */}
            {hasChosen && (
              <ReferenceLine
                segment={[
                  { x: chosen.fpr as number, y: chosen.fpr as number },
                  { x: chosen.fpr as number, y: chosen.tpr as number },
                ]}
                stroke="currentColor"
                strokeWidth={2}
                strokeDasharray="2 2"
                className="text-amber-500"
                label={{ value: "J", position: "right", fontSize: 13, fill: "var(--color-amber-500)" }}
              />
            )}

            {/* The calibration staircase. Every vertex is a reachable threshold. */}
            <Line
              data={curvePts}
              type="stepAfter"
              dataKey="tpr"
              stroke="var(--primary)"
              strokeWidth={2}
              activeDot={false}
              dot={({ cx, cy, index }: DotItemDotProps) => (
                <circle key={index} cx={cx} cy={cy} r={2.2} fill="var(--primary)" stroke="transparent" strokeWidth={5}
                  className="hover:fill-foreground hover:stroke-foreground/30"
                  onMouseEnter={() => setHover(curve[index])} onMouseLeave={() => setHover(null)} />
              )}
              isAnimationActive={false}
              legendType="none"
            />

            <Scatter
              zIndex={700}
              data={chosenPoint}
              fill="var(--color-amber-500)"
              onMouseEnter={() => setHover("chosen")} onMouseLeave={() => setHover(null)}
              shape="star"
              legendType="none"
              isAnimationActive={false}
            />

            <Scatter
              zIndex={710}
              data={heldoutPoint}
              fill={collapsed ? "var(--destructive)" : "var(--primary)"}
              shape="diamond"
              onMouseEnter={() => setHover("heldout")} onMouseLeave={() => setHover(null)}
              legendType="none"
              isAnimationActive={false}
              cursor="pointer"
              onClick={() => setShowHeld((v) => !v)}
            >
              <ErrorBar dataKey="yErr" width={4} strokeWidth={1.5} stroke="currentColor" />
              <ErrorBar
                dataKey="xErr"
                direction="x"
                width={4}
                strokeWidth={1.5}
                stroke="currentColor"
              />
            </Scatter>

            {point && point.fpr !== null && point.tpr !== null && (
              <>
                <ReferenceLine x={point.fpr} stroke="var(--muted-foreground)" strokeDasharray="3 3" pointerEvents="none" />
                <ReferenceLine y={point.tpr} stroke="var(--muted-foreground)" strokeDasharray="3 3" pointerEvents="none" />
              </>
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
        <span>━ Calibration</span>
        <span className="text-amber-700 dark:text-amber-400">★ Fitted threshold</span>
        <span className="text-muted-foreground">┄ Chance</span>
        {hasHeldout && <button type="button" aria-expanded={showHeld} className="studio-link"
          onClick={() => setShowHeld(value => !value)}>◆ Held-out details</button>}
      </div>
      {showHeld && <div className="space-y-1 rounded-xl border bg-background p-3 text-sm">
        <PointDetails point="heldout" roc={roc} h={heldoutPerf} />
        <p>Sensitivity is the share of human accepts the gate kept. Specificity is the share of human rejects it blocked.</p>
        <p>J = sensitivity + specificity − 1</p>
      </div>}
      {collapsed && <p className="text-sm text-red-700 dark:text-red-300">The held-out point lies below the chance line. This threshold’s estimated J is negative.</p>}
    </div>
  )
}
