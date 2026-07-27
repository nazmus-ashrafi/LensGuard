import {
  CartesianGrid,
  ComposedChart,
  ErrorBar,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import type { Roc } from "@/lib/api"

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

export function RocCurve({ roc, candidate }: { roc: Roc; candidate: string }) {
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

  return (
    <div className="space-y-2">
      <div className="h-[300px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart margin={{ top: 12, right: 20, bottom: 28, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
            <XAxis
              type="number"
              dataKey="fpr"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={fmt}
              className="text-xs"
              label={{
                value: "false positives — rejects the gate would pass →",
                position: "insideBottom",
                offset: -16,
                fontSize: 11,
              }}
            />
            <YAxis
              type="number"
              dataKey="tpr"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={fmt}
              width={44}
              className="text-xs"
              label={{
                value: "accepts kept →",
                angle: -90,
                position: "insideLeft",
                fontSize: 11,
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
                label={{ value: "J", position: "right", fontSize: 11, fill: "currentColor" }}
              />
            )}

            {/* The calibration staircase. Every vertex is a reachable threshold. */}
            <Line
              data={curvePts}
              type="stepAfter"
              dataKey="tpr"
              stroke="var(--primary)"
              strokeWidth={2}
              dot={{ r: 2, fill: "var(--primary)" }}
              isAnimationActive={false}
              legendType="none"
            />

            <Scatter
              data={chosenPoint}
              fill="var(--primary)"
              shape="star"
              legendType="none"
              isAnimationActive={false}
            />

            <Scatter
              data={heldoutPoint}
              fill={collapsed ? "var(--destructive)" : "var(--primary)"}
              shape="diamond"
              legendType="none"
              isAnimationActive={false}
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

            <Tooltip
              cursor={{ strokeDasharray: "3 3" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null
                const p = payload[0].payload as {
                  fpr: number | null
                  tpr: number | null
                  threshold?: number
                  kind?: "calibration" | "chosen" | "heldout"
                }
                const tpr = p.tpr ?? 0
                const fpr = p.fpr ?? 0
                // J is the height above the diagonal — tpr − fpr — by definition, so it is
                // read off the point itself and never disagrees with the axes it sits on.
                const j = tpr - fpr
                const heldout = p.kind === "heldout"
                const heading = heldout
                  ? "Held-out — read once, on unseen data"
                  : p.kind === "chosen"
                    ? "Chosen threshold — the one we froze"
                    : "Calibration sweep — a threshold we could pick"
                return (
                  <div className="space-y-0.5 rounded border border-border bg-background px-2.5 py-1.5 text-xs shadow-sm">
                    <div className="font-medium text-foreground">{heading}</div>
                    {p.threshold !== undefined && (
                      <div className="text-muted-foreground">
                        threshold{" "}
                        <span className="font-mono tabular-nums text-foreground">
                          {p.threshold.toFixed(4)}
                        </span>
                      </div>
                    )}
                    <div className="text-muted-foreground">
                      {/* Labelled by which split it is measured on — this is the distinction
                          the leaderboard's held-out J and this curve were being conflated across. */}
                      {heldout ? "held-out J" : "calibration J"}{" "}
                      <span className="font-mono tabular-nums text-foreground">
                        {j >= 0 ? "+" : ""}
                        {j.toFixed(2)}
                      </span>
                    </div>
                    <div className="text-muted-foreground">
                      kept{" "}
                      <span className="font-mono tabular-nums text-foreground">
                        {Math.round(tpr * 100)}%
                      </span>{" "}
                      · passed{" "}
                      <span className="font-mono tabular-nums text-foreground">
                        {Math.round(fpr * 100)}%
                      </span>
                    </div>
                  </div>
                )
              }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4" style={{ background: "var(--primary)" }} />
          calibration — every threshold we swept
        </span>
        <span className="flex items-center gap-1.5">
          <span className="text-primary">★</span> the one we chose
        </span>
        <span className="flex items-center gap-1.5">
          <span className={collapsed ? "text-destructive" : "text-primary"}>◆</span>
          held-out, read once
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-px w-4 border-t border-dashed border-muted-foreground/60" />
          chance
        </span>
      </div>

      <p className="max-w-prose text-xs text-muted-foreground">
        Youden's J is the height above the chance line, marked in amber at the chosen
        threshold. The staircase is the {curve.length} operating points {candidate} can
        actually reach on the calibration split — nothing between them is interpolated.
        Held-out is a single diamond because it was read <span className="font-medium">once</span>,
        at that one threshold; its bars are the 95% interval on each axis.
        {collapsed && (
          <>
            {" "}
            <span className="font-medium text-destructive">
              It has landed below the chance line — on images it had never seen, this gate
              did worse than a coin flip.
            </span>
          </>
        )}
      </p>
    </div>
  )
}
