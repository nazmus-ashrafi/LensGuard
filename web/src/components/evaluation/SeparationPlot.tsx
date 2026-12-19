import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import { scoreOf, type Sample } from "@/lib/api"

/**
 * Every sample in the corpus as one dot, positioned by its score, split into the row a
 * human put it in. The threshold is the vertical line.
 *
 * **Nothing is bucketed, smoothed, or averaged.** At n≈100 the real points fit on the
 * screen, so drawing anything else would imply more data than exists. The question this
 * answers — "does this metric separate the classes at all?" — is one a histogram can
 * flatter and a scatter cannot.
 */
export function SeparationPlot({
  samples,
  candidate,
  threshold,
}: {
  samples: Sample[]
  candidate: string
  threshold: number
}) {
  // A candidate that did not score a sample is absent from the plot rather than drawn at
  // zero — an invented dot would imply a measurement nobody made.
  const scored = samples.filter((s) => scoreOf(s, candidate) !== null)

  // Jitter the y position so identical scores don't hide behind each other. Deterministic
  // from the sample_id: a re-render must not reshuffle the dots, or the reader sees motion
  // that means nothing.
  const jitter = (id: string) =>
    ((id.split("").reduce((h, c) => (h * 31 + c.charCodeAt(0)) | 0, 7) % 100) / 100 - 0.5) * 0.55

  const points = (verdict: "ACCEPT" | "REJECT", row: number) =>
    scored
      .filter((s) => s.verdict === verdict)
      .map((s) => ({
        x: scoreOf(s, candidate) as number,
        y: row + jitter(s.sample_id),
        id: s.sample_id,
        prompt: s.prompt ?? "",
      }))

  const accepts = points("ACCEPT", 1)
  const rejects = points("REJECT", 0)
  const all = [...accepts, ...rejects].map((p) => p.x)
  const pad = (Math.max(...all) - Math.min(...all)) * 0.08 || 0.01

  return (
    <div className="space-y-2">
      <div className="h-[220px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          {/* The top margin holds the threshold label, which sits above the plotting area. */}
          <ScatterChart margin={{ top: 20, right: 16, bottom: 24, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
            <XAxis
              type="number"
              dataKey="x"
              domain={[Math.min(...all) - pad, Math.max(...all) + pad]}
              tickFormatter={(v: number) => v.toFixed(2)}
              className="text-xs"
              label={{ value: `${candidate} score →`, position: "insideBottom", offset: -12 }}
            />
            <YAxis
              type="number"
              dataKey="y"
              domain={[-0.6, 1.6]}
              ticks={[0, 1]}
              tickFormatter={(v: number) => (v === 1 ? "Accepted" : "Rejected")}
              width={78}
              className="text-xs"
            />
            <Tooltip
              cursor={{ strokeDasharray: "3 3" }}
              contentStyle={{ fontSize: 12 }}
              // A custom renderer rather than a formatter: the y value is meaningless
              // jitter and must never be shown as if it were data.
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null
                const p = payload[0].payload as { x: number; prompt: string }
                return (
                  <div className="rounded border border-border bg-background px-2 py-1 text-xs shadow-sm">
                    <span className="font-mono tabular-nums">{p.x.toFixed(4)}</span>
                    <span className="ml-2 max-w-[220px] truncate text-muted-foreground">{p.prompt}</span>
                  </div>
                )
              }}
            />
            <ReferenceLine
              x={threshold}
              stroke="currentColor"
              strokeDasharray="4 4"
              className="text-amber-500"
              // Recharts draws labels in a separate layer, so the class above does not reach
              // them, and its default text colour is grey: name the line's amber explicitly.
              label={{ value: "threshold", position: "top", fontSize: 11, fill: "var(--color-amber-500)" }}
            />
            <Scatter data={rejects} fill="var(--destructive)" fillOpacity={0.75} />
            <Scatter data={accepts} fill="var(--primary)" fillOpacity={0.85} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="text-xs text-muted-foreground">
        Each point is one image ({scored.length} shown). Vertical position is jittered to
        reduce overlap and carries no information. Points on the wrong side of the threshold
        line are images the threshold misclassifies.
      </p>
    </div>
  )
}
