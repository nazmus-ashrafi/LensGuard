import type { Performance } from "@/lib/api"
import { signed } from "@/lib/format"
import { outcome, position } from "@/lib/results"

export function Verdict({ p }: { p: Performance }) {
  const { label, colour } = outcome(p)
  return <strong className={colour}>{label}</strong>
}

export function MeterScale() {
  return (
    <div className="flex justify-between text-sm text-muted-foreground">
      <span>−1</span><span>0 · Chance</span><span>+1</span>
    </div>
  )
}

export function HeldOutMeter({ p }: { p: Performance }) {
  const { youden_j: j, j_low: low, j_high: high } = p
  if (j === null) return <span className="text-sm">J undefined · {p.accepts} accepted, {p.rejects} rejected</span>
  return (
    <div className="relative flex h-7 w-full items-center" role="img"
      aria-label={`Held-out J ${signed(j)}, ${low === null || high === null ? "CI unavailable" : "95% CI " + signed(low) + " to " + signed(high)}`}>
      <div className="h-0.5 w-full bg-foreground/20" />
      <div className="absolute left-1/2 h-full border-l border-dashed border-muted-foreground/70" />
      {low !== null && high !== null && (
        <div className={`absolute h-1 ${outcome(p).band}`}
          style={{ left: position(low) + "%", width: (position(high) - position(low)) + "%" }}>
          <span className="absolute -top-[5px] left-0 h-3.5 w-0.5 bg-inherit" />
          <span className="absolute -top-[5px] right-0 h-3.5 w-0.5 bg-inherit" />
        </div>
      )}
      <span className="absolute size-3 -translate-x-1/2 rounded-full border border-card bg-foreground" style={{ left: position(j) + "%" }} />
    </div>
  )
}
