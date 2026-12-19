import type { ReactNode } from "react"

import type { Performance } from "@/lib/api"
import { signed } from "@/lib/format"

// J runs from -1 to +1; every meter and the scale above them share this mapping.
const toPct = (j: number) => ((Math.max(-1, Math.min(1, j)) + 1) / 2) * 100

/** A numbered pointer used by the reading guide to name a part of a row. */
export function Marker({ n }: { n: number }) {
  return (
    <span className="ml-1 inline-flex size-[17px] shrink-0 items-center justify-center rounded-full bg-blue-600 align-middle font-sans text-[10px] font-bold text-white">
      {n}
    </span>
  )
}

/** The ruler under the column header, so every row is read against one scale. */
export function MeterScale() {
  const ticks: [number, string][] = [
    [-1, "−1"], [-0.5, "−0.5"], [0, "0 = chance"], [0.5, "+0.5"], [1, "+1"],
  ]
  return (
    <div className="relative mt-1.5 h-4 w-full normal-case tracking-normal">
      {ticks.map(([value, label]) => (
        <span
          key={value}
          className={`absolute -translate-x-1/2 whitespace-nowrap text-[10px] ${
            value === 0 ? "font-semibold text-foreground/70" : "text-muted-foreground/70"
          }`}
          style={{ left: `${toPct(value)}%` }}
        >
          {label}
        </span>
      ))}
    </div>
  )
}

/**
 * Held-out J with its 95% interval on the shared scale. The band is green only when the
 * whole interval lies above chance, the line at 0; the tick and the bold number are J.
 */
export function HeldOutMeter({ p, markers = false }: { p: Performance; markers?: boolean }) {
  if (p.youden_j === null || p.j_low === null || p.j_high === null) {
    // J needs both classes; a held-out split with none of one has no J to draw.
    return (
      <NotMeasured>
        held-out J undefined: {p.accepts} accepted, {p.rejects} rejected
      </NotMeasured>
    )
  }
  const low = toPct(p.j_low)
  const high = toPct(p.j_high)
  const at = toPct(p.youden_j)
  const top = markers ? 6 : 0
  // Centred limits collide on a narrow interval; then each one sits outside its own line.
  const close = high - low < 16
  const lowShift = close ? "-translate-x-full pr-0.5" : "-translate-x-1/2"
  const highShift = close ? "pl-0.5" : "-translate-x-1/2"
  return (
    <div className="relative w-full" style={{ height: top + 66 }}>
      <div className="absolute inset-x-0 h-2.5 rounded-full bg-muted" style={{ top: top + 28 }} />
      <div
        className={`absolute h-2.5 ${p.beats_chance ? "bg-emerald-500" : "bg-foreground/40"}`}
        style={{ top: top + 28, left: `${low}%`, width: `${Math.max(1, high - low)}%` }}
      />
      <div className="absolute w-0.5 bg-foreground/70" style={{ top: top + 20, height: 26, left: "calc(50% - 1px)" }} />
      {markers && (
        <span className="absolute -translate-x-full" style={{ top: 0, left: "calc(50% - 4px)" }}>
          <Marker n={4} />
        </span>
      )}
      <div
        className="absolute w-1 -translate-x-1/2 rounded-sm bg-foreground"
        style={{ top: top + 24, height: 18, left: `${at}%` }}
      />
      <div
        className="absolute -translate-x-1/2 whitespace-nowrap font-mono text-[15px] font-bold tabular-nums"
        style={{ top: top - 2, left: `${at}%` }}
      >
        {signed(p.youden_j)}
        {markers && <Marker n={1} />}
      </div>
      {/* Thin lines mark the interval's ends; each limit is written under its own line. */}
      <div className="absolute w-px -translate-x-1/2 bg-foreground/80" style={{ top: top + 25, height: 16, left: `${low}%` }} />
      <div className="absolute w-px -translate-x-1/2 bg-foreground/80" style={{ top: top + 25, height: 16, left: `${high}%` }} />
      <div
        className={`absolute ${lowShift} whitespace-nowrap font-mono text-[11px] tabular-nums`}
        style={{ top: top + 44, left: `${low}%` }}
      >
        {markers && <Marker n={2} />} {signed(p.j_low)}
      </div>
      <div
        className={`absolute ${highShift} whitespace-nowrap font-mono text-[11px] tabular-nums`}
        style={{ top: top + 44, left: `${high}%` }}
      >
        {signed(p.j_high)}
        {markers && <Marker n={3} />}
      </div>
    </div>
  )
}

/** Stands in for a meter when there is no interval to draw, so the column never looks empty. */
export function NotMeasured({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-center gap-2 text-xs text-muted-foreground">
      <span className="h-0.5 w-6 shrink-0 rounded-full bg-muted-foreground/40" />
      <span>{children}</span>
    </div>
  )
}
