import type { LeaderboardEntry, Performance } from "@/lib/api"

export const outcomes = {
  positive: {
    label: "Beats chance", colour: "text-emerald-700 dark:text-emerald-300",
    edge: "border-l-emerald-500", band: "bg-emerald-500",
    help: "The entire 95% confidence interval for J is above zero.",
  },
  uncertain: {
    label: "Inconclusive", colour: "text-foreground",
    edge: "border-l-silver-edge", band: "bg-primary",
    help: "The interval includes zero. These results do not establish whether the candidate beats chance.",
  },
  negative: {
    label: "Below chance", colour: "text-red-700 dark:text-red-300",
    edge: "border-l-red-400", band: "bg-red-400",
    help: "The entire interval is below zero.",
  },
  missing: {
    label: "CI unavailable", colour: "text-muted-foreground",
    edge: "border-l-border", band: "bg-transparent",
    help: "There is no interval to compare with zero.",
  },
}

export function outcome(p: Performance) {
  if (p.j_low === null || p.j_high === null || p.youden_j === null) return outcomes.missing
  if (p.beats_chance) return outcomes.positive
  return p.j_high < 0 ? outcomes.negative : outcomes.uncertain
}

export function thresholdText(e: LeaderboardEntry) {
  if (e.threshold === null) return "Unavailable"
  return e.rating_rule ? String(e.threshold) : e.threshold.toFixed(4)
}

export const position = (value: number) => (Math.max(-1, Math.min(1, value)) + 1) * 50
