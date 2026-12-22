import type { LabelCounts, Verdict } from "@/lib/api"

export type Intent = { kind: Verdict } | { kind: "select"; index: number }

export function intentForKey(key: string, index = 0): Intent | null {
  switch (key.toLowerCase()) {
    case "a":
      return { kind: "accept" }
    case "r":
      return { kind: "reject" }
    case "arrowleft":
      return { kind: "select", index: index - 1 }
    case "arrowright":
      return { kind: "select", index: index + 1 }
    default:
      return null
  }
}

/** Rounding up could mark a project complete with images still awaiting a verdict. */
export function progressPercent({ samples, labelled }: LabelCounts): number {
  return samples === 0 ? 0 : Math.floor((100 * labelled) / samples)
}

