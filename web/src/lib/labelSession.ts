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

/**
 * The class-balance warning, or null.
 *
 * Both options are stated because they are **not equivalent**, and a tool that says only
 * "sample harder cases" is steering the user into a corpus that no longer matches their
 * production distribution — which is exactly how this repo's own corpus ended up 84%
 * rejects, and why accuracy was useless on it.
 *
 * Computed from the ledger's counts, never from a session tally: it is a statement about
 * the corpus, not about what this browser tab has been doing.
 */
export function balanceWarning(counts: LabelCounts): { minority: Verdict; n: number } | null {
  const accepted = counts.verdicts.accept ?? 0
  const rejected = counts.verdicts.reject ?? 0
  const total = accepted + rejected
  // Below 40 the imbalance is more likely to be the order of the queue than the corpus,
  // and a warning that cries wolf at image 6 is a warning nobody reads at image 60.
  if (total < 40) return null
  const minority: Verdict = accepted <= rejected ? "accept" : "reject"
  const n = Math.min(accepted, rejected)
  return n / total < 0.1 ? { minority, n } : null
}
