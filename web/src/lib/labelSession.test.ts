import { describe, expect, it } from "vitest"
import { balanceWarning, intentForKey, progressPercent } from "@/lib/labelSession"
import type { LabelCounts } from "@/lib/api"

const counts = (accept = 0, reject = 0): LabelCounts => ({
  samples: 3,
  labelled: accept + reject,
  verdicts: { ...(accept ? { accept } : {}), ...(reject ? { reject } : {}) },
})

describe("the keyboard contract", () => {
  it("binds A to accept and R to reject", () => {
    expect(intentForKey("a")).toEqual({ kind: "accept" })
    expect(intentForKey("r")).toEqual({ kind: "reject" })
  })

  it("is case-insensitive, because caps lock is not a verdict", () => {
    expect(intentForKey("A")).toEqual({ kind: "accept" })
    expect(intentForKey("R")).toEqual({ kind: "reject" })
  })

  it("uses horizontal arrows only for navigation", () => {
    expect(intentForKey("ArrowLeft", 2)).toEqual({ kind: "select", index: 1 })
    expect(intentForKey("ArrowRight", 2)).toEqual({ kind: "select", index: 3 })
    expect(intentForKey("ArrowDown")).toBeNull()
    expect(intentForKey("ArrowUp")).toBeNull()
  })

  it("🔴 ignores every key it does not explicitly recognise", () => {
    const stray = ["Enter", " ", "Tab", "Backspace", "Delete", "z", "q", "0", "1", "Escape", "PageDown", "Home"]
    for (const key of stray) {
      expect(intentForKey(key)).toBeNull()
    }
  })

  it("ignores U", () => {
    expect(intentForKey("u")).toBeNull()
  })
})

describe("ledger progress", () => {
  it("does not round unfinished work up to 100%", () => {
    expect(progressPercent({ samples: 501, labelled: 500, verdicts: {} })).toBe(99)
    expect(progressPercent({ samples: 501, labelled: 501, verdicts: {} })).toBe(100)
    expect(progressPercent({ samples: 0, labelled: 0, verdicts: {} })).toBe(0)
  })
})

describe("the class-balance warning", () => {
  it("stays quiet before there is enough evidence to mean anything", () => {
    // At image 6 an imbalance is more likely the order of the queue than the corpus, and
    // a warning that cries wolf early is one nobody reads later.
    expect(balanceWarning(counts(0, 6))).toBeNull()
  })

  it("fires on a corpus a threshold cannot be fitted to", () => {
    expect(balanceWarning(counts(2, 38))).toEqual({ minority: "accept", n: 2 })
  })

  it("fires whichever class is starved", () => {
    expect(balanceWarning(counts(38, 2))).toEqual({ minority: "reject", n: 2 })
  })

  it("stays quiet on a healthy balance", () => {
    expect(balanceWarning(counts(20, 20))).toBeNull()
    expect(balanceWarning(counts(6, 44))).toBeNull()
  })

  it("counts only verdicts, not the unlabelled remainder", () => {
    const partial: LabelCounts = {
      samples: 3000,
      labelled: 40,
      verdicts: { accept: 2, reject: 38 },
    }
    expect(balanceWarning(partial)).toEqual({ minority: "accept", n: 2 })
  })
})
