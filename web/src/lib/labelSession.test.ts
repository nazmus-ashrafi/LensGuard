import { describe, expect, it } from "vitest"
import { intentForKey, progressPercent } from "@/lib/labelSession"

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

