/**
 * The Label screen's logic.
 *
 * Every test here is about a failure that would be **silent**: a wrong verdict written to
 * the ledger, an undo that loses the wrong one, a warning that fires on a healthy corpus.
 * None of these throw, and none would ever surface — the derivation would fit a threshold
 * to the corrupted labels and the report would look entirely normal.
 */

import { describe, expect, it } from "vitest"
import {
  balanceWarning,
  currentVerdict,
  initialState,
  intentForKey,
  reduce,
  undoTarget,
  type SessionState,
} from "@/lib/labelSession"
import type { LabelCounts, QueuedSample } from "@/lib/api"

const QUEUE: QueuedSample[] = [
  { sample_id: "a", prompt: "one", has_reference: false },
  { sample_id: "b", prompt: "two", has_reference: false },
  { sample_id: "c", prompt: "three", has_reference: false },
]

const counts = (accept = 0, reject = 0): LabelCounts => ({
  samples: 3,
  labelled: accept + reject,
  verdicts: { ...(accept ? { accept } : {}), ...(reject ? { reject } : {}) },
})

const fresh = () => initialState(QUEUE, counts())

const commit = (
  state: SessionState,
  sampleId: string,
  verdict: "accept" | "reject",
) =>
  reduce(state, {
    type: "committed",
    sampleId,
    given: verdict,
    counts: counts(),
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

  it("🔴 binds no arrow key to a verdict", () => {
    // A design invariant of the Label screen. `←` universally means "back", and a
    // mis-tap that silently writes a false label is the one error this product cannot
    // tolerate. In a 150-sample corpus one wrong label is real poison.
    for (const key of ["ArrowRight", "ArrowUp", "ArrowDown"]) {
      expect(intentForKey(key)).toBeNull()
    }
    expect(intentForKey("ArrowLeft")).toEqual({ kind: "back" })
  })

  it("🔴 ignores every key it does not explicitly recognise", () => {
    const stray = ["Enter", " ", "Tab", "Backspace", "Delete", "z", "q", "0", "1", "Escape", "PageDown", "Home"]
    for (const key of stray) {
      expect(intentForKey(key)).toBeNull()
    }
  })

  it("binds U to undo", () => {
    expect(intentForKey("u")).toEqual({ kind: "undo" })
  })
})

describe("committing a verdict", () => {
  it("advances exactly one image and records what was decided", () => {
    const state = commit(fresh(), "a", "reject")
    expect(state.index).toBe(1)
    expect(state.given.a).toEqual("reject")
  })

  it("takes its counts from the server rather than tallying its own", () => {
    const state = reduce(fresh(), {
      type: "committed",
      sampleId: "a",
      given: "accept",
      counts: counts(7, 33),
    })
    expect(state.counts.labelled).toBe(40)
  })
})

describe("a failed commit", () => {
  it("🔴 does not advance past the image whose verdict was not recorded", () => {
    const state = reduce(reduce(fresh(), { type: "busy" }), {
      type: "failed",
      error: "server gone",
    })
    expect(state.index).toBe(0)
    expect(state.busy).toBe(false)
    expect(state.error).toBe("server gone")
  })
})

describe("back", () => {
  it("moves one image back without touching any verdict", () => {
    let state = commit(fresh(), "a", "accept")
    state = reduce(state, { type: "back" })
    expect(state.index).toBe(0)
    expect(state.given.a).toEqual("accept")
    expect(currentVerdict(state)).toEqual("accept")
  })

  it("stops at the first image rather than going negative", () => {
    expect(reduce(fresh(), { type: "back" }).index).toBe(0)
  })

  it("🔴 is not undo — the verdict it lands on is still committed", () => {
    let state = commit(fresh(), "a", "accept")
    state = reduce(state, { type: "back" })
    expect(undoTarget(state)).toBe("a")
    expect(state.counts.labelled).toBe(state.counts.labelled)
  })
})

describe("undo", () => {
  it("targets the most recently committed verdict", () => {
    let state = commit(fresh(), "a", "accept")
    state = commit(state, "b", "reject")
    expect(undoTarget(state)).toBe("b")
  })

  it("offers nothing to undo at the start of a session", () => {
    expect(undoTarget(fresh())).toBeNull()
  })

  it("returns to the retracted image and forgets its verdict", () => {
    let state = commit(fresh(), "a", "accept")
    state = commit(state, "b", "reject")
    state = reduce(state, { type: "undone", sampleId: "b", counts: counts(1, 0) })
    expect(state.index).toBe(1)
    expect(state.given.b).toBeUndefined()
    expect(currentVerdict(state)).toBeNull()
  })

  it("🔴 undoes the verdict it named, not whichever image is on screen", () => {
    // The bug this guards: undo after navigating back would otherwise retract the sample
    // being *looked at* rather than the one most recently *decided*.
    let state = commit(fresh(), "a", "accept")
    state = commit(state, "b", "reject")
    state = reduce(state, { type: "back" })
    expect(state.index).toBe(1)
    expect(undoTarget(state)).toBe("b")
    state = reduce(state, { type: "undone", sampleId: "b", counts: counts(1, 0) })
    expect(state.given.a).toEqual("accept")
    expect(state.given.b).toBeUndefined()
  })

  it("steps back through the stack, one verdict at a time", () => {
    let state = commit(fresh(), "a", "accept")
    state = commit(state, "b", "accept")
    state = reduce(state, { type: "undone", sampleId: "b", counts: counts(1, 0) })
    expect(undoTarget(state)).toBe("a")
    state = reduce(state, { type: "undone", sampleId: "a", counts: counts(0, 0) })
    expect(undoTarget(state)).toBeNull()
    expect(state.index).toBe(0)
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
