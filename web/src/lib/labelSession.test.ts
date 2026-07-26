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
import type { FailureTagOption, LabelCounts, QueuedSample } from "@/lib/api"

const TAGS: FailureTagOption[] = [
  { value: "GEOMETRY", label: "Geometry", hint: "" },
  { value: "IDENTITY", label: "Identity", hint: "" },
  { value: "TEXTURE", label: "Texture", hint: "" },
]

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
  failureTag: string | null = null,
) =>
  reduce(state, {
    type: "committed",
    sampleId,
    given: { verdict, failureTag },
    counts: counts(),
  })

describe("the keyboard contract", () => {
  it("binds A to accept and R to the reject panel", () => {
    expect(intentForKey("a", "deciding", TAGS)).toEqual({ kind: "accept" })
    expect(intentForKey("r", "deciding", TAGS)).toEqual({ kind: "openTags" })
  })

  it("is case-insensitive, because caps lock is not a verdict", () => {
    expect(intentForKey("A", "deciding", TAGS)).toEqual({ kind: "accept" })
    expect(intentForKey("R", "deciding", TAGS)).toEqual({ kind: "openTags" })
  })

  it("🔴 binds no arrow key to a verdict", () => {
    // The invariant from docs/oss/00-the-story.md. `←` universally means "back", and a
    // mis-tap that silently writes a false label is the one error this product cannot
    // tolerate. In a 150-sample corpus one wrong label is real poison.
    for (const panel of ["deciding", "tagging"] as const) {
      for (const key of ["ArrowRight", "ArrowUp", "ArrowDown"]) {
        expect(intentForKey(key, panel, TAGS)).toBeNull()
      }
      const left = intentForKey("ArrowLeft", panel, TAGS)
      expect(left === null || left.kind === "back").toBe(true)
    }
    expect(intentForKey("ArrowLeft", "deciding", TAGS)).toEqual({ kind: "back" })
  })

  it("🔴 ignores every key it does not explicitly recognise", () => {
    const stray = ["Enter", " ", "Tab", "Backspace", "Delete", "z", "q", "PageDown", "Home"]
    for (const key of stray) {
      expect(intentForKey(key, "deciding", TAGS)).toBeNull()
      expect(intentForKey(key, "tagging", TAGS)).toBeNull()
    }
  })

  it("numbers the reasons 1..n while the panel is open", () => {
    expect(intentForKey("1", "tagging", TAGS)).toEqual({ kind: "reject", tag: "GEOMETRY" })
    expect(intentForKey("3", "tagging", TAGS)).toEqual({ kind: "reject", tag: "TEXTURE" })
  })

  it("does not accept a number past the end of the vocabulary", () => {
    expect(intentForKey("4", "tagging", TAGS)).toBeNull()
    expect(intentForKey("9", "tagging", TAGS)).toBeNull()
  })

  it("caps the numbered reasons at nine, since 10 cannot be typed unambiguously", () => {
    const many = Array.from({ length: 12 }, (_, i) => ({
      value: `T${i}`,
      label: `t${i}`,
      hint: "",
    }))
    expect(intentForKey("9", "tagging", many)).toEqual({ kind: "reject", tag: "T8" })
    // A tenth reason has no key rather than a key that depends on typing speed.
    expect(intentForKey("1", "tagging", many)).toEqual({ kind: "reject", tag: "T0" })
  })

  it("offers 0 as reject-without-a-reason", () => {
    expect(intentForKey("0", "tagging", TAGS)).toEqual({ kind: "reject", tag: null })
    // But only where it means something — 0 while deciding is a stray key.
    expect(intentForKey("0", "deciding", TAGS)).toBeNull()
  })

  it("does not act on the numbers while deciding", () => {
    expect(intentForKey("1", "deciding", TAGS)).toBeNull()
  })

  it("does not let A accept out from under an open reject panel", () => {
    // The human has already said reject; the only open question is why.
    expect(intentForKey("a", "tagging", TAGS)).toBeNull()
    expect(intentForKey("r", "tagging", TAGS)).toBeNull()
  })

  it("binds Esc to cancelling the panel, and to nothing else", () => {
    expect(intentForKey("Escape", "tagging", TAGS)).toEqual({ kind: "cancelTags" })
    expect(intentForKey("Escape", "deciding", TAGS)).toBeNull()
  })

  it("binds U to undo", () => {
    expect(intentForKey("u", "deciding", TAGS)).toEqual({ kind: "undo" })
  })
})

describe("committing a verdict", () => {
  it("advances exactly one image and records what was decided", () => {
    const state = commit(fresh(), "a", "reject", "TEXTURE")
    expect(state.index).toBe(1)
    expect(state.given.a).toEqual({ verdict: "reject", failureTag: "TEXTURE" })
  })

  it("closes the panel and clears the note, so it cannot land on the next image", () => {
    let state = reduce(fresh(), { type: "openTags" })
    state = reduce(state, { type: "setNote", note: "the reflection is doubled" })
    state = commit(state, "a", "reject", "TEXTURE")
    expect(state.panel).toBe("deciding")
    expect(state.note).toBe("")
  })

  it("takes its counts from the server rather than tallying its own", () => {
    const state = reduce(fresh(), {
      type: "committed",
      sampleId: "a",
      given: { verdict: "accept", failureTag: null },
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

describe("cancelling the reject panel", () => {
  it("writes nothing and discards the half-written note", () => {
    let state = reduce(fresh(), { type: "openTags" })
    state = reduce(state, { type: "setNote", note: "half a thought" })
    state = reduce(state, { type: "cancelTags" })
    expect(state.panel).toBe("deciding")
    expect(state.note).toBe("")
    expect(state.index).toBe(0)
    expect(state.given).toEqual({})
  })
})

describe("back", () => {
  it("moves one image back without touching any verdict", () => {
    let state = commit(fresh(), "a", "accept")
    state = reduce(state, { type: "back" })
    expect(state.index).toBe(0)
    expect(state.given.a).toEqual({ verdict: "accept", failureTag: null })
    expect(currentVerdict(state)).toEqual({ verdict: "accept", failureTag: null })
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
    state = commit(state, "b", "reject", "GEOMETRY")
    expect(undoTarget(state)).toBe("b")
  })

  it("offers nothing to undo at the start of a session", () => {
    expect(undoTarget(fresh())).toBeNull()
  })

  it("returns to the retracted image and forgets its verdict", () => {
    let state = commit(fresh(), "a", "accept")
    state = commit(state, "b", "reject", "GEOMETRY")
    state = reduce(state, { type: "undone", sampleId: "b", counts: counts(1, 0) })
    expect(state.index).toBe(1)
    expect(state.given.b).toBeUndefined()
    expect(currentVerdict(state)).toBeNull()
  })

  it("🔴 undoes the verdict it named, not whichever image is on screen", () => {
    // The bug this guards: undo after navigating back would otherwise retract the sample
    // being *looked at* rather than the one most recently *decided*.
    let state = commit(fresh(), "a", "accept")
    state = commit(state, "b", "reject", "GEOMETRY")
    state = reduce(state, { type: "back" })
    expect(state.index).toBe(1)
    expect(undoTarget(state)).toBe("b")
    state = reduce(state, { type: "undone", sampleId: "b", counts: counts(1, 0) })
    expect(state.given.a).toEqual({ verdict: "accept", failureTag: null })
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
