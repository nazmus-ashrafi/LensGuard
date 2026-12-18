/**
 * The Label screen's logic, with no React and no network in it.
 *
 * It lives apart from the component for one reason: **a bug in here does not crash, it
 * writes a wrong verdict into ground truth.** In a 150-sample corpus one wrong label is
 * real poison, and nothing downstream would ever flag it — the derivation would fit a
 * threshold to it, the report would render it, and every number would look fine.
 *
 * Two rules are expressed as code here rather than as care in the component:
 *
 * 1. **`intentForKey` is the only thing that turns a keystroke into an action**, and it
 *    returns `null` for everything it does not recognise. No arrow key can reach a
 *    verdict: `←` means "back" everywhere in software, and a mis-tap that silently records
 *    a false label is the one error this product cannot tolerate.
 * 2. **Back and undo are different operations.** Back navigates to a sample you already
 *    judged. Undo retracts the judgement. Collapsing them would make "go and look at the
 *    last one" quietly destructive.
 */

import type { LabelCounts, QueuedSample } from "@/lib/api"

export type Verdict = "accept" | "reject"

/** What the human asked for. Deliberately not "what happened" — the commit may fail. */
export type Intent =
  | { kind: "accept" }
  | { kind: "reject" }
  | { kind: "back" }
  | { kind: "undo" }

export interface SessionState {
  /** Fetched once and then fixed. The server's queue shifts as verdicts land; this must
   *  not, or `←` would have nothing to go back to. */
  queue: QueuedSample[]
  index: number
  given: Record<string, Verdict>
  /** Sample ids in commit order. `U` retracts the most recent — this session's only. */
  undoStack: string[]
  counts: LabelCounts
  busy: boolean
  error: string | null
}

export function initialState(
  queue: QueuedSample[],
  counts: LabelCounts,
): SessionState {
  return {
    queue,
    index: 0,
    given: {},
    undoStack: [],
    counts,
    busy: false,
    error: null,
  }
}

export function intentForKey(key: string): Intent | null {
  switch (key.toLowerCase()) {
    case "a":
      return { kind: "accept" }
    case "r":
      return { kind: "reject" }
    case "u":
      return { kind: "undo" }
    case "arrowleft":
      return { kind: "back" }
    default:
      return null
  }
}

export type Action =
  | { type: "back" }
  | { type: "busy" }
  | { type: "failed"; error: string }
  | { type: "committed"; sampleId: string; given: Verdict; counts: LabelCounts }
  | { type: "undone"; sampleId: string; counts: LabelCounts }

export function reduce(state: SessionState, action: Action): SessionState {
  switch (action.type) {
    case "back":
      return state.index === 0
        ? state
        : { ...state, index: state.index - 1, error: null }

    case "busy":
      return { ...state, busy: true, error: null }

    case "failed":
      // The index does not move. The image whose verdict failed to commit stays on
      // screen, because the alternative is advancing past a sample nobody has judged.
      return { ...state, busy: false, error: action.error }

    case "committed":
      return {
        ...state,
        busy: false,
        error: null,
        given: { ...state.given, [action.sampleId]: action.given },
        undoStack: [...state.undoStack, action.sampleId],
        index: state.index + 1,
        counts: action.counts,
      }

    case "undone": {
      const given = { ...state.given }
      delete given[action.sampleId]
      const at = state.queue.findIndex((s) => s.sample_id === action.sampleId)
      return {
        ...state,
        busy: false,
        error: null,
        given,
        undoStack: state.undoStack.filter((id) => id !== action.sampleId),
        // Land on the sample that was just retracted: an undo is nearly always the first
        // half of "no, wait — the other one".
        index: at === -1 ? state.index : at,
        counts: action.counts,
      }
    }
  }
}

/** The sample on screen, or undefined when the queue is finished. */
export const currentSample = (state: SessionState): QueuedSample | undefined =>
  state.queue[state.index]

/** The verdict already given to the sample on screen, if we are looking back at one. */
export const currentVerdict = (state: SessionState): Verdict | null => {
  const sample = currentSample(state)
  return sample ? (state.given[sample.sample_id] ?? null) : null
}

/** The most recent verdict committed in this session, if any. */
export const undoTarget = (state: SessionState): string | null =>
  state.undoStack.length ? state.undoStack[state.undoStack.length - 1] : null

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
