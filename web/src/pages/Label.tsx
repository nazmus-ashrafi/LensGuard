import { useCallback, useEffect, useReducer, useState } from "react"
import {
  getLabelQueue,
  imageUrl,
  referenceUrl,
  submitLabel,
  undoLabel,
  type FailureTagOption,
  type LabelQueue,
} from "@/lib/api"
import {
  balanceWarning,
  currentSample,
  currentVerdict,
  initialState,
  intentForKey,
  reduce,
  undoTarget,
  type Intent,
  type SessionState,
} from "@/lib/labelSession"
import { useAsync } from "@/lib/useAsync"
import { ErrorNote } from "@/components/ErrorNote"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { Textarea } from "@/components/ui/textarea"

/**
 * Blind labelling — the ground truth every threshold in this tool is fitted to.
 *
 * **No score is shown, and none is fetched.** That is the method, not a styling choice: a
 * verdict given while looking at `DINO 0.94` is anchored to the machine's opinion, and a
 * threshold fitted to anchored labels is circular reasoning that still looks rigorous. The
 * queue endpoint cannot carry a score, so this holds even if this file is rewritten.
 *
 * The other two invariants are in `lib/labelSession.ts`: the keymap that no arrow key can
 * reach a verdict through, and the separation of "go back and look" from "undo".
 */
export function Label() {
  const queue = useAsync(getLabelQueue)
  return queue.loading ? (
    <Skeleton className="h-96 w-full" />
  ) : queue.error ? (
    <ErrorNote error={queue.error} />
  ) : queue.data ? (
    <Session data={queue.data} />
  ) : null
}

/** Keyed on the fetched queue so a reload starts a genuinely fresh session. */
function Session({ data }: { data: LabelQueue }) {
  const [state, dispatch] = useReducer(reduce, initialState(data.queue, data.counts))
  const [committing, setCommitting] = useState(false)

  const run = useCallback(
    async (intent: Intent) => {
      const sample = currentSample(state)
      switch (intent.kind) {
        case "openTags":
          return dispatch({ type: "openTags" })
        case "cancelTags":
          return dispatch({ type: "cancelTags" })
        case "back":
          return dispatch({ type: "back" })
        case "accept":
        case "reject": {
          if (!sample || committing) return
          const verdict = intent.kind
          const failureTag = intent.kind === "reject" ? intent.tag : null
          setCommitting(true)
          dispatch({ type: "busy" })
          try {
            // Awaited before the next image renders: the verdict is on disk by the time
            // the human sees anything new. No batching, no save button, nothing to lose.
            const counts = await submitLabel(sample.sample_id, {
              verdict,
              failure_tag: failureTag,
              note: state.note,
            })
            dispatch({
              type: "committed",
              sampleId: sample.sample_id,
              given: { verdict, failureTag },
              counts,
            })
          } catch (err) {
            dispatch({ type: "failed", error: err instanceof Error ? err.message : String(err) })
          } finally {
            setCommitting(false)
          }
          return
        }
        case "undo": {
          const target = undoTarget(state)
          if (!target || committing) return
          setCommitting(true)
          dispatch({ type: "busy" })
          try {
            const counts = await undoLabel(target)
            dispatch({ type: "undone", sampleId: target, counts })
          } catch (err) {
            dispatch({ type: "failed", error: err instanceof Error ? err.message : String(err) })
          } finally {
            setCommitting(false)
          }
        }
      }
    },
    [state, committing],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // A note is prose. Typing "a texture artifact" into it must not accept the image —
      // this is the difference between an annoying UI and a corrupted corpus.
      const target = e.target as HTMLElement | null
      if (target?.tagName === "TEXTAREA" || target?.tagName === "INPUT") return
      // Modified keys belong to the browser: ⌘R is a reload, not a rejection.
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (committing) return

      const intent = intentForKey(e.key, state.panel, data.failure_tags)
      if (!intent) return
      e.preventDefault()
      void run(intent)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [run, state.panel, data.failure_tags, committing])

  const sample = currentSample(state)
  const already = currentVerdict(state)
  const warning = balanceWarning(state.counts)

  if (!sample) return <Complete state={state} />

  return (
    <section className="space-y-4">
      <Header state={state} />

      <p className="rounded-md border border-border bg-muted/40 p-3 text-xs text-muted-foreground">
        <span className="font-medium text-foreground">Candidate scores are not shown during labelling.</span>{" "}
        A verdict given with a score such as <span className="font-mono">DINO 0.94</span> in view
        is anchored to it, and a threshold fitted to anchored verdicts is circular. This screen
        receives no scores from the server.
      </p>

      {warning && <BalanceWarning minority={warning.minority} n={warning.n} total={
        (state.counts.verdicts.accept ?? 0) + (state.counts.verdicts.reject ?? 0)
      } />}

      <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
        <figure className="space-y-2">
          <img
            src={imageUrl(sample.sample_id)}
            alt="sample awaiting a verdict"
            className="w-full rounded-md border border-border object-contain"
          />
          {sample.prompt && (
            <figcaption className="font-mono text-xs text-muted-foreground">
              {sample.prompt}
            </figcaption>
          )}
        </figure>

        {sample.has_reference && (
          <figure className="space-y-1">
            <img
              src={referenceUrl(sample.sample_id)}
              alt="the reference photo"
              className="w-full rounded-md border border-border object-cover"
            />
            <figcaption className="text-xs text-muted-foreground">
              Reference image
            </figcaption>
          </figure>
        )}
      </div>

      {already && (
        <p className="rounded-md border border-border bg-muted/40 p-3 text-sm">
          You marked this <span className="font-semibold">{already.verdict}</span>
          {already.failureTag && <> · {already.failureTag}</>}. Judging it again replaces that
          verdict; the ledger keeps both.
        </p>
      )}

      {state.panel === "deciding" ? (
        <Deciding state={state} run={run} busy={committing} />
      ) : (
        <Tagging
          tags={data.failure_tags}
          note={state.note}
          onNote={(note) => dispatch({ type: "setNote", note })}
          run={run}
          busy={committing}
        />
      )}

      {state.error && (
        <ErrorNote
          error={state.error}
          title="That verdict was not recorded"
          hint="Nothing was saved. The same image is still shown, and the verdict can be given again."
        />
      )}
    </section>
  )
}

function Header({ state }: { state: SessionState }) {
  const { accept = 0, reject = 0 } = state.counts.verdicts
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-3">
      <h2 className="text-lg font-semibold">Blind labelling</h2>
      <p className="text-sm text-muted-foreground">
        <span className="font-mono">
          {state.index + 1} / {state.queue.length}
        </span>{" "}
        in this queue · {accept} accepted · {reject} rejected ·{" "}
        <span className="font-mono">{state.counts.labelled}</span> of{" "}
        <span className="font-mono">{state.counts.samples}</span> labelled
      </p>
    </div>
  )
}

function Deciding({
  state,
  run,
  busy,
}: {
  state: SessionState
  run: (intent: Intent) => void
  busy: boolean
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button onClick={() => run({ kind: "accept" })} disabled={busy}>
        Accept <Key>A</Key>
      </Button>
      <Button variant="destructive" onClick={() => run({ kind: "openTags" })} disabled={busy}>
        Reject <Key>R</Key>
      </Button>
      <span className="mx-1 h-5 w-px bg-border" />
      <Button
        variant="ghost"
        size="sm"
        onClick={() => run({ kind: "back" })}
        disabled={busy || state.index === 0}
      >
        Back <Key>←</Key>
      </Button>
      <Button
        variant="ghost"
        size="sm"
        onClick={() => run({ kind: "undo" })}
        disabled={busy || undoTarget(state) === null}
      >
        Undo last <Key>U</Key>
      </Button>
    </div>
  )
}

function Tagging({
  tags,
  note,
  onNote,
  run,
  busy,
}: {
  tags: FailureTagOption[]
  note: string
  onNote: (note: string) => void
  run: (intent: Intent) => void
  busy: boolean
}) {
  return (
    <div className="space-y-3">
      <p className="text-sm font-medium">
        {tags.length ? "What was wrong?" : "Reject this image?"}
      </p>
      {/* A project may declare no reject vocabulary — `failure_tags: []` in the config,
          which is the honest shape for a corpus whose verdicts come from ratings. Say so
          rather than showing a "what was wrong?" prompt with nothing under it. */}
      {tags.length === 0 && (
        <p className="max-w-prose text-xs text-muted-foreground">
          This project declares no reject reasons, so a rejection records the verdict
          alone. Add <span className="font-mono">labels.failure_tags</span> to{" "}
          <span className="font-mono">lensguard.yaml</span> to group rejections in the
          failure pool.
        </p>
      )}
      <div className="flex flex-col gap-2">
        {tags.map((tag, i) => (
          <Button
            key={tag.value}
            variant="outline"
            className="justify-start"
            disabled={busy}
            onClick={() => run({ kind: "reject", tag: tag.value })}
          >
            {/* Past the ninth there is no key — see intentForKey. The button still works. */}
            {i < 9 ? <Key>{i + 1}</Key> : <span className="mr-2 w-6" />}
            {tag.label}
            {tag.hint && <span className="ml-2 text-muted-foreground">— {tag.hint}</span>}
          </Button>
        ))}
        {/* A labeller whose reason is not on the list must not be pushed into the nearest
            bucket: a wrong tag is worse than no tag, because the failure pool is read as
            evidence of what the dataset is missing. */}
        <Button
          variant="outline"
          className="justify-start text-muted-foreground"
          disabled={busy}
          onClick={() => run({ kind: "reject", tag: null })}
        >
          <Key>0</Key>
          Reject without a reason
        </Button>
      </div>

      <div className="space-y-1">
        <label htmlFor="label-note" className="text-sm font-medium">
          Note <span className="font-normal text-muted-foreground">(optional)</span>
        </label>
        <Textarea
          id="label-note"
          value={note}
          onChange={(e) => onNote(e.target.value)}
          placeholder="Optional note: what should change in this image."
          rows={2}
        />
        <p className="text-xs text-muted-foreground">
          Saved together with the verdict.
        </p>
      </div>

      <Button variant="ghost" size="sm" onClick={() => run({ kind: "cancelTags" })} disabled={busy}>
        Cancel <Key>Esc</Key>
      </Button>
    </div>
  )
}

function BalanceWarning({
  minority,
  n,
  total,
}: {
  minority: string
  n: number
  total: number
}) {
  return (
    <div className="space-y-2 rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
      <p>
        <span className="font-semibold">
          Only {n} of {total} samples were {minority}ed.
        </span>{" "}
        A threshold cannot be fitted from this balance.
      </p>
      <p className="text-muted-foreground">
        The two remedies are <span className="font-medium text-foreground">not</span>{" "}
        equivalent:
      </p>
      <ul className="ml-4 list-disc space-y-1 text-muted-foreground">
        <li>
          <span className="font-medium text-foreground">Continue labelling:</span> the corpus
          stays representative of production.
        </li>
        <li>
          <span className="font-medium text-foreground">Sample harder cases:</span> a threshold
          becomes fittable, but the corpus no longer matches the production distribution, so
          the resulting false-positive rate will not transfer.
        </li>
      </ul>
    </div>
  )
}

function Complete({ state }: { state: SessionState }) {
  const { accept = 0, reject = 0 } = state.counts.verdicts
  const nothingToDo = state.queue.length === 0
  return (
    <section className="space-y-3">
      <h2 className="text-lg font-semibold">
        {nothingToDo ? "All samples have a verdict" : "Labelling complete"}
      </h2>
      <p className="text-sm text-muted-foreground">
        {nothingToDo ? (
          <>
            Every sample in this project has a verdict, so none remains to be labelled.
          </>
        ) : (
          <>
            <span className="font-mono">{state.counts.labelled}</span> labelled — {accept}{" "}
            accepted, {reject} rejected.
          </>
        )}
      </p>
      <p className="text-sm text-muted-foreground">
        Next: <span className="font-mono">lensguard bake-off</span>
      </p>
    </section>
  )
}

function Key({ children }: { children: React.ReactNode }) {
  return (
    <kbd className="mr-2 rounded border border-border bg-muted px-1.5 py-0.5 font-mono text-xs opacity-70">
      {children}
    </kbd>
  )
}
