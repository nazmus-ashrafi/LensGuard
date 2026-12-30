import { useCallback, useEffect, useRef, useState } from "react"
import {
  ApiError,
  getLabelQueue,
  submitLabel,
  type LabelQueue,
} from "@/lib/api"
import { intentForKey, progressPercent, type Intent } from "@/lib/labelSession"
import { useAsync } from "@/lib/useAsync"
import { ErrorNote } from "@/components/ErrorNote"
import { Check, ChevronLeft, ChevronRight, EyeOff, LoaderCircle, X } from "lucide-react"
import { HeaderActions } from "@/components/Layout"
import { ImagePair, Prompt } from "@/components/ImagePair"
import { Help } from "@/components/Help"
import { LabelList, VerdictLabel } from "@/components/LabelList"
import { Skeleton } from "@/components/ui/skeleton"

export function Label() {
  const queue = useAsync(getLabelQueue)
  return queue.loading ? (
    <div role="status" className="space-y-2">
      <p className="text-sm text-muted-foreground">Reading images and verdicts from the project…</p>
      <Skeleton className="h-96 w-full" />
    </div>
  ) : queue.error ? (
    <ErrorNote error={queue.error} />
  ) : queue.data ? (
    <Session data={queue.data} />
  ) : null
}

const statusDelayMs = 400

function DelayedStatus({ message }: { message: string }) {
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    const timer = window.setTimeout(() => setVisible(true), statusDelayMs)
    return () => window.clearTimeout(timer)
  }, [])

  return visible ? (
    <div role="status" className="pointer-events-none fixed bottom-4 left-1/2 z-10 flex -translate-x-1/2 items-center gap-2 rounded-xl border bg-card px-4 py-2 text-sm whitespace-nowrap shadow-md">
      <LoaderCircle aria-hidden="true" size={16} className="motion-safe:animate-spin" />
      {message}
    </div>
  ) : null
}

function Session({ data }: { data: LabelQueue }) {
  const [state, setState] = useState(data)
  const [action, setAction] = useState<Intent["kind"] | null>(null)
  const busy = action !== null
  const [error, setError] = useState<{ title: string; message: string } | null>(null)
  const pending = useRef(false)
  const [imageReady, setImageReady] = useState(false)
  const [referenceReady, setReferenceReady] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const sample = state.sample
  const ready = imageReady && (!sample?.has_reference || referenceReady) && !loadError

  const run = useCallback(
    async (intent: Intent) => {
      if (!sample || pending.current) return
      if (intent.kind === "select") {
        if (intent.index < 0 || intent.index >= state.counts.samples || intent.index === state.index) return
      } else if (state.locked || !ready) return

      pending.current = true
      setAction(intent.kind)
      setError(null)
      try {
        const page = intent.kind === "select"
          ? await getLabelQueue(intent.index)
          : await submitLabel(sample.sample_id, { verdict: intent.kind })
        if (page.sample?.sample_id !== sample.sample_id) {
          setImageReady(false)
          setReferenceReady(false)
          setLoadError(null)
        }
        setState(page)
      } catch (err) {
        if (err instanceof ApiError && err.status === 409) {
          setState({ ...state, locked: true, lock_reason: err.message })
          return
        }
        setError({
          title: intent.kind === "select" ? "Could not open this image" : "Could not confirm the saved verdict",
          message: err instanceof Error ? err.message : String(err),
        })
      } finally {
        pending.current = false
        setAction(null)
      }
    },
    [sample, state, ready],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing || document.querySelector('[role="dialog"]')) return
      const target = e.target as HTMLElement | null
      if (target?.isContentEditable || target?.closest?.("header")) return
      if (target?.tagName === "TEXTAREA" || target?.tagName === "INPUT") return
      // Modified keys belong to the browser: ⌘R is a reload, not a rejection.
      if (e.metaKey || e.ctrlKey || e.altKey) return

      const intent = intentForKey(e.key, state.index)
      if (!intent) return
      // A held key must never judge the next image after the first write completes.
      if (e.repeat && (intent.kind === "accept" || intent.kind === "reject")) return
      e.preventDefault()
      void run(intent)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [run, state.index])

  if (!sample) return <p>No images are available for labelling.</p>
  const verdict = state.images[state.index % state.page_size].verdict
  const complete = state.counts.labelled === state.counts.samples

  const { labelled, samples } = state.counts
  const noun = sample.has_reference ? "Pair" : "Image"
  const waiting = busy || (!ready && !loadError)
  const saving = action === "accept" || action === "reject"
  return (
    <section className="space-y-4" aria-busy={waiting}>
      <HeaderActions>
        <div className="flex w-full items-center justify-center gap-4 text-sm font-semibold tabular-nums" aria-live="polite">
          <span>{labelled} of {samples} labelled</span>
          <progress aria-label="Images labelled" value={labelled} max={samples}
            className="h-2 w-[min(24vw,11.5rem)] appearance-none overflow-hidden rounded-full bg-muted accent-primary [&::-moz-progress-bar]:bg-primary [&::-webkit-progress-bar]:bg-muted [&::-webkit-progress-value]:bg-primary" />
          <span className="sr-only">{progressPercent(state.counts)}%</span>
        </div>
      </HeaderActions>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="flex items-center gap-1 text-sm font-semibold text-silver-ink">
            <EyeOff size={16} /> Blind labelling
            <Help title="blind labelling">
              <p>Candidate scores and file names are not shown during labelling. This keeps human judgements independent.</p>
              {state.label_order === "random" && <p>Images appear in a random order, drawn once when the project was prepared.</p>}
              <p>{state.counts.verdicts.accept ?? 0} accepted · {state.counts.verdicts.reject ?? 0} rejected</p>
            </Help>
          </span>
          <strong className="text-lg tabular-nums" aria-live="polite">{noun} {state.index + 1} of {samples}</strong>
        </div>
        <div className="flex items-center gap-1.5">
          <LabelList state={state} busy={busy} select={index => run({ kind: "select", index })} />
          {([-1, 1] as const).map(step => (
            <button key={step} className="grid size-11 place-items-center rounded-xl border bg-card hover:bg-muted transition-opacity disabled:opacity-40 disabled:delay-300"
              disabled={busy || state.index + step < 0 || state.index + step >= samples}
              aria-keyshortcuts={step < 0 ? "ArrowLeft" : "ArrowRight"}
              aria-label={step < 0 ? "Previous image" : "Next image"}
              onClick={() => run({ kind: "select", index: state.index + step })}>
              {step < 0 ? <ChevronLeft size={18} /> : <ChevronRight size={18} />}
            </button>
          ))}
        </div>
      </div>
      {state.locked ? (
        <p role="status" className="rounded-xl border bg-card p-3">
          <strong>Project locked.</strong> {state.lock_reason}
        </p>
      ) : complete && (
        <p role="status" className="rounded-xl border border-emerald-600/50 bg-emerald-500/5 p-3">
          <strong>Labelling complete</strong> · Review any image to change its verdict, or run{" "}
          <code className="font-semibold">lensguard bake-off</code>.
        </p>
      )}
      {state.criterion && (
        <p id="criterion" className="mb-2 whitespace-pre-line text-base">
          <span className="font-semibold text-caption">Criterion:</span> {state.criterion}
        </p>
      )}
      <h1 className="mb-5 text-2xl font-bold tracking-tight sm:text-[1.7rem]">
        {sample.prompt ? <Prompt text={sample.prompt} />
          : state.locked ? sample.sample_id : `Image ${state.index + 1}`}
      </h1>
      <ImagePair id={sample.sample_id} reference={sample.has_reference}
        onReady={name => name === "Output" ? setImageReady(true) : setReferenceReady(true)}
        onFailure={name => setLoadError(name)} />
      {loadError && !state.locked && (
        <p className="text-center">
          Restart <code className="font-semibold">lensguard label</code> to see which file is missing or has changed.
          If it names none, the browser cannot display the image format.
        </p>
      )}
      {state.locked ? (
        <p className="text-center" aria-live="polite"><VerdictLabel verdict={verdict} /></p>
      ) : (
        <div className="mx-auto grid max-w-[28rem] grid-cols-2 gap-3 pt-2 sm:gap-4">
          {(["accept", "reject"] as const).map(kind => (
            <button key={kind} disabled={busy || !ready} onClick={() => run({ kind })}
              aria-pressed={verdict === kind} aria-keyshortcuts={kind[0]}
              className={`flex min-h-[3.375rem] items-center gap-1 rounded-xl border bg-card px-2 font-semibold transition-opacity disabled:opacity-50 disabled:delay-300 sm:gap-3 sm:px-5 ${
                kind === "accept"
                  ? "hover:border-emerald-500 hover:bg-emerald-500/10 aria-pressed:border-emerald-500 aria-pressed:bg-emerald-500/15 aria-pressed:ring-1 aria-pressed:ring-emerald-500"
                  : "hover:border-red-400 hover:bg-red-500/10 aria-pressed:border-red-400 aria-pressed:bg-red-500/15 aria-pressed:ring-1 aria-pressed:ring-red-400"
              }`}>
              {kind === "accept" ? <Check className="text-emerald-700 dark:text-emerald-300" /> : <X className="text-red-700 dark:text-red-300" />}
              <span className="text-left leading-tight">
                {kind === "accept" ? "Accept" : "Reject"}
                {verdict === kind && <span className="block text-xs font-medium">Saved</span>}
              </span>
              <kbd className="ml-auto rounded-md border border-silver-edge bg-silver px-1.5 font-sans text-sm text-silver-ink">{kind === "accept" ? "A" : "R"}</kbd>
            </button>
          ))}
        </div>
      )}
      {waiting && <DelayedStatus message={saving ? "Saving verdict…" : `Opening ${noun.toLowerCase()}…`} />}
      {error && <ErrorNote title={error.title} error={error.message} hint="Reload to check the saved verdict." />}
      <div className="mt-6 flex items-center justify-center border-t pt-3 text-sm text-muted-foreground">
        ← →　Previous / next {noun.toLowerCase()}
        <Help title="keyboard shortcuts">
          {!state.locked && <p>A accept · R reject</p>}
          {!state.locked && verdict && <p>Choosing a new verdict replaces the saved one.</p>}
          <p>← previous · → next</p>
          <p>In the queue, ↑ and ↓ browse images. ← and → change pages. Enter opens a pair. Esc closes the queue.</p>
        </Help>
      </div>
    </section>
  )
}
