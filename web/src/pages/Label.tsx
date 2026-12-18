import { useCallback, useEffect, useRef, useState } from "react"
import {
  getLabelQueue,
  imageUrl,
  referenceUrl,
  submitLabel,
  type LabelQueue,
} from "@/lib/api"
import { balanceWarning, intentForKey, type Intent } from "@/lib/labelSession"
import { useAsync } from "@/lib/useAsync"
import { ErrorNote } from "@/components/ErrorNote"
import { Button } from "@/components/ui/button"
import { LabelList } from "@/components/LabelList"
import { Skeleton } from "@/components/ui/skeleton"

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

function Session({ data }: { data: LabelQueue }) {
  const [state, setState] = useState(data)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<{ title: string; message: string } | null>(null)
  const pending = useRef(false)
  const sample = state.sample
  const [imageReady, setImageReady] = useState(false)
  const [referenceReady, setReferenceReady] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const ready = imageReady && (!sample?.has_reference || referenceReady) && !loadError

  const run = useCallback(
    async (intent: Intent) => {
      if (!sample || pending.current) return
      if (intent.kind === "select") {
        if (intent.index < 0 || intent.index >= state.counts.samples || intent.index === state.index) return
      } else if (state.locked || !ready) return

      pending.current = true
      setBusy(true)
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
        setError({
          title: intent.kind === "select" ? "Could not open this image" : "That verdict was not recorded",
          message: err instanceof Error ? err.message : String(err),
        })
      } finally {
        pending.current = false
        setBusy(false)
      }
    },
    [sample, state, ready],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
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

  const warning = balanceWarning(state.counts)
  if (!sample) return <p>No images are available for labelling.</p>
  const verdict = state.images[state.index % state.page_size].verdict
  const complete = state.counts.labelled === state.counts.samples

  return (
    <section className="space-y-4">
      <Header state={state} />

      <p className="text-sm text-muted-foreground">
        Candidate scores are not shown during labelling. This keeps human judgements independent.
      </p>

      {state.locked ? <p>{state.lock_reason}</p> : complete && <Complete state={state} />}

      {warning && <BalanceWarning minority={warning.minority} n={warning.n} total={
        (state.counts.verdicts.accept ?? 0) + (state.counts.verdicts.reject ?? 0)
      } />}

      <div className="grid items-start gap-5 md:grid-cols-[14rem_minmax(0,1fr)]">
        <LabelList state={state} busy={busy} select={(index) => run({ kind: "select", index })} />
        <div className="min-w-0 space-y-4" aria-busy={busy}>
          <div className="flex flex-wrap items-baseline justify-between gap-2" aria-live="polite">
            <h3 className="break-all font-mono text-sm font-medium">{sample.sample_id}</h3>
            {verdict && <span className="text-sm">Current verdict · {verdict}</span>}
          </div>
          <div key={sample.sample_id} className={sample.has_reference
            ? "grid items-start gap-3 sm:grid-cols-[2fr_1fr]"
            : ""}>
            <figure className="space-y-2">
              <img
                src={imageUrl(sample.sample_id)}
                alt="Image for review"
                onLoad={() => setImageReady(true)}
                onError={() => setLoadError("Image could not be loaded.")}
                className="max-h-[46svh] w-full rounded-md border border-border bg-card object-contain"
              />
              {sample.prompt && <figcaption className="text-sm">{sample.prompt}</figcaption>}
            </figure>

            {sample.has_reference && (
              <figure className="space-y-1">
                <img
                  src={referenceUrl(sample.sample_id)}
                  alt="Reference"
                  onLoad={() => setReferenceReady(true)}
                  onError={() => setLoadError("Reference image could not be loaded.")}
                  className="max-h-[32svh] w-full rounded-md border border-border bg-card object-contain"
                />
                <figcaption className="text-xs text-muted-foreground">Reference image</figcaption>
              </figure>
            )}
          </div>

          {loadError ? (
            <p role="alert">{loadError} Check the project files and reload.</p>
          ) : !ready && (
            <p role="status">{imageReady ? "Loading the reference image…" : "Loading the image…"}</p>
          )}
          {!state.locked && <Deciding run={run} busy={busy || !ready} />}
          {error && <ErrorNote title={error.title} error={error.message} hint="Reload to check the saved verdict." />}
        </div>
      </div>
    </section>
  )
}

function Header({ state }: { state: LabelQueue }) {
  const { accept = 0, reject = 0 } = state.counts.verdicts
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-3">
      <h2 className="text-lg font-semibold">Blind labelling</h2>
      <p className="text-sm text-muted-foreground">
        <span className="font-mono">
          {state.index + 1} / {state.counts.samples}
        </span>{" "}
        in this queue · {accept} accepted · {reject} rejected ·{" "}
        <span className="font-mono">{state.counts.labelled}</span> of{" "}
        <span className="font-mono">{state.counts.samples}</span> labelled
      </p>
    </div>
  )
}

function Deciding({
  run,
  busy,
}: {
  run: (intent: Intent) => void
  busy: boolean
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button onClick={() => run({ kind: "accept" })} disabled={busy}>
        Accept <Key>A</Key>
      </Button>
      <Button variant="destructive" onClick={() => run({ kind: "reject" })} disabled={busy}>
        Reject <Key>R</Key>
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

function Complete({ state }: { state: LabelQueue }) {
  return (
    <section className="space-y-3">
      <h2 className="text-lg font-semibold">Labelling complete</h2>
      <p>{state.counts.labelled} images labelled.</p>
      <code>lensguard bake-off</code>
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
