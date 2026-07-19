import { useCallback, useEffect, useState } from "react"
import {
  getCalibrationQueue,
  getDataset,
  submitCalibrationLabel,
  type CalibrationSample,
} from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { FAILURE_VECTORS } from "@/lib/constants"
import { ErrorNote } from "@/components/ErrorNote"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"

/**
 * Blind labelling — the ground truth the gate's thresholds are fitted to.
 *
 * **No score is shown or fetched anywhere on this page.** That is the method, not a
 * styling choice: a verdict made while looking at `DINO 0.83` is anchored to the
 * machine's opinion, and a threshold derived from anchored labels is fitted to the
 * model's view of itself — circular reasoning that would still look rigorous.
 *
 * Dev-only. The route is not registered in the deployed bundle (see App.tsx).
 */
export function Calibrate() {
  const queue = useAsync(getCalibrationQueue)
  const dataset = useAsync(getDataset)

  const [index, setIndex] = useState(0)
  const [rejecting, setRejecting] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [counts, setCounts] = useState({ accept: 0, reject: 0 })

  const samples: CalibrationSample[] = queue.data ?? []
  const sample = samples[index]
  const subjectReference = dataset.data?.[0]?.url

  const label = useCallback(
    async (verdict: "ACCEPT" | "REJECT", failureVector?: string) => {
      if (!sample || busy) return
      setBusy(true)
      setError(null)
      try {
        await submitCalibrationLabel({ sampleId: sample.sample_id, verdict, failureVector })
        setCounts((c) => ({ ...c, [verdict.toLowerCase()]: c[verdict === "ACCEPT" ? "accept" : "reject"] + 1 }))
        setRejecting(false)
        setIndex((i) => i + 1)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        setBusy(false)
      }
    },
    [sample, busy],
  )

  // Keyboard first: this is 100 images, and reaching for the mouse each time is the
  // difference between a 10-minute pass and an hour of it.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (busy || !sample) return
      const key = e.key.toLowerCase()
      if (key === "escape") return setRejecting(false)
      if (!rejecting) {
        if (key === "a") void label("ACCEPT")
        if (key === "r") setRejecting(true)
        return
      }
      const n = Number.parseInt(key, 10)
      if (n >= 1 && n <= FAILURE_VECTORS.length) void label("REJECT", FAILURE_VECTORS[n - 1].value)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [busy, sample, rejecting, label])

  if (queue.loading || dataset.loading) return <Skeleton className="h-96 w-full" />
  if (queue.error) return <ErrorNote error={queue.error} />

  const done = counts.accept + counts.reject
  if (!sample) {
    return (
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Labelling complete</h2>
        <p className="text-sm text-muted-foreground">
          {samples.length === 0
            ? "Nothing left to label — the queue is empty."
            : `Labelled ${done} samples this session: ${counts.accept} accepted, ${counts.reject} rejected.`}
        </p>
        <p className="text-sm text-muted-foreground">
          Check both classes are populated in both splits before deriving — a threshold
          fitted to one class is not a threshold.
        </p>
      </section>
    )
  }

  return (
    <section className="space-y-4">
      <div className="flex items-baseline justify-between gap-4">
        <h2 className="text-lg font-semibold">Blind labelling</h2>
        <p className="text-sm text-muted-foreground">
          {index + 1} of {samples.length} · {counts.accept} accepted · {counts.reject} rejected
        </p>
      </div>

      <p className="rounded-md border border-border bg-muted/40 p-2 text-xs text-muted-foreground">
        Scores are deliberately hidden. Judge only what you can see — a verdict influenced by
        the machine's number would make the derived threshold circular.
      </p>

      <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
        <figure className="space-y-2">
          <img
            src={sample.image_url}
            alt="sample to judge"
            className="w-full rounded-md border border-border object-contain"
          />
          <figcaption className="text-sm">
            <span className="text-muted-foreground">Prompt:</span> {sample.prompt}
            <span className="ml-2 rounded bg-muted px-1.5 py-0.5 text-xs">{sample.mode}</span>
          </figcaption>
        </figure>

        <div className="space-y-3">
          {subjectReference && (
            <figure>
              <img
                src={subjectReference}
                alt="the real product"
                className="w-full rounded-md border border-border object-cover"
              />
              <figcaption className="mt-1 text-xs text-muted-foreground">
                The real product — is the image still recognisably this?
              </figcaption>
            </figure>
          )}
          {sample.source_url && (
            <figure>
              <img
                src={sample.source_url}
                alt="edited from"
                className="w-full rounded-md border border-border object-cover"
              />
              <figcaption className="mt-1 text-xs text-muted-foreground">Edited from this photo.</figcaption>
            </figure>
          )}
        </div>
      </div>

      {!rejecting ? (
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={() => void label("ACCEPT")} disabled={busy}>
            Accept <kbd className="ml-2 text-xs opacity-70">A</kbd>
          </Button>
          <Button variant="destructive" onClick={() => setRejecting(true)} disabled={busy}>
            Reject <kbd className="ml-2 text-xs opacity-70">R</kbd>
          </Button>
        </div>
      ) : (
        <div className="space-y-2">
          <p className="text-sm font-medium">What was wrong?</p>
          <div className="flex flex-col gap-2">
            {FAILURE_VECTORS.map((v, i) => (
              <Button
                key={v.value}
                variant="outline"
                className="justify-start"
                disabled={busy}
                onClick={() => void label("REJECT", v.value)}
              >
                <kbd className="mr-2 text-xs opacity-70">{i + 1}</kbd>
                {v.label}
              </Button>
            ))}
          </div>
          <Button variant="ghost" size="sm" onClick={() => setRejecting(false)}>
            Cancel <kbd className="ml-2 text-xs opacity-70">Esc</kbd>
          </Button>
        </div>
      )}

      {error && <ErrorNote error={error} title="Couldn't record that label" hint="Nothing was saved — try again." />}
    </section>
  )
}
