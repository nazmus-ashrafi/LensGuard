import { useState } from "react"
import { submitVerdict, type CalibrationReport, type Scores } from "@/lib/api"
import { FAILURE_VECTORS, DEFAULT_FAILURE_VECTOR } from "@/lib/constants"
import { ScoreHUD } from "@/components/evaluation/ScoreHUD"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"

/**
 * Judge first. Then see what the machine thought.
 *
 * **The scores are hidden until the visitor decides, and that is the method, not a flourish.**
 * A verdict given while `DINO 0.94` is on screen is anchored to the machine's opinion, and a
 * threshold later fitted to anchored labels is circular — it would look rigorous and mean
 * nothing. Hiding them keeps every live verdict eligible as evidence for a future derivation,
 * which is exactly what this corpus is short of (16 accepts total, 5 held out).
 *
 * It is also the best moment in the product. You judge the image, then the gate tells you
 * what it would have said, and when the two disagree you have experienced the whole thesis on
 * your own image instead of reading it in a table.
 *
 * `scoresWereBlind` reports what was actually on screen. It is derived from whether a verdict
 * already existed when this one was given — never hard-coded to `true`, because the column
 * exists precisely so a future derivation can trust it.
 */
export function VerdictPanel({
  assetId,
  scores,
  report,
}: {
  assetId: string
  scores: Scores
  report: CalibrationReport | null
}) {
  const [verdict, setVerdict] = useState<"ACCEPT" | "REJECT" | null>(null)
  const [rejecting, setRejecting] = useState(false)
  const [vector, setVector] = useState(DEFAULT_FAILURE_VECTOR)
  const [note, setNote] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const decided = verdict !== null

  async function record(v: "ACCEPT" | "REJECT", failureVector?: string) {
    setBusy(true)
    setError(null)
    try {
      await submitVerdict({
        assetId,
        verdict: v,
        failureVector,
        note: note.trim() || undefined,
        // True only because nothing above has revealed a score yet. If the reveal ever moves
        // before the decision, this must move with it.
        scoresWereBlind: !decided,
      })
      setVerdict(v)
      setRejecting(false)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  // What the gate would have said — computed only after a verdict exists, so nothing can
  // leak it into the decision.
  const agreement = (() => {
    if (!decided || !report) return null
    const thresholds = report.thresholds ?? {}
    const gated = (report.gated_metrics ?? []) as ("clip" | "dino")[]
    const measured = gated.filter((m) => typeof scores[m] === "number")
    if (measured.length === 0) return null
    const gatePassed = measured.every((m) => (scores[m] as number) >= thresholds[m])
    return { gatePassed, agrees: gatePassed === (verdict === "ACCEPT") }
  })()

  if (!decided) {
    return (
      <section className="space-y-4 rounded-md border border-border p-4">
        <div className="space-y-1">
          <h3 className="text-base font-semibold">Your turn: is this good enough to ship?</h3>
          <p className="text-sm text-muted-foreground">
            <span className="font-medium text-foreground">
              The scores are hidden until you decide.
            </span>{" "}
            A verdict made while looking at <code className="text-xs">DINO 0.94</code> is
            anchored to the machine's opinion, and a threshold fitted to anchored judgements is
            circular. Judge the image, then see what the metrics said.
          </p>
        </div>

        {!rejecting ? (
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => void record("ACCEPT")} disabled={busy}>
              Accept
            </Button>
            <Button variant="destructive" onClick={() => setRejecting(true)} disabled={busy}>
              Reject
            </Button>
          </div>
        ) : (
          <div className="space-y-3">
            <p className="text-sm font-medium">What was wrong with it?</p>
            <RadioGroup value={vector} onValueChange={setVector} className="gap-2">
              {FAILURE_VECTORS.map((v) => (
                <label key={v.value} htmlFor={`v-${v.value}`} className="flex cursor-pointer items-start gap-2">
                  <RadioGroupItem value={v.value} id={`v-${v.value}`} className="mt-0.5" />
                  <span className="text-sm">{v.label}</span>
                </label>
              ))}
            </RadioGroup>
            <Textarea
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Anything specific? e.g. the surface looks like snow mixed with asphalt"
              rows={2}
            />
            <p className="text-xs text-muted-foreground">
              Notes are the most useful thing here: a tag says which bucket, a note says what a
              photographer should actually shoot.
            </p>
            <div className="flex gap-2">
              <Button variant="destructive" onClick={() => void record("REJECT", vector)} disabled={busy}>
                {busy ? "Recording…" : "Confirm rejection"}
              </Button>
              <Button variant="ghost" onClick={() => setRejecting(false)} disabled={busy}>
                Back
              </Button>
            </div>
          </div>
        )}

        {error && <p className="text-sm text-destructive">Couldn't record that: {error}</p>}
      </section>
    )
  }

  return (
    <section className="space-y-4">
      <div className="rounded-md border border-border p-4">
        <p className="text-sm">
          You said{" "}
          <span className={verdict === "ACCEPT" ? "font-semibold text-emerald-600 dark:text-emerald-400" : "font-semibold text-destructive"}>
            {verdict === "ACCEPT" ? "accept" : "reject"}
          </span>
          {verdict === "REJECT" && <span className="text-muted-foreground"> — {vector}</span>}.
          {agreement && (
            <>
              {" "}The gate would have{" "}
              <span className={agreement.gatePassed ? "text-emerald-600 dark:text-emerald-400" : "text-destructive"}>
                {agreement.gatePassed ? "passed" : "failed"}
              </span>{" "}
              it —{" "}
              <span className={agreement.agrees ? "text-muted-foreground" : "font-semibold text-amber-600 dark:text-amber-400"}>
                {agreement.agrees ? "it agreed with you" : "it disagreed with you"}
              </span>
              .
            </>
          )}
        </p>
        {agreement && !agreement.agrees && (
          <p className="mt-2 text-xs text-muted-foreground">
            This is the disagreement the calibration page measures at scale: on the held-out
            split the gate and a human parted company often enough that its Youden's J came out
            below zero — no better than chance. Which is why it measures and does not decide.
          </p>
        )}
      </div>

      <ScoreHUD scores={scores} report={report} />
    </section>
  )
}
