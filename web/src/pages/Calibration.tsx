import {
  getCalibrationCorpus,
  getCalibrationReport,
  type Rate,
  type SplitResult,
} from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { ErrorNote } from "@/components/ErrorNote"
import { Skeleton } from "@/components/ui/skeleton"
import { SeparationPlot } from "@/components/evaluation/SeparationPlot"
import { CorpusGallery } from "@/components/evaluation/CorpusGallery"
import { METRICS } from "@/lib/constants"

/**
 * How the bar was set — and why it is not being enforced.
 *
 * Every number here is read from the frozen artifact, never recomputed in the browser: a
 * page that re-derives what it displays can drift from what was actually shipped, and then
 * the product and its own record disagree about what was measured.
 */

/** A proportion with its interval. The width is the point at n=5, so it gets equal weight. */
function RateCell({ rate }: { rate: Rate }) {
  if (rate.estimate === null) return <span className="text-muted-foreground">n/a</span>
  return (
    <div className="space-y-1">
      <span className="font-mono text-sm tabular-nums">{(rate.estimate * 100).toFixed(0)}%</span>
      <div className="text-xs text-muted-foreground">
        95% CI {(rate.ci_low * 100).toFixed(0)}–{(rate.ci_high * 100).toFixed(0)}%
        <span className="opacity-70"> · n={rate.n}</span>
      </div>
      {/* The interval drawn, so its width is physically obvious rather than something the
          reader has to compute from two numbers. */}
      <div className="relative h-1 w-full max-w-[140px] rounded bg-muted">
        <div
          className="absolute h-1 rounded bg-foreground/40"
          style={{
            left: `${rate.ci_low * 100}%`,
            width: `${Math.max(1, (rate.ci_high - rate.ci_low) * 100)}%`,
          }}
        />
      </div>
    </div>
  )
}

function ResultRow({
  label,
  cal,
  held,
}: {
  label: string
  cal: Rate
  held: Rate
}) {
  return (
    <tr className="border-t border-border align-top">
      <td className="py-3 pr-4 text-sm">{label}</td>
      <td className="py-3 pr-4">
        <RateCell rate={cal} />
      </td>
      <td className="py-3">
        <RateCell rate={held} />
      </td>
    </tr>
  )
}

export function Calibration() {
  const report = useAsync(getCalibrationReport)
  // Fetched alongside the artifact, not derived from it: the corpus carries the recorded
  // facts (image, prompt, tag) that the artifact deliberately omits.
  const corpus = useAsync(getCalibrationCorpus)

  if (report.loading) return <Skeleton className="h-96 w-full" />
  if (report.error) return <ErrorNote error={report.error} />
  if (!report.data) {
    return (
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Calibration</h2>
        <p className="text-sm text-muted-foreground">
          No derivation has been run yet, so there are no thresholds to show.
        </p>
      </section>
    )
  }

  const r = report.data
  const cal: SplitResult = r.calibration
  const held: SplitResult = r.heldout

  return (
    <section className="space-y-8">
      <header className="space-y-2">
        <h2 className="text-lg font-semibold">How the bar was set</h2>
        <p className="text-sm text-muted-foreground">
          A threshold nobody can trace back to a judgement is just a constant in a config file.
          So every image in a {cal.n + held.n}-sample corpus was labelled{" "}
          <span className="font-medium text-foreground">blind</span> — the labeller never saw a
          score, because a verdict made while looking at <code className="text-xs">DINO 0.83</code>{" "}
          is anchored to the machine's opinion, and a threshold fitted to anchored labels is
          circular reasoning that still looks rigorous.
        </p>
      </header>

      {/* The decision, stated before the evidence rather than buried under it. */}
      {!r.promoted && (
        <div className="space-y-3 rounded-md border border-amber-500/40 bg-amber-500/5 p-4">
          <h3 className="text-base font-semibold">🔴 The gate is not enforced</h3>
          <p className="text-sm">
            Held-out Youden's J came out at{" "}
            <span className="font-mono font-semibold">{held.youden_j?.toFixed(3)}</span>. J is
            sensitivity + specificity − 1, so{" "}
            <span className="font-medium">zero means no discrimination at all</span> — and this is
            below zero. On images it had never seen, this gate does not separate good from bad.
          </p>
          <p className="text-sm">
            Accuracy would have flattered it. Because the corpus is{" "}
            {((held.majority_baseline_agreement ?? 0) * 100).toFixed(0)}% rejects, a rule that
            simply answered REJECT every time would score{" "}
            {((held.majority_baseline_agreement ?? 0) * 100).toFixed(0)}% agreement. That is why J
            is quoted here and not accuracy.
          </p>
          <p className="text-sm">
            <span className="font-medium">We did not re-tune the thresholds to fix this.</span>{" "}
            Re-fitting after seeing the held-out result is exactly the self-deception a held-out
            split exists to prevent. The scores are computed and shown on every generation; the
            verdict is withheld until a derivation actually validates.
          </p>
        </div>
      )}

      <div className="space-y-3">
        <h3 className="text-base font-semibold">Does either metric separate the classes?</h3>
        <p className="text-sm text-muted-foreground">
          This is the question a threshold cannot answer for itself. Both plots show the
          calibration split — the data the thresholds were fitted to, i.e. the metrics' best case.
        </p>
        {(r.gated_metrics as ("clip" | "dino")[]).map((metric) => {
          const meta = METRICS.find((m) => m.key === metric)
          return (
            <div key={metric} className="space-y-1 rounded-md border border-border p-4">
              <div className="flex flex-wrap items-baseline gap-x-3">
                <h4 className="font-mono text-sm font-semibold">{metric.toUpperCase()}</h4>
                <span className="text-xs text-muted-foreground">{meta?.measures}</span>
              </div>
              <SeparationPlot split={cal} metric={metric} threshold={r.thresholds[metric]} />
            </div>
          )
        })}
      </div>

      {/* Additive: the gallery is evidence for the plots above, not a replacement for them.
          A failure to load it must not take the derivation numbers down with it. */}
      {corpus.data && corpus.data.length > 0 && (
        <CorpusGallery samples={corpus.data} report={r} />
      )}
      {corpus.error && (
        <ErrorNote
          error={corpus.error}
          title="Couldn't load the corpus images"
          hint="The derivation figures above are unaffected — they come from the frozen artifact."
        />
      )}

      <div className="space-y-3">
        <h3 className="text-base font-semibold">What happened on data it had never seen</h3>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[520px] text-left">
            <thead>
              <tr className="text-xs uppercase tracking-wide text-muted-foreground">
                <th className="pb-2 pr-4 font-medium"> </th>
                <th className="pb-2 pr-4 font-medium">Fitted (calibration)</th>
                <th className="pb-2 font-medium text-foreground">Held-out</th>
              </tr>
            </thead>
            <tbody>
              <ResultRow label="Agreement with the human" cal={cal.agreement} held={held.agreement} />
              <ResultRow
                label="Sensitivity — passes what humans liked"
                cal={cal.sensitivity}
                held={held.sensitivity}
              />
              <ResultRow
                label="Specificity — catches what humans rejected"
                cal={cal.specificity}
                held={held.specificity}
              />
              <tr className="border-t border-border">
                <td className="py-3 pr-4 text-sm font-medium">Youden's J</td>
                <td className="py-3 pr-4 font-mono text-sm tabular-nums">
                  {cal.youden_j !== null ? cal.youden_j.toFixed(3) : "n/a"}
                </td>
                <td className="py-3 font-mono text-sm font-semibold tabular-nums">
                  {held.youden_j !== null ? held.youden_j.toFixed(3) : "n/a"}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="text-xs text-muted-foreground">
          The split was assigned at registration, <span className="font-medium">before any labelling</span>,
          and stored — so it could not be reshaped once the outcomes were visible. Criterion:{" "}
          {r.criterion}.
        </p>
      </div>

      <div className="space-y-2">
        <h3 className="text-base font-semibold">Known limitations</h3>
        <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
          {r.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </div>

      <p className="text-xs text-muted-foreground">
        Frozen artifact {r.version}, derived {r.created_at.slice(0, 10)}. Thresholds:{" "}
        {Object.entries(r.thresholds)
          .map(([m, v]) => `${m.toUpperCase()} ${v.toFixed(4)}`)
          .join(" · ")}
        .
      </p>
    </section>
  )
}
