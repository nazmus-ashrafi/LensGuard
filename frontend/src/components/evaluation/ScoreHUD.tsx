import { METRICS } from "@/lib/constants"
import type { CalibrationReport, Scores } from "@/lib/api"
import { Link } from "react-router-dom"

/**
 * The measured scores for one generation, each beside the threshold derived for it.
 *
 * **There is no overall PASS/FAIL here, and that is the product decision.** The thresholds
 * are real — fitted to 97 blind human labels — but they failed held-out validation, so
 * this shows where each score falls relative to its bar and stops there. "Above"/"below"
 * is a measurement; PASS/FAIL would be a judgement, and the gate has not earned the right
 * to make one. The distinction is the whole argument of the product.
 */
export function ScoreHUD({
  scores,
  report,
}: {
  scores: Scores
  report: CalibrationReport | null
}) {
  const measured = METRICS.filter((m) => typeof scores[m.key] === "number")
  if (measured.length === 0) return null

  return (
    <section className="space-y-3 rounded-md border border-border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-base font-semibold">What the metrics measured</h3>
        {report && !report.promoted && (
          <span className="rounded bg-amber-500/15 px-2 py-0.5 text-xs font-medium text-amber-600 dark:text-amber-400">
            Gate not enforced
          </span>
        )}
      </div>

      <ul className="space-y-3">
        {measured.map((metric) => {
          const score = scores[metric.key] as number
          const threshold = report?.thresholds?.[metric.key]
          const above = threshold !== undefined ? score >= threshold : null
          return (
            <li key={metric.key} className="space-y-1">
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <span className="font-mono text-sm font-semibold">{metric.label}</span>
                <span className="font-mono text-sm tabular-nums">{score.toFixed(4)}</span>
                {threshold !== undefined ? (
                  <span className="text-xs text-muted-foreground">
                    {above ? "above" : "below"} the derived threshold of{" "}
                    <span className="font-mono tabular-nums">{threshold.toFixed(4)}</span>
                  </span>
                ) : (
                  <span className="text-xs text-muted-foreground">no threshold derived</span>
                )}
              </div>
              <p className="text-xs text-muted-foreground">
                {metric.measures} <span className="opacity-80">{metric.misses}</span>
              </p>
            </li>
          )
        })}
      </ul>

      {/* LPIPS is absent on the Space, and silence would read as "it scored zero". */}
      {!("lpips" in scores) && (
        <p className="text-xs text-muted-foreground">
          LPIPS was <span className="font-medium">not measured</span> — it needs torchvision,
          which isn't installed on the Space, and it gates nothing. Not measured is not the same
          as scoring zero.
        </p>
      )}

      {report && !report.promoted && (
        <p className="border-t border-border pt-3 text-xs text-muted-foreground">
          <span className="font-medium text-foreground">No verdict is shown, and nothing was blocked.</span>{" "}
          These thresholds were derived from 97 blind human labels, then failed validation on a
          held-out split the derivation never saw (Youden's J ={" "}
          {report.heldout.youden_j?.toFixed(3)} — at or below zero means no better than chance).
          They were not re-tuned to fix that.{" "}
          <Link to="/calibration" className="underline underline-offset-2">
            See how the bar was set
          </Link>
          .
        </p>
      )}
    </section>
  )
}
