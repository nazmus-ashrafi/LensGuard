import type { SampleDetails } from "@/lib/api"
import { Prompt } from "@/components/ImagePair"
import { ScoreBadge } from "@/components/ScoreBadge"

export function SampleInfo({ details }: { details: SampleDetails }) {
  const { prompt, split, verdict, scores, metadata } = details
  const provenance = Object.entries(metadata)
  return (
    <div className="space-y-2.5 text-sm">
      {prompt && <p className="leading-snug text-foreground"><Prompt text={prompt} /></p>}

      <div className="flex flex-wrap items-center gap-1.5">
        <Verdict verdict={verdict} />
        <span className="ml-auto text-sm text-muted-foreground">
          {split === "heldout" ? "held-out" : "calibration"}
        </span>
      </div>

      {scores.length > 0 && (
        <div className="space-y-1 border-t border-border pt-2">
          <div className="text-sm font-medium uppercase tracking-wide text-muted-foreground">
            Automated scores
          </div>
          {scores.map((s) => (
            <div key={s.candidate} className="flex flex-wrap items-baseline gap-2">
              <div className="min-w-0">
                <span className="font-mono text-sm text-muted-foreground">{s.candidate}</span>
                <ScoreBadge candidate={s.candidate} />
              </div>
              <span className="font-mono tabular-nums text-foreground">{s.rating !== undefined && `${s.rating}/5 · `}{s.value.toFixed(4)}</span>
              {s.passed !== null && (
                <span
                  className={`ml-auto text-sm ${
                    s.passed ? "text-emerald-600 dark:text-emerald-400" : "text-destructive"
                  }`}
                >
                  {/* The frozen gate's decision for this candidate — pass means its score
                      cleared the derived threshold, not that the human agreed. */}
                  gate {s.passed ? "pass" : "fail"}
                </span>
              )}
            </div>
          ))}
        </div>
      )}

      {provenance.length > 0 && (
        <div className="space-y-1 border-t border-border pt-2">
          <div className="text-sm font-medium uppercase tracking-wide text-muted-foreground">
            Provenance
          </div>
          {provenance.map(([key, value]) => (
            <div key={key} className="flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-sm text-muted-foreground">{key}</span>
              <span className="ml-auto truncate font-mono text-sm text-foreground" title={value}>
                {value}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function Verdict({ verdict }: { verdict: SampleDetails["verdict"] }) {
  if (verdict === null) {
    return <span className="text-sm text-muted-foreground/70">not yet judged</span>
  }
  if (verdict === "ACCEPT") {
    return (
      <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 text-sm text-emerald-600 dark:text-emerald-400">
        human: accepted
      </span>
    )
  }
  return (
    <span className="rounded bg-destructive/10 px-1.5 py-0.5 text-sm text-destructive">
      human: rejected
    </span>
  )
}
