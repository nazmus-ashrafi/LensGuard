import { imageUrl, referenceUrl, type SampleDetails } from "@/lib/api"
import { FAILURE_VECTORS } from "@/lib/constants"
import { ScoreBadge } from "@/components/ScoreBadge"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"

/**
 * A small image that, on hover, opens a card with everything known about the sample:
 * the full picture, the human verdict, its failure tag and note, and every candidate's
 * automated score.
 *
 * There is no thumbnail pipeline — the local server sends the original — so a 44px cell
 * downloads the full PNG. `loading="lazy"` keeps that off the critical path and makes the
 * hover preview free, because the bytes have already arrived.
 *
 * `details` is optional: without it the card is just the enlarged image. With it, the card
 * is the whole story — the score and the verdict sitting side by side is exactly the
 * comparison a reader is here to make.
 */

const TAG_LABEL = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[0]]))

export function Thumb({
  sampleId,
  alt,
  side = "right",
  details,
}: {
  sampleId: string
  alt: string
  side?: "left" | "right"
  details?: SampleDetails
}) {
  const src = imageUrl(sampleId)
  const withReference = details?.hasReference ?? false
  return (
    <HoverCard openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <img
          src={src}
          alt={alt}
          loading="lazy"
          className="h-11 w-11 cursor-zoom-in rounded border border-border object-cover"
        />
      </HoverCardTrigger>
      {/* Opens away from the row's own data — that data is what the reader is comparing the
          image against, so covering it defeats the point of the preview. */}
      <HoverCardContent
        side={side}
        align="center"
        className={`space-y-3 p-3 ${withReference ? "w-[26rem]" : "w-80"}`}
      >
        {withReference ? (
          // Reference beside generated: for an img2img metric the score *is* a statement
          // about this pair, so showing only the output would hide what it measured.
          <div className="grid grid-cols-2 gap-2">
            <Framed src={referenceUrl(sampleId)} alt={`reference for ${alt}`} label="reference" />
            <Framed src={src} alt={alt} label="generated" />
          </div>
        ) : (
          <img src={src} alt={alt} className="max-h-56 w-full rounded object-contain" />
        )}
        {details && <Details details={details} />}
      </HoverCardContent>
    </HoverCard>
  )
}

function Framed({ src, alt, label }: { src: string; alt: string; label: string }) {
  return (
    <figure className="space-y-1">
      <img src={src} alt={alt} className="max-h-48 w-full rounded border border-border object-contain" />
      <figcaption className="text-center text-[11px] uppercase tracking-wide text-muted-foreground">
        {label}
      </figcaption>
    </figure>
  )
}

function Details({ details }: { details: SampleDetails }) {
  const { prompt, split, verdict, failureTag, note, scores, metadata } = details
  const provenance = Object.entries(metadata)
  return (
    <div className="space-y-2.5 text-xs">
      {prompt && <p className="leading-snug text-foreground">{prompt}</p>}

      <div className="flex flex-wrap items-center gap-1.5">
        <Verdict verdict={verdict} />
        {verdict === "REJECT" && failureTag && (
          <span className="rounded bg-destructive/10 px-1.5 py-0.5 text-[11px] text-destructive">
            {TAG_LABEL.get(failureTag) ?? failureTag}
          </span>
        )}
        <span className="ml-auto text-[11px] text-muted-foreground">
          {split === "heldout" ? "held-out" : "calibration"}
        </span>
      </div>

      {note && (
        <p className="border-l-2 border-border pl-2 italic leading-snug text-muted-foreground">
          “{note}”
        </p>
      )}

      {scores.length > 0 && (
        <div className="space-y-1 border-t border-border pt-2">
          <div className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
            Automated scores
          </div>
          {scores.map((s) => (
            <div key={s.candidate} className="flex items-baseline gap-2">
              <div className="min-w-0">
                <span className="font-mono text-[11px] text-muted-foreground">{s.candidate}</span>
                <ScoreBadge candidate={s.candidate} />
              </div>
              <span className="font-mono tabular-nums text-foreground">{s.value.toFixed(4)}</span>
              {s.passed !== null && (
                <span
                  className={`ml-auto text-[11px] ${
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
          <div className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
            Provenance
          </div>
          {provenance.map(([key, value]) => (
            <div key={key} className="flex items-baseline gap-2">
              <span className="font-mono text-[11px] text-muted-foreground">{key}</span>
              <span className="ml-auto truncate font-mono text-[11px] text-foreground" title={value}>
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
    return <span className="text-[11px] text-muted-foreground/70">not yet judged</span>
  }
  if (verdict === "ACCEPT") {
    return (
      <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 text-[11px] text-emerald-600 dark:text-emerald-400">
        human: accepted
      </span>
    )
  }
  return (
    <span className="rounded bg-destructive/10 px-1.5 py-0.5 text-[11px] text-destructive">
      human: rejected
    </span>
  )
}
