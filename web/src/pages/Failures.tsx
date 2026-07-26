import {
  corpusSampleDetails,
  getFailures,
  getSamples,
  type CorpusSample,
  type FailureTag,
} from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { FAILURE_VECTORS } from "@/lib/constants"
import { Thumb } from "@/components/Thumb"
import { ErrorNote } from "@/components/ErrorNote"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

/**
 * What the rejections say the dataset is missing.
 *
 * A single rejection is an anecdote. The aggregate is a brief: if a third of everything a
 * human turned down failed the same way, that is a property of the data or the model, not
 * of any one image — and it names what to fix next.
 *
 * Read straight from the human labels, so it is readable the moment labelling starts and
 * does not wait for a derivation to validate. Nothing here is a metric's opinion.
 */

const TAG_META = new Map(
  FAILURE_VECTORS.map((v) => {
    const [label, help] = v.label.split(" — ")
    return [v.value, { label, help }]
  }),
)

export function Failures() {
  const failures = useAsync(getFailures)
  const samples = useAsync(getSamples)

  if (failures.loading) return <Skeleton className="h-72 w-full" />
  if (failures.error) return <ErrorNote error={failures.error} />
  if (!failures.data) return null

  const f = failures.data
  // Full sample objects, so a thumbnail's hover card can show scores, verdict and note —
  // the failure summary carries only counts and text.
  const byId = new Map((samples.data ?? []).map((s) => [s.sample_id, s]))
  const byTag = new Map<string, CorpusSample[]>()
  for (const s of samples.data ?? []) {
    if (s.verdict === "REJECT" && s.failure_tag) {
      byTag.set(s.failure_tag, [...(byTag.get(s.failure_tag) ?? []), s])
    }
  }

  if (f.rejected === 0) {
    return (
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Failure pool</h2>
        <p className="text-sm text-muted-foreground">
          Nothing has been rejected yet, so there is no pattern to report. This fills in as
          labelling proceeds.
        </p>
      </section>
    )
  }

  // Rejections exist, but none carry a failure tag (no tag groups came back). The pool
  // groups rejections by the reason a human gave; without a reason there is nothing to
  // group. Say so plainly rather than render a header that promises a breakdown and then
  // shows only an "untagged" count — which reads as broken. We state what is observable
  // (no tags), not why (whether the corpus is rating-based is not known here yet).
  if (f.tags.length === 0) {
    return (
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Failure pool</h2>
        <p className="max-w-prose text-sm text-muted-foreground">
          {f.rejected} of {f.labelled} labelled images were rejected, but none carry a
          failure tag — so this corpus has no failure pattern to show. The pool groups
          rejections by the reason a human recorded alongside them; these were labelled with
          a verdict but no reason.
        </p>
      </section>
    )
  }

  return (
    <section className="space-y-6">
      <header className="space-y-2">
        <h2 className="text-lg font-semibold">Failure pool</h2>
        <p className="max-w-prose text-sm text-muted-foreground">
          {f.rejected} of {f.labelled} labelled images were rejected by a human. Grouped by
          what went wrong, the pattern is a brief for the dataset rather than a verdict on
          any one image.
        </p>
      </header>

      {/* The headline, stated before the table rather than left to be inferred from it. */}
      {f.tags.length > 0 && f.tags[0].share !== null && (
        <div className="rounded-md border border-border bg-muted/40 p-4 text-sm">
          <span className="font-semibold">
            {Math.round(f.tags[0].share * 100)}% of rejections are{" "}
            {TAG_META.get(f.tags[0].tag)?.label ?? f.tags[0].tag}
          </span>
          {" — "}
          {TAG_META.get(f.tags[0].tag)?.help ?? "the most common way this corpus fails."}
          {f.rejected < 20 && (
            <span className="text-muted-foreground">
              {" "}
              Read that cautiously: at {f.rejected} rejections a share is one or two images
              wide.
            </span>
          )}
        </div>
      )}

      <div className="space-y-3">
        {f.tags.map((tag) => (
          <TagCard
            key={tag.tag}
            tag={tag}
            samples={byTag.get(tag.tag) ?? []}
            byId={byId}
          />
        ))}
      </div>

      {f.untagged > 0 && (
        <p className="text-xs text-muted-foreground">
          {f.untagged} rejection{f.untagged === 1 ? " carries" : "s carry"} no tag, so{" "}
          {f.untagged === 1 ? "it is" : "they are"} counted in the total but not in any
          group above.
        </p>
      )}

      <p className="text-xs text-muted-foreground">
        Comments are added on the Dataset screen and appear here beside the tag they belong
        to. Every row is a human decision — no metric contributed to this page — which is
        the point: it is the ground truth the candidates are being measured against.
      </p>
    </section>
  )
}

function TagCard({
  tag,
  samples,
  byId,
}: {
  tag: FailureTag
  samples: CorpusSample[]
  byId: Map<string, CorpusSample>
}) {
  const meta = TAG_META.get(tag.tag)
  const share = tag.share === null ? 0 : tag.share

  return (
    <div className="space-y-3 rounded-md border border-border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <Tooltip>
            <TooltipTrigger asChild>
              <h3 className="cursor-help text-sm font-semibold underline decoration-dotted underline-offset-4">
                {meta?.label ?? tag.tag}
              </h3>
            </TooltipTrigger>
            <TooltipContent className="max-w-xs text-left text-xs font-normal leading-relaxed">
              {meta?.help ?? `Recorded as ${tag.tag}. This vocabulary comes from the labeller.`}
            </TooltipContent>
          </Tooltip>
          <div className="font-mono text-[11px] text-muted-foreground">{tag.tag}</div>
        </div>
        <div className="text-right">
          <div className="font-mono text-lg font-semibold tabular-nums">{tag.count}</div>
          <div className="text-xs text-muted-foreground">
            {Math.round(share * 100)}% of rejections
          </div>
        </div>
      </div>

      <div className="h-1.5 w-full rounded bg-muted">
        <div className="h-1.5 rounded bg-destructive/70" style={{ width: `${share * 100}%` }} />
      </div>

      {samples.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {samples.slice(0, 24).map((s) => (
            <Thumb
              key={s.sample_id}
              sampleId={s.sample_id}
              alt={s.prompt ?? tag.tag}
              side="right"
              details={corpusSampleDetails(s)}
            />
          ))}
          {samples.length > 24 && (
            <span className="self-center text-xs text-muted-foreground">
              +{samples.length - 24} more
            </span>
          )}
        </div>
      )}

      {tag.notes.length > 0 && (
        <div className="space-y-2 border-t border-border pt-3">
          <h4 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
            What the labeller wrote
          </h4>
          {/* The tag says which bucket; the comment says what to change. In this repo's own
              corpus the notes were the most actionable thing the labelling produced. */}
          <ul className="space-y-2">
            {tag.notes.map((n) => {
              const sample = byId.get(n.sample_id)
              return (
                <li key={n.sample_id} className="flex items-start gap-2">
                  <Thumb
                    sampleId={n.sample_id}
                    alt={n.note}
                    side="right"
                    details={sample ? corpusSampleDetails(sample) : undefined}
                  />
                  <p className="flex-1 border-l-2 border-border pl-2 text-xs italic leading-relaxed text-foreground/80">
                    “{n.note}”
                  </p>
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </div>
  )
}
