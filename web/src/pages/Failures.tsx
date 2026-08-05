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
import { LoadingState, EmptyState } from "@/components/PageState"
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

  if (failures.loading) return <LoadingState label="Reading the human labels…" />
  if (failures.error) return <ErrorNote error={failures.error} />
  if (!failures.data)
    return (
      <EmptyState title="No labels yet.">
        Run <code className="font-mono">lensguard label</code> to collect blind verdicts, then reload.
      </EmptyState>
    )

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
  // Rejects a human turned down without recording a reason. They belong in the pool too —
  // and any note they carry is dropped by the summary — so they get a residual group below.
  const untagged = (samples.data ?? []).filter((s) => s.verdict === "REJECT" && !s.failure_tag)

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

  return (
    <section className="space-y-6">
      <header className="space-y-2">
        <h2 className="text-lg font-semibold">Failure pool</h2>
        <p className="max-w-prose text-sm text-muted-foreground">
          {f.rejected} of {f.labelled} labelled images were rejected by a human.{" "}
          {f.tags.length > 0
            ? "Grouped by what went wrong, the pattern is a brief for the dataset rather than a verdict on any one image."
            : "None carry a failure tag, so there is no pattern to group — the rejects are shown below."}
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

      {untagged.length > 0 && <UntaggedGroup samples={untagged} total={f.rejected} />}

      <p className="text-xs text-muted-foreground">
        Comments are added on the Dataset screen and appear here beside the reject they belong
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

/**
 * The rejects that carry no failure tag — shown so the pool is complete rather than empty,
 * and, more importantly, so a note written on one is not silently dropped. Styled as a
 * residual (dashed, muted, no share bar): absence of a reason is not a failure *mode*, so it
 * never earns the headline or a "% of rejections" reading.
 */
function UntaggedGroup({ samples, total }: { samples: CorpusSample[]; total: number }) {
  const withNotes = samples.filter((s) => s.note)
  return (
    <div className="space-y-3 rounded-md border border-dashed border-border bg-muted/20 p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-muted-foreground">No tag</h3>
          <div className="text-[11px] text-muted-foreground">
            rejected without a reason recorded
          </div>
        </div>
        <div className="text-right">
          <div className="font-mono text-lg font-semibold tabular-nums text-muted-foreground">
            {samples.length}
          </div>
          <div className="text-xs text-muted-foreground">
            of {total} rejection{total === 1 ? "" : "s"}
          </div>
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        {samples.slice(0, 24).map((s) => (
          <Thumb
            key={s.sample_id}
            sampleId={s.sample_id}
            alt={s.prompt ?? s.sample_id}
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

      {withNotes.length > 0 && (
        <div className="space-y-2 border-t border-border pt-3">
          <h4 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
            What the labeller wrote
          </h4>
          <ul className="space-y-2">
            {withNotes.map((s) => (
              <li key={s.sample_id} className="flex items-start gap-2">
                <Thumb
                  sampleId={s.sample_id}
                  alt={s.note ?? s.sample_id}
                  side="right"
                  details={corpusSampleDetails(s)}
                />
                <p className="flex-1 border-l-2 border-border pl-2 text-xs italic leading-relaxed text-foreground/80">
                  “{s.note}”
                </p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
