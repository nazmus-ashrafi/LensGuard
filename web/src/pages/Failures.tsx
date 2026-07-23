import { useMemo } from "react"
import {
  getAssetProvenance,
  getBrief,
  getCalibrationCorpus,
  getCalibrationReport,
  parseBrief,
} from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { Markdown } from "@/components/Markdown"
import { ErrorNote } from "@/components/ErrorNote"
import { Skeleton } from "@/components/ui/skeleton"
import { Button } from "@/components/ui/button"
import { FAILURE_VECTORS } from "@/lib/constants"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

const LABEL = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[0]]))

/** A column header that explains itself on hover. The two count columns here are the most
 *  misreadable thing on the page — they look addable and are not. */
function Column({ label, help, className }: { label: string; help: string; className?: string }) {
  return (
    <TableHead className={className}>
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="cursor-help underline decoration-dotted underline-offset-4">{label}</span>
        </TooltipTrigger>
        <TooltipContent className="max-w-xs text-left text-xs font-normal leading-relaxed">
          {help}
        </TooltipContent>
      </Tooltip>
    </TableHead>
  )
}
const MEANING = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[1] ?? ""]))

export function Failures() {
  const brief = useAsync(getBrief)
  const corpus = useAsync(getCalibrationCorpus)
  const report = useAsync(getCalibrationReport)
  const assets = useAsync(getAssetProvenance)

  // The individual rejections behind the counts above. Newest first, because the most recent
  // complaint is the one someone is most likely acting on.
  const rejections = useMemo(
    () =>
      (assets.data ?? [])
        .filter((a) => a.verdict === "REJECT")
        .sort((a, b) => (b.judged_at || "").localeCompare(a.judged_at || "")),
    [assets.data],
  )

  const parsed = useMemo(() => (brief.data ? parseBrief(brief.data) : null), [brief.data])

  // The same taxonomy counted over the blind-labelled corpus. Kept in its own column and
  // never added to the live one: one population is the owner labelling a deliberately
  // adversarial corpus, the other is live product feedback. Summing them would claim far
  // more real usage than has happened.
  const corpusCounts = useMemo(() => {
    const map = new Map<string, number>()
    for (const s of corpus.data ?? []) {
      if (s.verdict === "REJECT" && s.failure_vector) {
        map.set(s.failure_vector, (map.get(s.failure_vector) ?? 0) + 1)
      }
    }
    return map
  }, [corpus.data])

  const liveCounts = useMemo(
    () => new Map((parsed?.counts ?? []).map((c) => [c.failure_vector, c.count])),
    [parsed],
  )
  const liveTotal = [...liveCounts.values()].reduce((a, b) => a + b, 0)
  const corpusTotal = [...corpusCounts.values()].reduce((a, b) => a + b, 0)

  // Every known mode, so one with zero live rejections still appears rather than vanishing.
  const modes = [...new Set([...FAILURE_VECTORS.map((v) => v.value), ...liveCounts.keys()])].sort(
    (a, b) =>
      (liveCounts.get(b) ?? 0) - (liveCounts.get(a) ?? 0) ||
      (corpusCounts.get(b) ?? 0) - (corpusCounts.get(a) ?? 0),
  )

  // The brief said something, but no `| NAME | n |` row survived the parse.
  const parseFailed = Boolean(parsed && parsed.counts.length === 0 && parsed.raw.includes("|"))

  return (
    <section className="space-y-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold">The loop closing</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Every rejection, grouped by reason and ranked — then written out as a plain-English
            request to whoever produces the training images. This is not a demo of AI, but of a
            working process.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={brief.reload} disabled={brief.loading}>
          Refresh
        </Button>
      </div>

      {brief.loading && <Skeleton className="h-40 w-full" />}
      {brief.error && <ErrorNote error={brief.error} />}

      {/* Who did the rejecting matters as much as the count, and nothing else here says it. */}
      {report.data && (
        <p className="rounded-md border border-border bg-muted/40 p-3 text-sm text-muted-foreground">
          <span className="font-medium text-foreground">
            Every rejection below was made by a human.
          </span>{" "}
          {report.data.promoted
            ? "The gate is enforced, so it may also reject assets automatically."
            : "None were automated: the thresholds are derived but not enforced, so the gate blocks nothing and contributes nothing here."}
        </p>
      )}

      {parseFailed ? (
        // Degrade visibly rather than render an empty table — the reader still sees every
        // number, just without the structure.
        <>
          <p className="text-xs text-muted-foreground">
            Showing the brief exactly as the backend sent it: its format changed, so the table
            below could not be built from it.
          </p>
          <Markdown>{parsed!.raw}</Markdown>
        </>
      ) : (
        parsed && (
          <div className="space-y-2">
            <h3 className="text-base font-semibold">Failure modes</h3>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <Column
                      label="Failure mode"
                      help="The fixed taxonomy a rejection is filed under. Shared by both columns to the right, which is what makes them comparable — and what makes them easy to mistake for parts of one total."
                    />
                    <Column
                      label="Live rejections"
                      className="text-right"
                      help="Visitors rejecting assets the product actually generated and served. This is real product feedback and it is what the dataset brief below is written from."
                    />
                    <Column
                      label="Share of live"
                      className="w-[28%]"
                      help="Each mode as a proportion of live rejections only. Accepted assets are not failures and are not in this denominator."
                    />
                    <Column
                      label="Blind labelling"
                      className="text-right"
                      help="The owner labelling a fixed, deliberately adversarial corpus with the scores hidden, to derive the thresholds. Most of those images were never served to anyone. Same taxonomy, different population — never add this column to the one on its left."
                    />
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {modes.map((mode) => {
                    const live = liveCounts.get(mode) ?? 0
                    const labelled = corpusCounts.get(mode) ?? 0
                    const share = liveTotal ? live / liveTotal : 0
                    return (
                      <TableRow key={mode}>
                        <TableCell className="align-top">
                          <div className="font-medium">{LABEL.get(mode) ?? mode}</div>
                          <div className="text-xs text-muted-foreground">{MEANING.get(mode)}</div>
                        </TableCell>
                        <TableCell className="text-right align-top font-mono tabular-nums">
                          {live || <span className="text-muted-foreground">—</span>}
                        </TableCell>
                        <TableCell className="align-top">
                          <div className="flex items-center gap-2">
                            <div className="h-1.5 w-full max-w-[120px] rounded bg-muted">
                              <div
                                className="h-1.5 rounded bg-foreground/50"
                                style={{ width: `${share * 100}%` }}
                              />
                            </div>
                            <span className="text-xs tabular-nums text-muted-foreground">
                              {liveTotal ? `${Math.round(share * 100)}%` : "—"}
                            </span>
                          </div>
                        </TableCell>
                        <TableCell className="text-right align-top font-mono tabular-nums text-muted-foreground">
                          {labelled || "—"}
                        </TableCell>
                      </TableRow>
                    )
                  })}
                </TableBody>
              </Table>
            </div>

            <p className="text-xs text-muted-foreground">
              <span className="font-medium text-foreground">
                The two count columns are separate on purpose and must not be added together.
              </span>{" "}
              <span className="font-medium">Live rejections</span> ({liveTotal}) are visitors
              rejecting assets the product generated.{" "}
              <span className="font-medium">Blind labelling</span> ({corpusTotal}) is the owner
              labelling a fixed, deliberately adversarial corpus to derive the thresholds — those
              images were never served to anyone. The taxonomy is shared; the populations are not.
            </p>
          </div>
        )
      )}

      {rejections.length > 0 && (
        <div className="space-y-3">
          <div>
            <h3 className="text-base font-semibold">The rejections themselves</h3>
            <p className="mt-1 text-sm text-muted-foreground">
              The counts above are the aggregate. These are the individual complaints —{" "}
              <span className="font-medium text-foreground">
                and the written notes are the most actionable thing on this page.
              </span>{" "}
              A tag says which bucket a failure falls into; a note says what someone should
              actually photograph.
            </p>
          </div>
          <ul className="space-y-3">
            {rejections.map((r) => (
              <li key={r.asset_id} className="flex gap-3 rounded-md border border-border p-3">
                <img
                  src={r.image_url}
                  alt={r.prompt}
                  loading="lazy"
                  className="h-20 w-20 shrink-0 rounded border border-border object-cover"
                />
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded bg-destructive/15 px-1.5 py-0.5 text-xs font-medium text-destructive">
                      {r.failure_vector || "rejected"}
                    </span>
                    {r.judged_at && (
                      <span className="text-[11px] text-muted-foreground">
                        {r.judged_at.slice(0, 10)}
                      </span>
                    )}
                    {r.clip_score !== null && r.dino_score !== null && (
                      <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
                        CLIP {r.clip_score.toFixed(3)} · DINO {r.dino_score.toFixed(3)}
                      </span>
                    )}
                  </div>
                  <p className="truncate text-xs text-muted-foreground" title={r.prompt}>
                    {r.prompt}
                  </p>
                  {r.note ? (
                    <p className="text-sm italic">“{r.note}”</p>
                  ) : (
                    <p className="text-xs text-muted-foreground">
                      No note was written — only the tag.
                    </p>
                  )}
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      {parsed?.brief && (
        <div className="space-y-2">
          <h3 className="text-base font-semibold">What this asks for</h3>
          <pre className="overflow-x-auto whitespace-pre-wrap rounded-md border border-border bg-muted/40 p-3 text-xs">
            {parsed.brief}
          </pre>
          <p className="text-xs text-muted-foreground">
            Written from the live counts alone. Individually a rejection is noise; in aggregate it
            is a specification.
          </p>
        </div>
      )}

      {parsed && liveTotal === 0 && !parseFailed && (
        <p className="text-sm text-muted-foreground">
          No rejections logged yet, so there is nothing to request. Generate an asset and reject it
          to see this fill in.
        </p>
      )}
    </section>
  )
}
