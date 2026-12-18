import { useMemo, useState } from "react"
import { corpusSampleDetails, getProject, getSamples, type CorpusSample } from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { FAILURE_VECTORS } from "@/lib/constants"
import { Thumb } from "@/components/Thumb"
import { ScoreBadge } from "@/components/ScoreBadge"
import { NoteEditor } from "@/components/NoteEditor"
import { ErrorNote } from "@/components/ErrorNote"
import { LoadingState, EmptyState } from "@/components/PageState"
import { PaginationControls } from "@/components/PaginationControls"
import { Button } from "@/components/ui/button"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

/**
 * The corpus: every sample, what a human said about it, and what each candidate scored it.
 *
 * Read straight from the ledger and deliberately independent of any derivation — browsing
 * what you have is a different job from reading a report, and it works before a bake-off
 * has ever been run.
 *
 * **A blank cell means nobody judged it, or nothing scored it.** That is a fact about the
 * corpus rather than a gap in the plumbing, and keeping the two distinguishable is most of
 * why this screen exists.
 */

const PAGE_SIZE = 15
const TAG_LABEL = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[0]]))

type Filter = "all" | "accept" | "reject" | "unlabelled"

export function Dataset() {
  const samples = useAsync(getSamples)
  const project = useAsync(getProject)
  const [filter, setFilter] = useState<Filter>("all")
  const [page, setPage] = useState(0)
  // Notes edited on this screen, laid over the fetched rows. Re-fetching the whole corpus
  // to reflect one comment would reset the reader's scroll position and page.
  const [edited, setEdited] = useState<Record<string, string | null>>({})

  const candidates = project.data?.candidates ?? []

  const rows = useMemo(() => {
    const all = samples.data ?? []
    if (filter === "all") return all
    if (filter === "unlabelled") return all.filter((s) => s.verdict === null)
    return all.filter((s) => s.verdict === filter.toUpperCase())
  }, [samples.data, filter])

  if (samples.loading) return <LoadingState label="Loading the corpus from the ledger…" />
  if (samples.error) return <ErrorNote error={samples.error} />
  if (project.error) return <ErrorNote error={project.error} />
  if ((samples.data ?? []).length === 0)
    return (
      <EmptyState title="No corpus loaded yet.">
        Run <code className="font-mono">lensguard import</code> or{" "}
        <code className="font-mono">lensguard prepare</code> in the project directory, then reload.
      </EmptyState>
    )

  const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE))
  const current = Math.min(page, pages - 1)
  const visible = rows.slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE)

  return (
    <section className="space-y-5">
      <header className="space-y-2">
        <h2 className="text-lg font-semibold">Dataset</h2>
        <p className="max-w-prose text-sm text-muted-foreground">
          Every image in the corpus, with its human verdict and each candidate's score.
        </p>
      </header>

      <div className="flex flex-wrap items-center gap-2">
        {(["all", "accept", "reject", "unlabelled"] as Filter[]).map((f) => (
          <Button
            key={f}
            size="sm"
            variant={filter === f ? "secondary" : "ghost"}
            onClick={() => {
              setFilter(f)
              setPage(0)
            }}
          >
            {f === "all" ? "All" : f === "unlabelled" ? "Not yet judged" : `${f}ed`}
          </Button>
        ))}
        <span className="ml-auto text-xs text-muted-foreground">
          {rows.length} of {samples.data?.length ?? 0}
        </span>
      </div>

      <div className="overflow-x-auto">
        {/* table-fixed so the columns share the available width and long text wraps inside
            its cell instead of stretching the table off-screen — which is what pushed the
            leftmost image column out of view. Scores get a fixed slice; prompt and comment
            take the rest. */}
        <Table className="table-fixed">
          <colgroup>
            <col className="w-16" />
            <col className="w-[28%]" />
            <col className="w-24" />
            <col className="w-28" />
            <col className="w-[30%]" />
            {candidates.map((c) => (
              <col key={c} className="w-36" />
            ))}
          </colgroup>
          <TableHeader>
            <TableRow>
              <TableHead />
              <TableHead>Prompt</TableHead>
              <TableHead>Split</TableHead>
              <TableHead>Human</TableHead>
              <TableHead>Comment</TableHead>
              {candidates.map((c) => (
                <TableHead key={c} className="py-2 text-right font-mono text-xs">
                  <div className="flex flex-col items-end">
                    {c}
                    <ScoreBadge candidate={c} />
                  </div>
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {visible.map((s) => (
              <Row
                key={s.sample_id}
                sample={s}
                candidates={candidates}
                note={s.sample_id in edited ? edited[s.sample_id] : s.note}
                onNote={(note) => setEdited((e) => ({ ...e, [s.sample_id]: note }))}
              />
            ))}
          </TableBody>
        </Table>
      </div>

      <PaginationControls current={current} pageCount={pages} onChange={setPage} />
    </section>
  )
}

function Row({
  sample,
  candidates,
  note,
  onNote,
}: {
  sample: CorpusSample
  candidates: string[]
  note: string | null
  onNote: (note: string | null) => void
}) {
  return (
    <TableRow>
      <TableCell className="align-top">
        <Thumb
          sampleId={sample.sample_id}
          alt={sample.prompt ?? sample.sample_id}
          side="right"
          details={corpusSampleDetails(sample)}
        />
      </TableCell>
      {/* whitespace-normal + break-words override TableCell's default nowrap, so a long
          prompt wraps within its column instead of widening the table. */}
      <TableCell className="align-top whitespace-normal break-words text-sm">
        {sample.prompt || <Absent />}
      </TableCell>
      <TableCell className="align-top text-xs text-muted-foreground">
        {sample.split === "heldout" ? "held-out" : "calibration"}
      </TableCell>
      <TableCell className="align-top">
        {sample.verdict === null ? (
          <Absent what="not yet judged" />
        ) : sample.verdict === "ACCEPT" ? (
          <span className="text-sm text-emerald-600 dark:text-emerald-400">accepted</span>
        ) : (
          <div className="space-y-0.5">
            <span className="text-sm text-destructive">rejected</span>
            {sample.failure_tag && (
              <div className="whitespace-normal text-[11px] leading-tight text-muted-foreground">
                {TAG_LABEL.get(sample.failure_tag) ?? sample.failure_tag}
              </div>
            )}
          </div>
        )}
      </TableCell>
      <TableCell className="align-top whitespace-normal break-words">
        {sample.verdict === null ? (
          <Absent what="judge it first" />
        ) : (
          <NoteEditor sampleId={sample.sample_id} note={note} onSaved={onNote} />
        )}
      </TableCell>
      {candidates.map((c) => (
        <TableCell key={c} className="align-top text-right font-mono text-xs tabular-nums">
          {c in sample.scores ? (
            sample.scores[c].toFixed(4)
          ) : (
            // Distinct from a score of zero, which would be a measurement.
            <Absent what="—" />
          )}
        </TableCell>
      ))}
    </TableRow>
  )
}

function Absent({ what = "—" }: { what?: string }) {
  return <span className="text-xs text-muted-foreground/60">{what}</span>
}
