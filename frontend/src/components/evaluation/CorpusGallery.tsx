import { useMemo, useState } from "react"
import type { CalibrationReport, CorpusSample } from "@/lib/api"
import { FAILURE_VECTORS } from "@/lib/constants"
import { PaginationControls } from "@/components/PaginationControls"
import { Button } from "@/components/ui/button"

/**
 * The labelled corpus, browsable — the evidence behind the thresholds.
 *
 * Numbers alone ask to be taken on faith: an interviewer has no way to check that a DINO of
 * 0.744 was a bad image. Showing the image makes the argument verifiable instead.
 *
 * **Two sources, deliberately kept apart.** Recorded facts (image, prompt, human verdict,
 * failure tag) come from the corpus endpoint. Derived facts (what the gate would have said,
 * whether it agreed) come from the frozen artifact, joined on `sample_id`. That split is
 * why this gallery could be added without re-running the derivation — and it means nothing
 * here is recomputed in the browser.
 */

type Filter = "all" | "accepted" | "rejected" | "disagreements"

const PAGE_SIZE = 12

const TAG_LABEL = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[0]]))

export function CorpusGallery({
  samples,
  report,
}: {
  samples: CorpusSample[]
  report: CalibrationReport | null
}) {
  const [filter, setFilter] = useState<Filter>("all")
  const [page, setPage] = useState(1)

  // sample_id -> what the (unenforced) gate would have said. Absent for any sample the
  // artifact does not cover, which is then shown as unknown rather than guessed.
  const derived = useMemo(() => {
    const map = new Map<string, { gate_passed: boolean; agrees: boolean }>()
    for (const split of [report?.calibration, report?.heldout]) {
      for (const s of split?.samples ?? []) {
        map.set(s.sample_id, { gate_passed: s.gate_passed, agrees: s.agrees })
      }
    }
    return map
  }, [report])

  const visible = useMemo(() => {
    if (filter === "accepted") return samples.filter((s) => s.verdict === "ACCEPT")
    if (filter === "rejected") return samples.filter((s) => s.verdict === "REJECT")
    if (filter === "disagreements") {
      return samples.filter((s) => derived.get(s.sample_id)?.agrees === false)
    }
    return samples
  }, [samples, filter, derived])

  const pageCount = Math.max(1, Math.ceil(visible.length / PAGE_SIZE))
  const current = Math.min(page, pageCount)
  const start = (current - 1) * PAGE_SIZE
  const page_ = visible.slice(start, start + PAGE_SIZE)

  const disagreements = samples.filter((s) => derived.get(s.sample_id)?.agrees === false).length

  const select = (f: Filter) => () => {
    setFilter(f)
    setPage(1) // page 3 of "all" is not page 3 of a filter
  }

  const FILTERS: { key: Filter; label: string; count: number }[] = [
    { key: "all", label: "All", count: samples.length },
    { key: "accepted", label: "Accepted", count: samples.filter((s) => s.verdict === "ACCEPT").length },
    { key: "rejected", label: "Rejected", count: samples.filter((s) => s.verdict === "REJECT").length },
    { key: "disagreements", label: "Gate disagreed", count: disagreements },
  ]

  return (
    <section className="space-y-4">
      <div className="space-y-2">
        <h3 className="text-base font-semibold">The corpus these thresholds came from</h3>
        <p className="text-sm text-muted-foreground">
          Every image a human judged, blind, with the verdict they gave. The scores were hidden
          during labelling — these images are what the thresholds were fitted to, so being able
          to look at them is what makes the bar checkable rather than asserted.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {FILTERS.map((f) => (
          <Button
            key={f.key}
            size="sm"
            variant={filter === f.key ? "default" : "outline"}
            onClick={select(f.key)}
          >
            {f.label}
            <span className="ml-1.5 opacity-70">{f.count}</span>
          </Button>
        ))}
      </div>

      {filter === "disagreements" && (
        <p className="rounded-md border border-border bg-muted/40 p-3 text-xs text-muted-foreground">
          Where the gate and the human parted company. These are the cases a threshold cannot
          fix by moving — the ones that say whether the metric can see the failure at all.
        </p>
      )}

      {page_.length === 0 ? (
        <p className="text-sm text-muted-foreground">Nothing matches that filter.</p>
      ) : (
        <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {page_.map((s) => {
            const d = derived.get(s.sample_id)
            return (
              <li key={s.sample_id} className="space-y-2 rounded-md border border-border p-3">
                <img
                  src={s.image_url}
                  alt={s.prompt}
                  loading="lazy"
                  className="aspect-square w-full rounded object-cover"
                />

                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={
                      s.verdict === "ACCEPT"
                        ? "rounded bg-emerald-500/15 px-1.5 py-0.5 text-xs font-medium text-emerald-600 dark:text-emerald-400"
                        : "rounded bg-destructive/15 px-1.5 py-0.5 text-xs font-medium text-destructive"
                    }
                  >
                    Human: {s.verdict === "ACCEPT" ? "accepted" : "rejected"}
                  </span>
                  {s.failure_vector && (
                    <span className="rounded bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">
                      {TAG_LABEL.get(s.failure_vector) ?? s.failure_vector}
                    </span>
                  )}
                  <span className="rounded bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">
                    {s.split === "HELDOUT" ? "held-out" : "calibration"}
                  </span>
                </div>

                <p className="line-clamp-2 text-xs text-muted-foreground" title={s.prompt}>
                  {s.prompt}
                </p>

                {/* "would have" throughout: the gate is derived but not enforced, so this is
                    a hypothesis about this image, never a verdict that was acted on. */}
                {d ? (
                  <p className="text-xs">
                    <span className="text-muted-foreground">Gate would have </span>
                    <span className={d.gate_passed ? "text-emerald-600 dark:text-emerald-400" : "text-destructive"}>
                      {d.gate_passed ? "passed" : "failed"}
                    </span>
                    <span className="text-muted-foreground"> it — </span>
                    <span className={d.agrees ? "text-muted-foreground" : "font-medium text-amber-600 dark:text-amber-400"}>
                      {d.agrees ? "agrees with the human" : "disagrees with the human"}
                    </span>
                  </p>
                ) : (
                  <p className="text-xs text-muted-foreground">Not covered by the frozen artifact.</p>
                )}
              </li>
            )
          })}
        </ul>
      )}

      {visible.length > 0 && (
        <p className="text-xs text-muted-foreground">
          Showing {start + 1}–{Math.min(start + PAGE_SIZE, visible.length)} of {visible.length}
        </p>
      )}

      <PaginationControls current={current} pageCount={pageCount} onChange={setPage} />
    </section>
  )
}
