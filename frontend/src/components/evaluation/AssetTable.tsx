import { useState } from "react"
import type { AssetProvenance } from "@/lib/api"
import { FAILURE_VECTORS } from "@/lib/constants"
import { PaginationControls } from "@/components/PaginationControls"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

/**
 * Every produced asset, with whatever the current endpoints can honestly say about it.
 *
 * **A dash here means "the API does not expose this", NOT "this does not exist".** The
 * distinction is load-bearing and was got wrong once: assets generated after the corpus was
 * frozen *do* carry CLIP and DINO scores, and some carry a live rejection with a failure tag
 * and a note. All of it is in BigQuery. None of it is reachable, because `/produced` returns
 * only an image URL and a prompt, and no endpoint returns `failure_pool` rows.
 *
 * So the empty cells are labelled as a gap in the API rather than as an absence of data.
 * Writing "never judged" over an image the owner rejected by hand would be the page telling
 * a comfortable lie about its own coverage.
 */

const PAGE_SIZE = 10

const TAG_LABEL = new Map(FAILURE_VECTORS.map((v) => [v.value, v.label.split(" — ")[0]]))

/** A thumbnail that shows the real image on hover.
 *
 *  There is no thumbnail pipeline — GCS serves the original — so the 40px cell downloads
 *  the full PNG. `loading="lazy"` keeps that off the critical path, and it means the hover
 *  preview costs nothing extra: the bytes are already here. */
function Thumb({ src, alt }: { src: string; alt: string }) {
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
      {/* Left, because the thumbnail is the first column — opening right covers the row's
          own data, which is exactly what the reader is trying to compare against. */}
      <HoverCardContent side="left" align="center" className="w-80 p-1">
        <img src={src} alt={alt} className="w-full rounded-sm object-contain" />
      </HoverCardContent>
    </HoverCard>
  )
}

function Unknown({ children = "—" }: { children?: string }) {
  return <span className="text-muted-foreground">{children}</span>
}

export function AssetTable({ rows }: { rows: AssetProvenance[] }) {
  const [page, setPage] = useState(1)

  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE))
  const current = Math.min(page, pageCount)
  const start = (current - 1) * PAGE_SIZE
  const visible = rows.slice(start, start + PAGE_SIZE)

  const judged = rows.filter((r) => r.verdict !== null).length

  return (
    <div className="space-y-3">
      <div className="overflow-x-auto">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead className="w-[60px]">Image</TableHead>
              <TableHead className="min-w-[200px]">Prompt</TableHead>
              <TableHead>Human verdict</TableHead>
              <TableHead className="text-right">CLIP</TableHead>
              <TableHead className="text-right">DINO</TableHead>
              <TableHead>Gate would have</TableHead>
              <TableHead>Enforcement</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {visible.map((r) => (
              <TableRow key={r.asset_id}>
                <TableCell>
                  <Thumb src={r.image_url} alt={r.prompt || "generated asset"} />
                </TableCell>

                <TableCell className="align-middle">
                  <div className="line-clamp-2 max-w-[280px] text-sm" title={r.prompt}>
                    {r.prompt || <Unknown />}
                  </div>
                  {/* Which population this row belongs to. Without it, an empty verdict
                      cell is ambiguous between "not in the corpus" and "unjudged". */}
                  <span className="mt-0.5 inline-block rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
                    {r.split === "HELDOUT"
                      ? "corpus · held-out"
                      : r.split === "CALIBRATION"
                        ? "corpus · calibration"
                        : "live generation"}
                  </span>
                </TableCell>

                <TableCell className="align-middle">
                  {r.verdict === null ? (
                    <Unknown>not exposed by the API</Unknown>
                  ) : (
                    <div className="space-y-0.5">
                      <span
                        className={
                          r.verdict === "ACCEPT"
                            ? "rounded bg-emerald-500/15 px-1.5 py-0.5 text-xs font-medium text-emerald-600 dark:text-emerald-400"
                            : "rounded bg-destructive/15 px-1.5 py-0.5 text-xs font-medium text-destructive"
                        }
                      >
                        {r.verdict === "ACCEPT" ? "accepted" : "rejected"}
                      </span>
                      {r.failure_vector && (
                        <div className="text-[11px] text-muted-foreground">
                          {TAG_LABEL.get(r.failure_vector) ?? r.failure_vector}
                        </div>
                      )}
                    </div>
                  )}
                </TableCell>

                <TableCell className="text-right align-middle font-mono text-xs tabular-nums">
                  {r.clip_score === null ? <Unknown /> : r.clip_score.toFixed(4)}
                </TableCell>
                <TableCell className="text-right align-middle font-mono text-xs tabular-nums">
                  {r.dino_score === null ? <Unknown /> : r.dino_score.toFixed(4)}
                </TableCell>

                <TableCell className="align-middle text-xs">
                  {r.gate_passed === null ? (
                    <Unknown />
                  ) : (
                    <>
                      <span
                        className={
                          r.gate_passed
                            ? "text-emerald-600 dark:text-emerald-400"
                            : "text-destructive"
                        }
                      >
                        {r.gate_passed ? "passed" : "failed"}
                      </span>
                      {r.agrees === false && (
                        <span className="ml-1 text-amber-600 dark:text-amber-400">
                          · disagrees
                        </span>
                      )}
                    </>
                  )}
                </TableCell>

                {/* Uniform by construction: gate_enforced is False, so nothing was ever
                    decided automatically. A whole column reading "none" IS the finding. */}
                <TableCell className="align-middle">
                  <span className="rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
                    none — not enforced
                  </span>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>

      <p className="text-xs text-muted-foreground">
        Showing {start + 1}–{Math.min(start + PAGE_SIZE, rows.length)} of {rows.length}.{" "}
        <span className="font-medium text-foreground">{judged}</span> are part of the frozen
        calibration corpus, so their verdict and scores can be read from it. The other{" "}
        {rows.length - judged} are live generations made after the corpus was frozen.
      </p>

      {rows.length - judged > 0 && (
        <p className="rounded-md border border-amber-500/40 bg-amber-500/5 p-3 text-xs text-muted-foreground">
          <span className="font-medium text-foreground">
            Those {rows.length - judged} rows are blank here because of a gap in the API, not
            because the data is missing.
          </span>{" "}
          Every live generation is scored on CLIP and DINO and the result is written to the
          asset ledger, and any rejection is stored with its failure tag and note. But{" "}
          <code className="text-[11px]">/produced</code> returns only an image and a prompt,
          and no endpoint returns rejection rows — so this table cannot reach them. Showing a
          dash is the honest rendering; writing “never judged” over an image someone rejected
          by hand would not be. Closing this needs a backend change.
        </p>
      )}

      <PaginationControls current={current} pageCount={pageCount} onChange={setPage} />
    </div>
  )
}
