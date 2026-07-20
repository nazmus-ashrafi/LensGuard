import { useState } from "react"
import { getDataset, getProduced, getAssetProvenance, getCalibrationReport } from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { Gallery } from "@/components/Gallery"
import { PaginatedGallery } from "@/components/PaginatedGallery"
import { AssetTable } from "@/components/evaluation/AssetTable"
import { ErrorNote } from "@/components/ErrorNote"
import { Skeleton } from "@/components/ui/skeleton"
import { Button } from "@/components/ui/button"

export function Dataset() {
  const learned = useAsync(getDataset)
  const produced = useAsync(getProduced)
  const provenance = useAsync(getAssetProvenance)
  // Thresholds only, for the "gate would have" column — a hypothesis, never a stored verdict.
  const report = useAsync(getCalibrationReport)
  const [view, setView] = useState<"table" | "gallery">("table")

  return (
    <section className="space-y-8">
      <div className="space-y-3">
        <div>
          <h2 className="text-lg font-semibold">The photographs it learned from</h2>
          <p className="mt-1 text-sm text-muted-foreground">This is everything.</p>
        </div>
        {learned.loading && <Skeleton className="h-40 w-full" />}
        {learned.error && <ErrorNote error={learned.error} />}
        {learned.data && <Gallery items={learned.data} />}
      </div>

      <div className="space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold">What it has produced</h2>
            <p className="mt-1 text-sm text-muted-foreground">
              Including the ones it got wrong — a gallery that quietly hides its failures is asking
              to be trusted on faith, which is the opposite of what a quality gate sells.
            </p>
          </div>
          <div className="flex gap-1">
            <Button
              size="sm"
              variant={view === "table" ? "default" : "outline"}
              onClick={() => setView("table")}
            >
              Table
            </Button>
            <Button
              size="sm"
              variant={view === "gallery" ? "default" : "outline"}
              onClick={() => setView("gallery")}
            >
              Gallery
            </Button>
          </div>
        </div>

        <p className="rounded-md border border-border bg-muted/40 p-3 text-xs text-muted-foreground">
          <span className="font-medium text-foreground">Every row is read from the ledger.</span>{" "}
          Scores, the human verdict, its failure tag and the note that came with it. A blank
          cell means nobody has judged that asset yet — not that the answer is hidden. Where a
          score came from is named per row, because 27 of these were measured offline when they
          were registered into the calibration corpus, and the rest were scored live inside the
          GPU call that made them.
        </p>

        {view === "table" ? (
          <>
            {provenance.loading && <Skeleton className="h-64 w-full" />}
            {provenance.error && <ErrorNote error={provenance.error} />}
            {provenance.data &&
              (provenance.data.length === 0 ? (
                <p className="text-sm text-muted-foreground">
                  No assets generated yet — make one on the Generate page.
                </p>
              ) : (
                <AssetTable rows={provenance.data} report={report.data ?? null} />
              ))}
          </>
        ) : (
          <>
            {produced.loading && <Skeleton className="h-40 w-full" />}
            {produced.error && <ErrorNote error={produced.error} />}
            {produced.data && (
              <PaginatedGallery
                items={produced.data}
                empty="No assets generated yet — make one on the Generate page."
              />
            )}
          </>
        )}
      </div>
    </section>
  )
}
