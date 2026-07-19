import { getDataset, getProduced } from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { Gallery } from "@/components/Gallery"
import { PaginatedGallery } from "@/components/PaginatedGallery"
import { ErrorNote } from "@/components/ErrorNote"
import { Skeleton } from "@/components/ui/skeleton"

export function Dataset() {
  const learned = useAsync(getDataset)
  const produced = useAsync(getProduced)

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
        <div>
          <h2 className="text-lg font-semibold">What it has produced</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Including the ones it got wrong — a gallery that quietly hides its failures is asking
            to be trusted on faith, which is the opposite of what a quality gate sells.
          </p>
        </div>
        {produced.loading && <Skeleton className="h-40 w-full" />}
        {produced.error && <ErrorNote error={produced.error} />}
        {produced.data && (
          <PaginatedGallery
            items={produced.data}
            empty="No assets generated yet — make one on the Generate page."
          />
        )}
      </div>
    </section>
  )
}
