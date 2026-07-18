import { getBrief } from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { Markdown } from "@/components/Markdown"
import { ErrorNote } from "@/components/ErrorNote"
import { Skeleton } from "@/components/ui/skeleton"
import { Button } from "@/components/ui/button"

export function Failures() {
  const { data, loading, error, reload } = useAsync(getBrief)

  return (
    <section className="space-y-4">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold">The loop closing</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Every rejection, grouped by reason and ranked — then written out as a plain-English
            request to whoever produces the training images. This is not a demo of AI, but of a
            working process.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={reload} disabled={loading}>
          Refresh
        </Button>
      </div>
      {loading && <Skeleton className="h-40 w-full" />}
      {error && <ErrorNote error={error} />}
      {data && <Markdown>{data}</Markdown>}
    </section>
  )
}
