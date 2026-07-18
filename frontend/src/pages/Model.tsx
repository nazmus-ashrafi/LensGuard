import { getProvenance } from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { Markdown } from "@/components/Markdown"
import { ModelProvenanceCard } from "@/components/ModelProvenanceCard"
import { ErrorNote } from "@/components/ErrorNote"
import { QuotaMeter } from "@/components/QuotaMeter"
import { Skeleton } from "@/components/ui/skeleton"

export function Model() {
  const { data, loading, error } = useAsync(getProvenance)

  return (
    <section className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold">What am I about to trust?</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          A quality gate that is cagey about its own origins is a contradiction in terms — so
          everything the model was allowed to see is shown here, before you use it.
        </p>
      </div>
      <QuotaMeter className="max-w-md" />
      {loading && <Skeleton className="h-48 w-full" />}
      {error && <ErrorNote error={error} />}
      {data &&
        (data.startsWith("### Active model:") ? (
          <ModelProvenanceCard markdown={data} />
        ) : (
          <Markdown>{data}</Markdown>
        ))}
    </section>
  )
}
