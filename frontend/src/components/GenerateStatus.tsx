import type { GenerateStatus } from "@/lib/api"

// Narrates what is actually happening on the shared GPU. No indeterminate bar pretending
// to be determinate — the words carry the truth; the pulsing dot is only a liveness sign.
export function GenerateStatusView({ status }: { status: GenerateStatus | null }) {
  if (!status || status.stage === "complete") return null

  if (status.stage === "error") {
    return (
      <p className="text-sm text-destructive">
        {status.message ?? "The run failed on the Space."}
      </p>
    )
  }

  const eta = typeof status.eta === "number" ? ` — about ${Math.max(1, Math.round(status.eta))}s left` : ""
  const text =
    status.stage === "connecting"
      ? "Connecting to the Space — it may be waking from sleep (a cold start takes about 45s)…"
      : status.stage === "queued"
        ? `Queued on the shared GPU — position ${status.position} in line${eta}…`
        : `Generating on the GPU${eta}…`

  return (
    <p className="flex items-center gap-2 text-sm text-muted-foreground">
      <span className="inline-block size-2 animate-pulse rounded-full bg-primary" aria-hidden />
      {text}
    </p>
  )
}
