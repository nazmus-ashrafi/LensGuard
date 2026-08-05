import { type ReactNode } from "react"
import { Skeleton } from "@/components/ui/skeleton"

/**
 * The cold-open states shared by the read pages (Report, Dataset, Failures), which all fetch
 * from the local ledger on mount.
 *
 * `LoadingState` narrates what is being read rather than showing a bare skeleton: for this
 * product the honest narration of work *is* the documentation (web/AGENTS.md § The UI is the
 * documentation), and a spinner is never a substitute for saying what is happening. It is not
 * a fake progress bar — just a truthful label over the structure that is about to fill in.
 *
 * `EmptyState` is for "nothing here yet", which is a fact about the project and not an error —
 * so it is styled neutral (dashed, muted), never destructive. A fresh project cold-opening the
 * Studio before any bake-off has run is the common first sight of the Report, and it must not
 * look broken.
 */

export function LoadingState({ label }: { label: string }) {
  return (
    <div className="space-y-3" role="status" aria-live="polite">
      <p className="text-sm text-muted-foreground">{label}</p>
      <Skeleton className="h-72 w-full" />
    </div>
  )
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-md border border-dashed border-border bg-muted/20 p-6 text-sm">
      <p className="font-medium text-foreground">{title}</p>
      {children && <div className="mt-1 max-w-prose text-muted-foreground">{children}</div>}
    </div>
  )
}
