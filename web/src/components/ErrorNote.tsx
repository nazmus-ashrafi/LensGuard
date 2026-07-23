// Surfaces the real error, with an honest cause. Defaults describe a sleeping Space (the common
// read-path failure); callers override title/hint for other cases (e.g. an out-of-quota generate).
export function ErrorNote({ error, title, hint }: { error: string; title?: string; hint?: string }) {
  return (
    <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm">
      <p className="font-medium text-destructive">{title ?? "Couldn't reach the backend."}</p>
      <p className="mt-1 text-destructive/80">{error}</p>
      <p className="mt-1 text-xs text-muted-foreground">
        {hint ?? "The Space may be waking from sleep (a cold start takes about 45s) — reload in a moment."}
      </p>
    </div>
  )
}
