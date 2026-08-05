// Surfaces the real error, with an honest cause. LensGuard is a local tool, so the default
// describes the common local failure — the server has stopped — rather than the retired
// hosted deployment. Callers override title/hint for more specific cases (e.g. no report yet).
export function ErrorNote({ error, title, hint }: { error: string; title?: string; hint?: string }) {
  return (
    <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm">
      <p className="font-medium text-destructive">{title ?? "Couldn't reach the local server."}</p>
      <p className="mt-1 text-destructive/80">{error}</p>
      <p className="mt-1 text-xs text-muted-foreground">
        {hint ?? "Is the `lensguard` command still running in this project directory? Reload once it is back up."}
      </p>
    </div>
  )
}
