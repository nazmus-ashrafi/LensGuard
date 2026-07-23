import { useQuota } from "@/lib/useQuota"
import { TokenSettings } from "@/components/TokenSettings"
import { cn } from "@/lib/utils"

function fmtSeconds(sec: number): string {
  if (sec >= 60) {
    const m = Math.floor(sec / 60)
    const s = sec % 60
    return s ? `${m}m ${s}s` : `${m}m`
  }
  return `${sec}s`
}

function fmtCountdown(ms: number): string {
  const total = Math.max(0, Math.round(ms / 1000))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  if (h) return `${h}h ${m}m`
  if (m) return `${m}m`
  return "under a minute"
}

export function QuotaMeter({ className }: { className?: string }) {
  const q = useQuota()

  const pct = q.limitSec > 0 ? Math.round((q.remainingSec / q.limitSec) * 100) : 0
  const out = q.remainingSec <= 0
  const perDay = Math.max(1, Math.floor(q.limitSec / q.perGenSec))
  const tierLabel = q.tier === "signed-in" ? "Signed in" : "Anonymous"
  const remainingLabel = `${q.source === "estimate" ? "~" : ""}${fmtSeconds(q.remainingSec)}`

  return (
    <div className={cn("rounded-lg border border-border bg-card p-3 text-sm", className)}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="font-medium text-foreground">Free GPU quota</span>
        <span className="text-xs text-muted-foreground">
          {tierLabel} · {fmtSeconds(q.limitSec)}/day
        </span>
      </div>

      <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-muted">
        <div
          className={cn("h-full rounded-full transition-all", out ? "bg-destructive" : "bg-primary")}
          style={{ width: `${Math.max(0, Math.min(100, pct))}%` }}
        />
      </div>

      <div className="mt-2 flex items-baseline justify-between gap-2">
        <span className={cn(out ? "text-destructive" : "text-foreground")}>
          {out ? "Out of quota" : `${remainingLabel} left`}
        </span>
        <span className="text-xs text-muted-foreground">
          {q.resetsAt
            ? `resets in ${fmtCountdown(q.resetsAt - Date.now())}`
            : out
              ? "reset time not reported"
              : ""}
        </span>
      </div>

      <p className="mt-2 text-xs text-muted-foreground">
        {q.source === "measured"
          ? "Reported by ZeroGPU when the limit was hit — a real figure."
          : `Estimated — Hugging Face doesn't publish exact quota. Based on ~${q.perGenSec}s per generation (~${perDay}/day); it becomes exact the moment you hit the limit.`}
        {q.tier === "anonymous" && " Signing in to Hugging Face raises this to 5 min/day."}
      </p>

      <TokenSettings className="mt-3 border-t border-border pt-3" />
    </div>
  )
}
