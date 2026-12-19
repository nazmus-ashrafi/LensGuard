import { useState } from "react"
import { exportGate, type LeaderboardEntry, type Report } from "@/lib/api"
import { signed } from "@/lib/format"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import { GateGuide } from "./GateGuide"

function rule(entry: LeaderboardEntry, higher: boolean) {
  return entry.rating_rule ?? `Pass at or ${higher ? "above" : "below"} ${entry.threshold}`
}

export function GateActions({ report, root }: { report: Report; root: string }) {
  const [state, setState] = useState(report.deployment)
  const [dialog, setDialog] = useState<"select" | "guide" | null>(null)
  const [choice, setChoice] = useState("")
  const [confirmed, setConfirmed] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState("")

  if (!state) return null
  if (state.error) return <p className="text-sm">{state.error}</p>
  const entries = report.leaderboard
    .filter(e => Object.hasOwn(state.directions, e.candidate))
    .sort((a, b) => a.candidate.localeCompare(b.candidate))
  const selected = report.leaderboard.find(e => e.candidate === state.selected)
  const manual = !report.chosen
  const filename = manual ? "lensguard-gate.json" : "lensguard.json"
  if (!entries.length && !selected) return <p className="text-sm">No verified gate is available.</p>

  function openSelect() {
    setChoice("")
    setConfirmed(false)
    setError("")
    setDialog("select")
  }

  async function save() {
    if (!choice || !confirmed || !report.run_id || saving) return
    setSaving(true)
    setError("")
    try {
      const result = await exportGate(report.run_id, choice, confirmed)
      setState(result)
      setDialog(result.selected ? "guide" : null)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed. Check the project folder.")
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-3 border-t border-border pt-3">
      {selected ? (
        <p className="text-sm">
          <strong>{manual ? "Your selection" : "Automatic selection"}</strong> · {selected.candidate}
          {" · "}<code>{filename}</code>
        </p>
      ) : (
        <p className="max-w-prose text-sm">
          You can choose a gate for your workflow. Only candidates with an interval entirely
          above zero are eligible. Your choice leaves the evaluation unchanged.
        </p>
      )}
      <div className="flex flex-wrap items-center gap-3">
        {!selected && <Button size="sm" onClick={openSelect}>Select a gate</Button>}
        <button type="button" onClick={() => setDialog("guide")}
          className="rounded-full border border-blue-600 bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700 hover:bg-blue-100 dark:bg-blue-950 dark:text-blue-300">
          How to use a gate
        </button>
      </div>
      <Dialog open={dialog !== null} onOpenChange={open => { if (!open && !saving) setDialog(null) }}>
        <DialogContent key={dialog} className="max-w-2xl space-y-4">
          {dialog === "select" ? (
            <>
              <DialogTitle>Select a gate</DialogTitle>
              <DialogDescription>
                Choose a scorer you can use on future images. Consider runtime, cost and how
                well its inputs fit your application. Choices are listed alphabetically.
              </DialogDescription>
              <RadioGroup aria-label="Eligible candidates" value={choice} onValueChange={name => {
                setChoice(name)
                setConfirmed(false)
              }} disabled={saving}>
                {entries.map(e => (
                  <label key={e.candidate} className="flex cursor-pointer items-center gap-3 rounded-lg border p-3 has-[[aria-checked=true]]:border-blue-600 has-[[aria-checked=true]]:bg-blue-500/5">
                    <RadioGroupItem value={e.candidate} aria-label={e.candidate} />
                    <span className="min-w-0 flex-1 break-words">
                      <strong className="font-mono text-sm">{e.candidate}</strong>
                      <span className="block text-xs text-muted-foreground">{rule(e, state.directions[e.candidate])}</span>
                      <span className="block text-xs text-muted-foreground">
                        Held-out J {signed(e.heldout.youden_j)} · 95% CI [{signed(e.heldout.j_low)}, {signed(e.heldout.j_high)}]
                      </span>
                    </span>
                  </label>
                ))}
              </RadioGroup>
              <p className="text-sm">This creates <code>{filename}</code> in the project folder.
                The threshold stays fixed. Studio will not replace this file if you change your mind.</p>
              {report.honesty.selection_effect && <p className="text-xs text-muted-foreground">{report.honesty.selection_effect}</p>}
              <label className="flex items-start gap-2 text-sm">
                <input type="checkbox" className="mt-1" checked={confirmed} disabled={!choice || saving}
                  onChange={event => setConfirmed(event.target.checked)} />
                This is my choice. LensGuard has not identified a preferred candidate.
              </label>
              {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
              <div className="flex flex-wrap justify-end gap-2">
                <Button variant="outline" disabled={saving} onClick={() => setDialog(null)}>Cancel</Button>
                <Button disabled={!confirmed || !choice || !report.run_id || saving} onClick={save}>
                  {saving ? "Writing gate file…" : "Export selected gate"}
                </Button>
              </div>
            </>
          ) : (
            <GateGuide entry={selected} root={root} filename={filename}
              higher={report.chosen?.higher_is_better ?? state.directions[selected?.candidate ?? ""]}
              onSelect={openSelect} />
          )}
        </DialogContent>
      </Dialog>
    </div>
  )
}
