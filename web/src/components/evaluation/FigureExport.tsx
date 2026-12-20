import { useState } from "react"
import { Download } from "lucide-react"
import { downloadFigure, type LeaderboardEntry } from "@/lib/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"

export function FigureExport({ entry, runId }: { entry: LeaderboardEntry; runId: string }) {
  const [chart, setChart] = useState(entry.roc ? "roc" : "agreement")
  const [style, setStyle] = useState("studio")
  const [format, setFormat] = useState("pdf")
  const [split, setSplit] = useState("heldout")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")

  async function download() {
    setBusy(true)
    setError("")
    try {
      await downloadFigure({
        run_id: runId, candidate: entry.candidate, chart, split, style, format,
        dark: String(document.documentElement.classList.contains("dark")),
      })
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog onOpenChange={() => setError("")}>
      <DialogTrigger asChild>
        <Button variant="outline" size="sm" aria-label={`Export figure for ${entry.candidate}`}>
          <Download />Export figure
        </Button>
      </DialogTrigger>
      <DialogContent className="max-w-md space-y-5">
        <div className="space-y-1.5 pr-16">
          <DialogTitle>Export figure</DialogTitle>
          <DialogDescription className="break-words">
            {entry.candidate} · Drawn locally from the frozen report.
          </DialogDescription>
        </div>
        <fieldset disabled={busy} className="min-w-0 space-y-4 text-sm">
          <div className="space-y-2">
            <span className="font-medium">Figure</span>
            <Select value={chart} onValueChange={value => { setChart(value); setError("") }}>
              <SelectTrigger className="w-full" aria-label="Figure"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="roc" disabled={!entry.roc}>ROC curve</SelectItem>
                <SelectItem value="separation" disabled={entry.threshold === null}>Score separation · Calibration</SelectItem>
                <SelectItem value="matrix">Verdict comparison</SelectItem>
                <SelectItem value="agreement" disabled={entry.heldout.j_low === null}>Held-out J with 95% interval</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {chart === "matrix" && (
            <Select value={split} onValueChange={setSplit}>
              <SelectTrigger className="w-full" aria-label="Images"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="heldout">Held-out images</SelectItem>
                <SelectItem value="calibration">Calibration images</SelectItem>
                <SelectItem value="all">Both splits</SelectItem>
              </SelectContent>
            </Select>
          )}
          <RadioGroup value={style} onValueChange={setStyle} aria-label="Style" className="gap-2">
            {[
              ["studio", "Studio", "Uses the current light or dark theme."],
              ["publication", "Publication", "White background · 3.5-inch column width."],
            ].map(([value, title, hint]) => (
              <label key={value} className="flex cursor-pointer items-center gap-3 rounded-xl border p-3 has-[[data-state=checked]]:border-foreground/60 has-[[data-state=checked]]:bg-muted/50">
                <RadioGroupItem value={value} />
                <span><strong className="block">{title}</strong><span className="text-muted-foreground">{hint}</span></span>
              </label>
            ))}
          </RadioGroup>
          <RadioGroup value={format} onValueChange={setFormat} aria-label="Format" className="flex gap-5">
            {["pdf", "svg"].map(value => (
              <label key={value} className="flex cursor-pointer items-center gap-2">
                <RadioGroupItem value={value} />{value.toUpperCase()}
              </label>
            ))}
          </RadioGroup>
        </fieldset>
        {busy && <p role="status" className="text-sm text-muted-foreground">
          Drawing from the saved report. The first export can take longer while Matplotlib indexes local fonts.
        </p>}
        {error && <p role="alert" className="break-words text-sm text-destructive">{error}</p>}
        <Button className="w-full" disabled={busy} onClick={download}>
          <Download />{busy ? "Preparing download…" : `Download ${format.toUpperCase()}`}
        </Button>
      </DialogContent>
    </Dialog>
  )
}
