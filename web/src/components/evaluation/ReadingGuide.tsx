import { useState } from "react"
import { BookOpen } from "lucide-react"
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import type { LeaderboardEntry } from "@/lib/api"
import { count, signed } from "@/lib/format"
import { outcome, outcomes, position } from "@/lib/results"
import { HeldOutMeter, MeterScale, Verdict } from "./HeldOutMeter"

function Agreement({ entry }: { entry: LeaderboardEntry }) {
  const h = entry.heldout
  const j = h.youden_j
  return (
    <div className="space-y-3 rounded-xl border bg-background p-4">
      <div className="flex flex-wrap justify-between gap-2">
        <strong>{h.n} held-out images</strong>
        <Verdict p={h} />
      </div>
      {j !== null && (
        <div className="relative mx-1 pt-7">
          <strong className="absolute top-0 -translate-x-1/2 whitespace-nowrap text-base tabular-nums"
            style={{ left: `clamp(2rem, ${position(j)}%, 100% - 2rem)` }}>
            J {signed(j)}
          </strong>
          <HeldOutMeter p={h} />
          <MeterScale />
        </div>
      )}
      <p>{j === null ? "J is unavailable for this split." :
        "The dot shows agreement with human verdicts. Zero is chance and +1 is perfect agreement."}</p>
      {outcome(h) !== outcomes.missing ? (
        <div className="border-t pt-3">
          <strong>95% confidence interval · {signed(h.j_low)} to {signed(h.j_high)}</strong>
          <p>{outcome(h).help}</p>
        </div>
      ) : <p>{outcome(h).help}</p>}
    </div>
  )
}

function Decisions({ entry }: { entry: LeaderboardEntry }) {
  const { sensitivity, specificity, accepts, rejects } = entry.heldout
  const hits = count(sensitivity, accepts)
  const blocked = count(specificity, rejects)
  return (
    <div className="grid gap-3 sm:grid-cols-2 sm:gap-6">
      {hits !== null && sensitivity !== null && <div>
        <strong>Sensitivity · {(sensitivity * 100).toFixed(1)}%</strong>
        <p>{hits} of {accepts} human-accepted images passed.</p>
      </div>}
      {blocked !== null && specificity !== null && <div>
        <strong>Specificity · {(specificity * 100).toFixed(1)}%</strong>
        <p>{blocked} of {rejects} human-rejected images were blocked.</p>
      </div>}
    </div>
  )
}

export function ReadingGuide({ entries }: { entries: LeaderboardEntry[] }) {
  const [name, setName] = useState("")
  const entry = entries.find(e => e.candidate === name)
    ?? entries.find(e => outcome(e.heldout) !== outcomes.missing)
    ?? entries[0]

  return (
    <Dialog>
      <DialogTrigger aria-label="Reading guide" className="silver-control inline-flex min-h-11 items-center gap-2 px-3 text-sm font-semibold sm:text-base">
        <BookOpen size={18} /><span className="max-[370px]:hidden">Reading guide</span>
      </DialogTrigger>
      <DialogContent className="max-w-2xl space-y-4 rounded-2xl bg-card p-4 text-sm leading-relaxed sm:p-6">
        <DialogTitle className="pr-20 text-xl">Reading the report</DialogTitle>
        <div className="flex items-center gap-3">
          <span className="text-muted-foreground">Candidate</span>
          {entries.length === 1 ? <strong className="break-all">{entry.candidate}</strong> : (
            <Select value={entry.candidate} onValueChange={setName}>
              <SelectTrigger aria-label="Candidate" className="min-w-0 font-semibold"><SelectValue /></SelectTrigger>
              <SelectContent>
                {entries.map(e => <SelectItem key={e.candidate} value={e.candidate}>{e.candidate}</SelectItem>)}
              </SelectContent>
            </Select>
          )}
        </div>
        <div className="space-y-4" aria-live="polite">
          <Agreement entry={entry} />
          <Decisions entry={entry} />
          {entry.ties_with.length > 0 && (
            <p className="break-words"><strong>Overlapping intervals</strong><br />
              The interval for {entry.candidate} overlaps {entry.ties_with.length === 1 ? "the one" : "those"} for{" "}
              {new Intl.ListFormat("en").format(entry.ties_with)}.{" "}
              {entry.heldout.beats_chance
                ? `This rules out automatic selection of ${entry.candidate}.`
                : "The report leaves these candidates unranked relative to each other."}
            </p>
          )}
        </div>
        <DialogDescription className="border-t pt-3">
          In the report, select a candidate name to see its charts or a linked count to inspect the images.
        </DialogDescription>
      </DialogContent>
    </Dialog>
  )
}
