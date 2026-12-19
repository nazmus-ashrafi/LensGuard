import type { ReactNode } from "react"

import type { LeaderboardEntry } from "@/lib/api"
import { count, pct, signed } from "@/lib/format"
import { HeldOutMeter, Marker } from "@/components/evaluation/HeldOutMeter"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog"

/**
 * How to read the leaderboard, taught on its own leading row: the row is drawn again with
 * numbered markers on its digits, and each marker is explained with that row's numbers.
 */
export function ReadingGuide({ entry, verdict }: { entry: LeaderboardEntry; verdict: ReactNode }) {
  const p = entry.heldout
  const hits = count(p.sensitivity, p.accepts)
  const blocked = count(p.specificity, p.rejects)
  const lowSentence = p.beats_chance
    ? "It lies above 0, so the interval excludes chance."
    : "It lies at or below 0, so this evidence cannot tell the candidate from chance."
  const key: [number, ReactNode][] = [
    [1, <><b>{signed(p.youden_j)}</b> is the held-out J for {entry.candidate}: sensitivity + specificity − 1, measured on the {p.n} held-out images that played no part in fitting. 0 is chance and +1 is perfect agreement with the human verdicts.</>],
    [2, <><b>{signed(p.j_low)}</b> is the lower limit of the 95% interval, the weakest agreement these images still support. {lowSentence}</>],
    [3, <><b>{signed(p.j_high)}</b> is the upper limit, the strongest agreement they support. The true J plausibly lies anywhere along the band between <Marker n={2} /> and <Marker n={3} />.</>],
    [4, <>The vertical line is J = 0, chance. A band entirely to its right beats chance; a band that crosses it does not.</>],
    [5, <><b>{entry.threshold?.toFixed(4)}</b> is the threshold, fitted on the calibration split to maximise J there. A score on its passing side counts as accept.</>],
    [6, <>The verdict; the Verdicts box explains each one.</>],
    [7, <><b>{pct(p.sensitivity)} ({hits}/{p.accepts})</b> is the sensitivity: of the {p.accepts} images people accepted, {hits} passed.</>],
    [8, <><b>{pct(p.specificity)} ({blocked}/{p.rejects})</b> is the specificity: of the {p.rejects} images people rejected, {blocked} were blocked.</>],
  ]
  return (
    <Dialog>
      <DialogTrigger className="rounded-full border border-blue-600 bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700 hover:bg-blue-100 dark:bg-blue-950 dark:text-blue-300">
        How to read this table
      </DialogTrigger>
      <DialogContent className="max-w-6xl">
        <DialogTitle>How to read this table</DialogTitle>
        <DialogDescription className="mb-4">
          Worked on the first row of this report, with its own numbers.
        </DialogDescription>
        <div className="grid gap-4 md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <section className="rounded-md border p-4 text-sm">
            <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              How to read a row
            </h4>
            <div className="mb-4 grid grid-cols-[110px_minmax(0,1fr)] items-center xl:grid-cols-[110px_minmax(260px,330px)_auto_auto] gap-3 rounded-md border border-dashed border-blue-300 px-3 pb-1 pt-3">
              <div>
                <div className="font-mono text-sm font-semibold">{entry.candidate}</div>
                <div className="text-xs text-muted-foreground">
                  threshold {entry.threshold?.toFixed(4)}
                  <Marker n={5} />
                </div>
              </div>
              <HeldOutMeter p={p} markers />
              <div className="text-xs text-muted-foreground">
                  sensitivity {pct(p.sensitivity)} ({hits}/{p.accepts})<Marker n={7} />
                  <br />
                  specificity {pct(p.specificity)} ({blocked}/{p.rejects})<Marker n={8} />
              </div>
              <div className="flex items-center">{verdict}<Marker n={6} /></div>
            </div>
            <ol className="space-y-2">
              {key.map(([n, text]) => (
                <li key={n} className="grid grid-cols-[22px_1fr] gap-1.5">
                  <span className="pt-0.5"><Marker n={n} /></span>
                  <span>{text}</span>
                </li>
              ))}
            </ol>
          </section>
          <section className="rounded-md border p-4 text-sm">
            <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Verdicts
            </h4>
            <dl className="space-y-2.5">
              <div><dt className="font-semibold text-emerald-600 dark:text-emerald-400">beats chance</dt>
                <dd>The whole interval lies above 0, so agreement with the human verdicts is better than chance on these images.</dd></div>
              <div><dt className="font-semibold text-amber-600 dark:text-amber-400">ties …</dt>
                <dd>The interval overlaps the named candidates' intervals, so this evidence cannot order them.</dd></div>
              <div><dt className="font-semibold text-destructive">no better than chance</dt>
                <dd>The interval reaches 0 or below and overlaps no other candidate.</dd></div>
            </dl>
            <p className="mt-3 border-t pt-3">
              A gate is frozen only when one candidate beats chance and its interval overlaps no
              other candidate's.
            </p>
          </section>
        </div>
      </DialogContent>
    </Dialog>
  )
}
