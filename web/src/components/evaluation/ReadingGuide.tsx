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
  const key: [number, ReactNode][] = [
    [1, <><b>{signed(p.youden_j)}</b> is the held-out J for {entry.candidate}: sensitivity + specificity − 1, measured on the {p.n} held-out images that played no part in fitting. 0 is chance and +1 is perfect agreement with the human verdicts.</>],
    [2, <><b>{signed(p.j_low)}</b> is the lower limit of the 95% confidence interval (CI) for J.</>],
    [3, <><b>{signed(p.j_high)}</b> is its upper limit. The band between <Marker n={2} /> and <Marker n={3} /> shows uncertainty in the estimate.</>],
    [4, <>The vertical line marks J = 0, the chance benchmark. Check where the entire band falls relative to that line.</>],
    [5, <><b>{entry.rating_rule ? entry.threshold : entry.threshold?.toFixed(4)}</b> is the threshold, fitted on the calibration split to maximise J there. A score on its passing side counts as accept. {entry.rating_rule}</>],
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
                  threshold {entry.rating_rule ? entry.threshold : entry.threshold?.toFixed(4)}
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
              <div><dt className="font-semibold">CI above 0</dt>
                <dd>The interval lies entirely above the chance benchmark.</dd></div>
              <div><dt className="font-semibold">CI includes 0</dt>
                <dd>The interval touches or crosses the benchmark.</dd></div>
              <div><dt className="font-semibold">CI below 0</dt>
                <dd>The interval lies entirely below the benchmark.</dd></div>
              <div><dt className="font-semibold">Overlaps</dt>
                <dd>The intervals share at least one value. This does not establish equal performance.</dd></div>
            </dl>
            <p className="mt-3 border-t pt-3">
              LensGuard requires a J interval entirely above 0 and no overlap with another
              candidate’s interval before it freezes a gate.
            </p>
          </section>
        </div>
      </DialogContent>
    </Dialog>
  )
}
