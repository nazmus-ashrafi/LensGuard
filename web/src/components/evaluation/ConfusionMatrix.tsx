import { useState } from "react"
import { ArrowUpRight } from "lucide-react"
import type { LeaderboardEntry, Sample } from "@/lib/api"
import { count, pct } from "@/lib/format"
import { Help } from "@/components/Help"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { ImageViewer } from "./ImageViewer"

const splits = { all: "Both splits", calibration: "Calibration", heldout: "Held-out" }
const cells = [
  { human: "ACCEPT", gate: true, title: "Both accepted", help: "The human accepted it and the gate agrees. No conflict." },
  { human: "ACCEPT", gate: false, title: "Blocked by gate", help: "The gate is stricter than the person. It would have blocked work a human was happy with." },
  { human: "REJECT", gate: true, title: "Passed by gate", help: "A human rejected this and the gate would have shipped it. For a quality gate, failing permissively can be the worse failure." },
  { human: "REJECT", gate: false, title: "Both rejected", help: "The human rejected it and the gate agrees. No conflict." },
] as const

type Evidence = { entry: LeaderboardEntry; samples: Sample[] }

function matches(sample: Sample, candidate: string, cell: typeof cells[number]) {
  return sample.verdict === cell.human && sample.gate?.[candidate] === cell.gate
}

export function Rate({ entry, samples, sensitivity }: Evidence & { sensitivity: boolean }) {
  const h = entry.heldout
  const rate = sensitivity ? h.sensitivity : h.specificity
  const total = sensitivity ? h.accepts : h.rejects
  const correct = count(rate, total)
  if (correct === null) return <span className="text-sm">Undefined · {total} {sensitivity ? "accepted" : "rejected"}</span>
  const cell = sensitivity ? cells[0] : cells[3]
  const group = samples.filter(s => s.split === "heldout" && matches(s, entry.candidate, cell))
  const label = `${correct} of ${total}`
  return (
    <>
      <strong className="block text-lg">{pct(rate)}</strong>
      {correct && group.length === correct ? (
        <ImageViewer {...cell} split={splits.heldout} entry={entry} samples={group}>
          <button className="studio-link">{label}</button>
        </ImageViewer>
      ) : <span>{label}</span>}
    </>
  )
}

export function ConfusionMatrix({ samples, entry }: Evidence) {
  const [split, setSplit] = useState<keyof typeof splits>("heldout")
  const scoped = samples.filter(s => split === "all" || s.split === split)
  const scored = scoped.filter(s => typeof s.gate?.[entry.candidate] === "boolean")
  const missing = scoped.length - scored.length
  return (
    <div className="min-w-0 space-y-4">
      <div className="flex flex-wrap items-center gap-1">
        <h4 className="font-semibold">Verdict comparison</h4>
        <Help title="verdict comparison">
          <p>The rows show the human verdict. The columns show what the gate would do at the fitted threshold. Choose a number to inspect the images behind it.</p>
          <p>Both splits combines the calibration and held-out images. Only the held-out results measure performance on images left out of fitting.</p>
        </Help>
        <span className="ml-auto text-sm text-muted-foreground">{scored.length} images</span>
      </div>
      <div className="inline-flex flex-wrap rounded-xl border p-0.5 text-sm font-semibold">
        {(Object.keys(splits) as (keyof typeof splits)[]).map(key => (
          <button key={key} aria-pressed={key === split} onClick={() => setSplit(key)}
            className={`min-h-9 rounded-lg border px-2 sm:px-3 ${key === split ? "silver-control" : "border-transparent text-muted-foreground hover:bg-muted"}`}>
            {splits[key]}
          </button>
        ))}
      </div>
      {missing > 0 && <p className="text-sm">{missing} images lack a recorded decision and are absent from the matrix.</p>}
      <div className="grid grid-cols-[.65fr_1fr_1fr] items-center gap-2 text-center text-sm text-muted-foreground">
        <span /><span>Gate passes</span><span>Gate blocks</span>
        {cells.map((cell, i) => {
          const group = scored.filter(s => matches(s, entry.candidate, cell))
          const agree = i === 0 || i === 3
          const button = (
            <button disabled={!group.length}
              className={`relative flex min-h-24 flex-col items-center justify-center gap-1 self-stretch rounded-xl border px-1 pt-2 text-foreground ${agree ? "bg-background enabled:hover:border-emerald-500/60 enabled:hover:bg-emerald-500/10" : "bg-red-500/5 enabled:hover:border-red-400/70 enabled:hover:bg-red-500/10"}`}>
              {!!group.length && <ArrowUpRight size={15} className="absolute top-1.5 right-1.5 text-muted-foreground" />}
              <strong className="text-2xl">{group.length}</strong>{cell.title}
            </button>
          )
          return (
            <div className="contents" key={cell.title}>
              {i % 2 === 0 && <span className="text-left">Human {i === 0 ? "accepted" : "rejected"}</span>}
              {group.length ? (
                <Tooltip delayDuration={250}>
                  <ImageViewer {...cell} entry={entry} split={splits[split]} samples={group}>
                    <TooltipTrigger asChild>{button}</TooltipTrigger>
                  </ImageViewer>
                  <TooltipContent className="max-w-72 text-sm">{cell.help}</TooltipContent>
                </Tooltip>
              ) : button}
            </div>
          )
        })}
      </div>
    </div>
  )
}
