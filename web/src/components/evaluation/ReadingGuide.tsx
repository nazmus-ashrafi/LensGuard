import { useCallback, useState, type ReactNode } from "react"
import { BookOpen } from "lucide-react"
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import type { LeaderboardEntry } from "@/lib/api"
import { count, pct, signed } from "@/lib/format"
import { outcome, outcomes, position, thresholdText } from "@/lib/results"
import { HeldOutMeter, Verdict } from "./HeldOutMeter"

export function ReadingGuide({ entry: e }: { entry: LeaderboardEntry }) {
  const [active, setActive] = useState<number | null>(null)
  const [hovered, setHovered] = useState<number | null>(null)
  const h = e.heldout
  const { youden_j: j, j_low: low, j_high: high, accepts, rejects, sensitivity, specificity } = h
  const hits = count(sensitivity, accepts)
  const blocked = count(specificity, rejects)
  const example = j !== null && low !== null && high !== null && hits !== null && blocked !== null && e.threshold !== null
  const [width, setWidth] = useState(0)
  const track = useCallback((node: HTMLDivElement | null) => {
    if (!node) return
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  const nearZero = j !== null && Math.abs(j) * width / 2 < 88
  const narrowBand = high !== null && low !== null && (high - low) * width / 2 < 62
  const notes = [
    <>{signed(j)} is the held-out J for {e.candidate} — sensitivity + specificity − 1, measured on the {h.n} held-out images that played no part in fitting. 0 is chance and +1 is perfect agreement with the human verdicts.</>,
    <>{signed(low)} is the lower limit of the 95% confidence interval (CI) for J.</>,
    <>{signed(high)} is its upper limit. The band between the two limits shows uncertainty in the estimate.</>,
    <>The vertical line marks J = 0, the chance benchmark. Check where the entire band falls relative to that line.</>,
    <>{thresholdText(e)} is the threshold, fitted on the calibration split to maximise J there. {e.rating_rule ?? "A score on its passing side counts as accept."}</>,
    <>“<Verdict p={h} />” — {outcome(h).help}</>,
    <>{pct(sensitivity)} ({hits}/{accepts}) is the sensitivity. Of the {accepts} images people accepted, {hits} passed.</>,
    <>{pct(specificity)} ({blocked}/{rejects}) is the specificity. Of the {rejects} images people rejected, {blocked} were blocked.</>,
  ]

  function linked(n: number, content: ReactNode, note = false, style = "") {
    const id = note ? "note" : "mark"
    const other = note ? "mark" : "note"
    return (
      <button key={n} id={`guide-${id}-${n}`} aria-controls={`guide-${other}-${n}`}
        onPointerEnter={() => setHovered(n)} onPointerLeave={() => setHovered(null)}
        onClick={() => {
          setActive(n)
          document.getElementById(`guide-${other}-${n}`)?.scrollIntoView({ block: "nearest" })
        }}
        className={`flex rounded-lg p-1 text-left hover:bg-muted ${(hovered ?? active) === n ? "bg-silver ring-1 ring-silver-edge" : ""} ${style || "items-start gap-2"}`}>
        <span className="grid size-6 shrink-0 place-items-center rounded-full bg-slate-200 text-sm font-bold text-slate-950">{n}</span>
        <span>{content}</span>
      </button>
    )
  }

  function marker(n: number, x: number, text: string, above: boolean, stagger: boolean) {
    return (
      <div className={`absolute -translate-x-1/2 ${above ? "bottom-1/2 mb-3.5" : "top-1/2 mt-3.5"}`}
        style={{ left: position(x) + "%" }}>
        {stagger && <span className={`absolute left-1/2 h-14 border-l border-dotted ${above ? "top-full" : "bottom-full"}`} />}
        {linked(n, text, false, `items-center gap-0 whitespace-nowrap text-sm font-semibold ${above ? "flex-col-reverse" : "flex-col"} ${stagger ? (above ? "mb-14" : "mt-14") : ""}`)}
      </div>
    )
  }

  return (
    <Dialog>
      <DialogTrigger aria-label="Reading guide" className="silver-control inline-flex min-h-11 items-center gap-2 px-3 text-sm font-semibold sm:text-base">
        <BookOpen size={18} /><span className="max-[370px]:hidden">Reading guide</span>
      </DialogTrigger>
      <DialogContent className="max-h-[94svh] max-w-[71rem] rounded-2xl bg-card p-4 sm:px-7">
        <DialogTitle className="mb-4 py-2 pr-20 text-xl">Reading the report</DialogTitle>
        <DialogDescription className="sr-only">Select a number to highlight its matching explanation or measurement.</DialogDescription>
        {example && <>
          <div className="rounded-xl border bg-background p-4 sm:p-6">
            <div className="flex flex-wrap items-baseline gap-3">
              <strong>{e.candidate}</strong><span className="text-sm text-muted-foreground">Held-out J · 95% CI</span>
            </div>
            <div className="grid items-center gap-5 lg:grid-cols-[1.2fr_1fr]">
              <div className={`relative flex items-center gap-4 px-1 text-sm ${nearZero || narrowBand ? "h-64" : "h-36"}`}>
                −1
                <div ref={track} className="relative flex-1">
                  <HeldOutMeter p={h} />
                  {marker(1, j, "J " + signed(j), true, nearZero)}
                  {marker(2, low, signed(low), false, false)}
                  {marker(3, high, signed(high), false, narrowBand)}
                  {marker(4, 0, "0 · Chance", true, false)}
                </div>
                +1
              </div>
              <div className="grid gap-3 sm:grid-cols-2 lg:border-l lg:pl-5">
                {[
                  ["Threshold", thresholdText(e)], ["Verdict", <Verdict key="verdict" p={h} />],
                  ["Sensitivity", `${pct(sensitivity)} · ${hits}/${accepts}`],
                  ["Specificity", `${pct(specificity)} · ${blocked}/${rejects}`],
                ].map(([label, value], i) => linked(i + 5, <>
                  <span className="block text-sm text-muted-foreground">{label}</span>
                  <span className="font-semibold">{value}</span>
                </>, false, "items-center gap-2"))}
              </div>
            </div>
          </div>
          <div className="my-4 grid gap-x-6 gap-y-2 leading-snug md:grid-flow-col md:grid-cols-2 md:grid-rows-[repeat(4,auto)]">
            {notes.map((note, i) => linked(i + 1, note, true))}
          </div>
        </>}
        <h3 className="border-t pt-3 font-semibold">Candidate verdicts</h3>
        <div className="grid gap-4 border-b py-3 text-sm sm:grid-cols-3">
          {[outcomes.positive, outcomes.uncertain, outcomes.negative].map(item => (
            <p key={item.label}><strong className={`block ${item.colour}`}>{item.label}</strong>{item.help}</p>
          ))}
        </div>
        <p className="my-3 text-sm"><strong>Overlaps with</strong> lists candidates whose intervals share values with this one. Overlap prevents LensGuard from ranking those candidates against each other. It does not prove they perform equally.</p>
        <h3 className="font-semibold">What is a gate?</h3>
        <p className="mt-1 text-sm">A gate compares an image’s score with the fitted threshold to pass it or flag it for review. Open a verdict count to inspect the actual images. Under Sensitivity and Specificity, the links show the accepted and rejected images the gate got right.</p>
      </DialogContent>
    </Dialog>
  )
}
