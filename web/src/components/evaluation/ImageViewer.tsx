import { useEffect, useRef, useState, type ReactElement, type KeyboardEvent } from "react"
import { ArrowLeft, ArrowRight } from "lucide-react"
import { imageUrl, referenceUrl, reportSampleDetails, scoreOf, type LeaderboardEntry, type Sample } from "@/lib/api"
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import { Help } from "@/components/Help"
import { ImagePair, Prompt, Selected } from "@/components/ImagePair"
import { SampleInfo } from "./SampleInfo"

type ViewerProps = {
  samples: Sample[]
  entry: LeaderboardEntry
  title: string
  split: string
  help: string
}

export function ImageViewer({ children, ...props }: ViewerProps & { children: ReactElement }) {
  const [open, setOpen] = useState(false)
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>{children}</DialogTrigger>
      {open && <Viewer {...props} />}
    </Dialog>
  )
}

function Viewer({ samples, entry, title, split, help }: ViewerProps) {
  const [index, setIndex] = useState(0)
  const selected = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const sample = samples[index]
  const score = scoreOf(sample, entry.candidate)
  useEffect(() => {
    selected.current?.scrollIntoView({ block: "nearest", inline: "nearest" })
    if (panel.current) panel.current.scrollTop = 0
  }, [index])

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    if (event.altKey || event.ctrlKey || event.metaKey || !event.currentTarget.contains(event.target as Node)) return
    const offsets: Record<string, number> = {
      ArrowLeft: index - 1, ArrowUp: index - 1, ArrowDown: index + 1, ArrowRight: index + 1,
      Home: 0, End: samples.length - 1,
    }
    if (!Object.hasOwn(offsets, event.key)) return
    event.preventDefault()
    setIndex(Math.max(0, Math.min(offsets[event.key], samples.length - 1)))
  }

  return (
    <DialogContent className="flex h-[94svh] max-h-[94svh] w-[96vw] max-w-[100rem] flex-col overflow-hidden rounded-2xl bg-card p-0 [overflow-wrap:anywhere]"
      onKeyDown={navigate}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b p-4 pr-24">
        <div>
          <div className="flex items-center gap-1">
            <DialogTitle className="text-lg">{title}</DialogTitle>
            <Help title={title}><p>{help}</p></Help>
          </div>
          <DialogDescription>{entry.candidate} · {split} · {samples.length} images</DialogDescription>
        </div>
        <div className="flex items-center gap-4 tabular-nums [&_button]:grid [&_button]:size-11 [&_button]:place-items-center [&_button]:rounded-xl [&_button]:border [&_button:disabled]:opacity-40 [&_button:hover]:bg-muted">
          <button aria-label="Previous image" disabled={!index} onClick={() => setIndex(index - 1)}><ArrowLeft size={18} /></button>
          <span aria-live="polite">{index + 1} / {samples.length}</span>
          <button aria-label="Next image" disabled={index === samples.length - 1} onClick={() => setIndex(index + 1)}><ArrowRight size={18} /></button>
        </div>
      </div>
      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        <div className="flex max-h-[25svh] shrink-0 gap-2 overflow-auto border-b bg-background p-3 md:max-h-none md:w-[min(21vw,17rem)] md:flex-col md:border-r md:border-b-0">
          {samples.map((item, i) => (
            <HoverCard key={item.sample_id} openDelay={300} closeDelay={80}>
              <HoverCardTrigger asChild>
                <button ref={i === index ? selected : null} aria-current={index === i}
                  onClick={() => setIndex(i)} tabIndex={index === i ? 0 : -1}
                  className={`flex w-56 shrink-0 items-center gap-2 rounded-xl border p-2 text-left text-sm md:w-full ${i === index ? "border-silver-edge bg-silver" : "border-transparent hover:border-emerald-500 hover:bg-emerald-500/10"}`}>
                  <img alt="" src={imageUrl(item.sample_id)} loading="lazy" className="size-14 shrink-0 rounded-md object-cover lg:size-16" />
                  <span>{item.image.split(/[\\/]/).pop() || item.sample_id}
                    {i === index && <span className="mt-1 block"><Selected /></span>}
                  </span>
                </button>
              </HoverCardTrigger>
              <HoverCardContent side="right" collisionPadding={12}
                className="max-h-[80svh] w-[min(26rem,90vw)] overflow-auto rounded-xl [overflow-wrap:anywhere]">
                <div className="mb-3 flex gap-2">
                  {item.reference && <img alt="Reference" src={referenceUrl(item.sample_id)} className="max-h-36 min-w-0 flex-1 object-contain" />}
                  <img alt="Output" src={imageUrl(item.sample_id)} className="max-h-36 min-w-0 flex-1 object-contain" />
                </div>
                <SampleInfo details={reportSampleDetails(item)} />
              </HoverCardContent>
            </HoverCard>
          ))}
        </div>
        <div ref={panel} className="min-w-0 flex-1 overflow-auto p-4 lg:p-6">
          <div className="mx-auto flex min-h-full max-w-[max(36rem,calc(188svh-500px))] flex-col justify-center gap-4">
            {sample.prompt && <h3 className="text-lg font-semibold"><Prompt text={sample.prompt} /></h3>}
            <ImagePair id={sample.sample_id} reference={Boolean(sample.reference)} />
            <div className="text-sm">
              {sample.split === "heldout" ? "Held-out" : "Calibration"} · {entry.candidate} score {score ?? "unavailable"}
              {entry.threshold !== null && <> · Threshold {entry.threshold}</>}
              <Help title="image details"><SampleInfo details={reportSampleDetails(sample)} /></Help>
            </div>
          </div>
        </div>
      </div>
    </DialogContent>
  )
}
