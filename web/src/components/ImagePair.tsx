import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { Minus, Plus, ZoomIn } from "lucide-react"
import { Button } from "@/components/ui/button"
import { imageUrl, referenceUrl } from "@/lib/api"
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "@/components/ui/dialog"

type ImageName = "Reference" | "Output"
type Events = { onReady?: (name: ImageName) => void; onFailure?: (name: ImageName) => void }
type Dimensions = { width: number; height: number }
const zoomStep = 1.25
const maxZoom = 16

function Inspection({ name, src, size }: { name: ImageName; src: string; size: Dimensions }) {
  const viewport = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; y: number } | null>(null)
  const focus = useRef({ x: 0.5, y: 0.5 })
  const [zoom, setZoom] = useState<number | null>(null)
  const [density, setDensity] = useState(window.devicePixelRatio)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const update = () => setDensity(window.devicePixelRatio)
    const query = window.matchMedia?.(`(resolution: ${density}dppx)`)
    query?.addEventListener("change", update)
    return () => query?.removeEventListener("change", update)
  }, [density])

  function changeZoom(next: number | "in" | "out" | null) {
    const box = viewport.current!
    focus.current = zoom === null ? { x: 0.5, y: 0.5 } : {
      x: (box.scrollLeft + box.clientWidth / 2) / box.scrollWidth,
      y: (box.scrollTop + box.clientHeight / 2) / box.scrollHeight,
    }
    const fit = density * Math.min(box.clientWidth / size.width, box.clientHeight / size.height)
    const current = zoom ?? fit
    if (next === "in") setZoom(Math.min(current * zoomStep, Math.max(maxZoom, fit * zoomStep)))
    else if (next === "out") setZoom(current / zoomStep)
    else setZoom(next)
  }

  useLayoutEffect(() => {
    const box = viewport.current
    if (!box) return
    box.scrollLeft = box.scrollWidth * focus.current.x - box.clientWidth / 2
    box.scrollTop = box.scrollHeight * focus.current.y - box.clientHeight / 2
  }, [zoom, density])

  return (
    <>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 pr-20">
        <DialogTitle>{name}</DialogTitle>
        <span className="text-sm tabular-nums text-muted-foreground">{size.width} × {size.height} px</span>
      </div>
      {failed ? <p role="alert">The image could not be loaded.</p> : (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" variant={zoom === null ? "default" : "outline"} aria-pressed={zoom === null}
              onClick={() => changeZoom(null)}>Fit</Button>
            <Button size="sm" variant={zoom === 1 ? "default" : "outline"} aria-pressed={zoom === 1}
              onClick={() => changeZoom(1)}>100%</Button>
            <Button size="icon-sm" variant="outline" aria-label="Zoom out" onClick={() => changeZoom("out")}
              disabled={zoom !== null && zoom * Math.min(size.width, size.height) <= density}><Minus /></Button>
            <span aria-live="polite" className="min-w-14 text-center text-sm tabular-nums">
              {zoom === null ? "Auto" : `${Number((zoom * 100).toPrecision(4))}%`}
            </span>
            <Button size="icon-sm" variant="outline" aria-label="Zoom in" onClick={() => changeZoom("in")}
              disabled={zoom !== null && zoom >= maxZoom}><Plus /></Button>
          </div>
          <div ref={viewport} tabIndex={0} role="region" aria-label={`${name} inspection area`}
            className="min-h-0 flex-1 overflow-auto overscroll-contain rounded-lg bg-muted focus-visible:ring-2 focus-visible:ring-ring">
            <div className={zoom === null ? "h-full" : "flex min-h-full min-w-full w-max cursor-grab active:cursor-grabbing"}
              onPointerDown={(e) => {
                if (zoom === null || e.pointerType === "touch" || e.button !== 0) return
                const box = viewport.current!
                drag.current = { x: e.clientX + box.scrollLeft, y: e.clientY + box.scrollTop }
                e.currentTarget.setPointerCapture(e.pointerId)
              }}
              onLostPointerCapture={() => { drag.current = null }}
              onPointerMove={(e) => {
                if (!drag.current || !e.currentTarget.hasPointerCapture(e.pointerId)) return
                viewport.current!.scrollLeft = drag.current.x - e.clientX
                viewport.current!.scrollTop = drag.current.y - e.clientY
              }}>
              <img src={src} alt={name} draggable={false} onError={() => setFailed(true)}
                className={zoom === null ? "size-full object-contain" : "m-auto max-w-none shrink-0 select-none"}
                style={zoom === null ? undefined : { width: size.width * zoom / density, height: size.height * zoom / density }} />
            </div>
          </div>
          <p className="text-xs text-muted-foreground">100% targets one display pixel per image pixel. Drag or scroll to pan.</p>
        </>
      )}
    </>
  )
}

function ImageFigure({ name, src, onReady, onFailure }: Events & { name: ImageName; src: string }) {
  const [failed, setFailed] = useState(false)
  const [size, setSize] = useState<Dimensions | null>(null)
  return (
    <figure className="min-w-0">
      <figcaption className="mb-2 flex flex-wrap items-center justify-between gap-1 font-medium">
        <span className="font-semibold text-caption">{name}</span>
        {size && <span className="flex items-center gap-1 text-xs tabular-nums text-muted-foreground">
          {size.width} × {size.height} <ZoomIn aria-hidden size={14} />
        </span>}
      </figcaption>
      {failed ? <p role="alert">{name} image could not be loaded. Check the project files and reload.</p> : (
        <Dialog>
          <DialogTrigger disabled={!size} aria-label={`Enlarge ${name}`} className="block w-full cursor-zoom-in! rounded-xl">
            <img src={src} alt={name} onLoad={({ currentTarget }) => {
                setSize({ width: currentTarget.naturalWidth, height: currentTarget.naturalHeight })
                onReady?.(name)
              }}
              onError={() => { setFailed(true); onFailure?.(name) }}
              className="aspect-square w-full rounded-xl bg-muted object-contain" />
          </DialogTrigger>
          <DialogContent aria-describedby={undefined} className="flex h-[94svh] max-h-[94svh] max-w-[96vw] flex-col gap-3 rounded-2xl bg-card p-4 sm:p-6">
            {size && <Inspection name={name} src={src} size={size} />}
          </DialogContent>
        </Dialog>
      )}
    </figure>
  )
}

export function ImagePair({ id, reference, ...events }: Events & { id: string; reference: boolean }) {
  return (
    <div key={id} className={reference ? "grid gap-4 sm:grid-cols-2 sm:gap-5" : "mx-auto max-w-[min(60svh,100%)]"}>
      {reference && <ImageFigure name="Reference" src={referenceUrl(id)} {...events} />}
      <ImageFigure name="Output" src={imageUrl(id)} {...events} />
    </div>
  )
}

export function Prompt({ text }: { text: string }) {
  return <><span className="text-caption">Prompt:</span> {text}</>
}

export function Selected() {
  return <span className="inline-block rounded bg-slate-200 px-2 py-0.5 text-xs font-semibold text-slate-900">Selected</span>
}
