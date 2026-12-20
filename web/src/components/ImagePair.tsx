import { useState } from "react"
import { imageUrl, referenceUrl } from "@/lib/api"
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "@/components/ui/dialog"

type ImageName = "Reference" | "Output"
type Events = { onReady?: (name: ImageName) => void; onFailure?: (name: ImageName) => void }

function ImageFigure({ name, src, onReady, onFailure }: Events & { name: ImageName; src: string }) {
  const [failed, setFailed] = useState(false)
  return (
    <figure className="min-w-0">
      <figcaption className="mb-2 font-medium">{name}</figcaption>
      {failed ? <p role="alert">{name} image could not be loaded. Check the project files and reload.</p> : (
        <Dialog>
          <DialogTrigger aria-label={`Enlarge ${name}`} className="block w-full cursor-zoom-in! rounded-xl">
            <img src={src} alt={name} onLoad={() => onReady?.(name)}
              onError={() => { setFailed(true); onFailure?.(name) }}
              className="aspect-square w-full rounded-xl bg-muted object-contain" />
          </DialogTrigger>
          <DialogContent aria-describedby={undefined} className="max-h-[96svh] max-w-[96vw] rounded-2xl bg-card">
            <DialogTitle>{name}</DialogTitle>
            <img src={src} alt={name} className="mx-auto mt-4 max-h-[78svh] object-contain" />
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

export function Selected() {
  return <span className="inline-block rounded bg-slate-200 px-2 py-0.5 text-xs font-semibold text-slate-900">Selected</span>
}
