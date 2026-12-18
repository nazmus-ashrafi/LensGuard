import { useEffect, useRef } from "react"
import { ChevronLeft, ChevronRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { LabelQueue } from "@/lib/api"
import { cn } from "@/lib/utils"

interface Props {
  state: LabelQueue
  busy: boolean
  select: (index: number) => void
}

export function LabelList({ state, busy, select }: Props) {
  const { images, index, page_size: size, counts } = state
  const page = Math.floor(index / size)
  const total = Math.ceil(counts.samples / size)
  const active = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    const item = active.current
    const list = item?.closest("ul")
    if (!item || !list) return
    // Scroll only the list so the full-size image stays in view on small screens.
    const bounds = list.getBoundingClientRect()
    const rect = item.getBoundingClientRect()
    if (rect.top < bounds.top) list.scrollTop += rect.top - bounds.top
    if (rect.bottom > bounds.bottom) list.scrollTop += rect.bottom - bounds.bottom
  }, [index])

  return (
    <aside aria-label="Images" className="order-last min-w-0 rounded-lg border border-border bg-card md:order-first">
      <div className="flex items-center justify-between border-b border-border px-3 py-2">
        <h3 className="text-sm font-semibold">Images</h3>
        {total > 1 && (
          <div className="flex items-center gap-1">
            <Button size="icon-xs" variant="ghost" aria-label="Previous page"
              disabled={busy || page === 0} onClick={() => select((page - 1) * size)}>
              <ChevronLeft />
            </Button>
            <span className="text-xs tabular-nums">{page + 1} / {total}</span>
            <Button size="icon-xs" variant="ghost" aria-label="Next page"
              disabled={busy || page + 1 === total} onClick={() => select((page + 1) * size)}>
              <ChevronRight />
            </Button>
          </div>
        )}
      </div>
      <ul className="max-h-[40svh] space-y-1 overflow-y-auto p-1.5 md:max-h-[55svh]">
        {images.map((image, i) => {
          const position = page * size + i
          const current = position === index
          const status = image.verdict ? image.verdict + "ed" : "unlabelled"
          return (
            <li key={image.sample_id}>
              <button
                type="button"
                ref={current ? active : null}
                aria-current={current ? "true" : undefined}
                aria-label={`${image.sample_id}, ${status}`}
                title={image.sample_id}
                aria-disabled={busy}
                onClick={() => select(position)}
                className={cn(
                  "flex w-full items-center gap-2.5 rounded-md border p-1.5 text-left focus-visible:outline-2",
                  current ? "border-ring bg-muted" : "border-transparent hover:bg-muted/60",
                )}
              >
                <img src={image.thumbnail_url} alt="" loading="lazy" className="size-10 shrink-0 rounded object-cover" />
                <span className="min-w-0">
                  <span className="block break-all font-mono text-xs">{image.sample_id}</span>
                  <span className={cn("text-xs capitalize",
                    image.verdict === "accept" && "text-emerald-800 dark:text-emerald-300",
                    image.verdict === "reject" && "text-red-800 dark:text-red-300",
                    !image.verdict && "text-muted-foreground",
                  )}>{status}</span>
                </span>
              </button>
            </li>
          )
        })}
      </ul>
    </aside>
  )
}
