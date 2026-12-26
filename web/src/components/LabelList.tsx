import { useEffect, useRef, useState, type KeyboardEvent } from "react"
import { List } from "lucide-react"
import { getLabelQueue, type LabelQueue, type Verdict } from "@/lib/api"
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Selected } from "@/components/ImagePair"
import { ErrorNote } from "@/components/ErrorNote"

export function VerdictLabel({ verdict }: { verdict: Verdict | null }) {
  if (verdict === "accept") return <span className="font-medium text-emerald-700 dark:text-emerald-300">Accepted</span>
  if (verdict === "reject") return <span className="font-medium text-red-700 dark:text-red-300">Rejected</span>
  return <span className="text-muted-foreground">Unlabelled</span>
}

type QueueProps = { state: LabelQueue; select: (index: number) => void }

export function LabelList({ state, busy, select }: QueueProps & { busy: boolean }) {
  const [open, setOpen] = useState(false)
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger disabled={busy} className="silver-control flex min-h-11 items-center gap-2 px-3 font-semibold">
        <List size={19} /> Queue
      </DialogTrigger>
      {open && <Queue state={state} select={index => { setOpen(false); select(index) }} />}
    </Dialog>
  )
}

function Queue({ state, select }: QueueProps) {
  const [page, setPage] = useState(state)
  const [cursor, setCursor] = useState(state.index)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState("")
  const active = useRef<HTMLButtonElement>(null)
  const size = page.page_size
  const total = page.counts.samples
  const start = page.index - page.index % size
  const focus = () => {
    active.current?.focus({ preventScroll: true })
    active.current?.scrollIntoView?.({ block: "nearest" })
  }
  useEffect(focus, [cursor])

  async function browse(index: number) {
    if (loading || index < 0 || index >= total) return
    setError("")
    if (index < start || index >= start + size) {
      setLoading(true)
      try {
        setPage(await getLabelQueue(index))
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
        return
      } finally {
        setLoading(false)
      }
    }
    if (cursor === index) focus()
    setCursor(index)
  }

  function navigate(event: KeyboardEvent) {
    if (event.metaKey || event.ctrlKey || event.altKey) return
    const target: Record<string, number> = {
      ArrowDown: cursor + 1, ArrowUp: cursor - 1,
      ArrowLeft: start - size, ArrowRight: start + size,
    }
    if (!Object.hasOwn(target, event.key)) return
    event.preventDefault()
    void browse(target[event.key])
  }

  return (
    <DialogContent className="flex max-h-[94svh] max-w-[42rem] flex-col gap-4 overflow-hidden rounded-2xl bg-card p-5"
      onKeyDown={navigate} onOpenAutoFocus={event => { event.preventDefault(); focus() }}>
      <div className="pr-20">
        <DialogTitle className="text-xl">Image queue</DialogTitle>
        <DialogDescription>↑ ↓ Browse images · Enter to open</DialogDescription>
      </div>
      <div aria-busy={loading} className="grid gap-2 overflow-y-auto p-1 sm:grid-flow-col sm:grid-cols-2 sm:grid-rows-[var(--rows)]"
        style={{ "--rows": `repeat(${Math.ceil(size / 2)}, minmax(min-content, 1fr))` } as React.CSSProperties}>
        {page.images.map((image, offset) => {
          const index = start + offset
          const selected = index === state.index
          const name = page.locked ? image.filename || image.sample_id : `Image ${index + 1}`
          return (
            <button key={image.sample_id} title={page.locked ? image.sample_id : undefined} type="button" ref={cursor === index ? active : null}
              onFocus={() => setCursor(index)} onClick={() => { if (!loading) select(index) }}
              aria-current={selected} aria-label={`${name}, ${image.verdict ? image.verdict + "ed" : "unlabelled"}${selected ? ", selected" : ""}`}
              className={`flex min-w-0 items-center gap-3 rounded-xl border p-2 text-left focus-visible:outline-dashed ${selected ? "border-silver-edge bg-silver" : "hover:border-emerald-500 hover:bg-emerald-500/10"}`}>
              <img alt="" src={image.thumbnail_url} className="size-14 shrink-0 rounded-md object-cover" />
              <span className="min-w-0 flex-1 space-y-1">
                <span className="block text-sm font-semibold [overflow-wrap:anywhere]">{name}</span>
                <span className="flex flex-wrap items-center justify-between gap-1 text-sm">
                  <VerdictLabel verdict={image.verdict} />
                  {selected && <Selected />}
                </span>
              </span>
            </button>
          )
        })}
      </div>
      {error && <ErrorNote title="Could not read the queue" error={error} />}
      <div className="flex flex-wrap items-center justify-between gap-1 border-t pt-3 text-sm [&_button]:min-h-11 [&_button]:rounded-xl [&_button]:border [&_button]:px-2 [&_button]:font-semibold [&_button:disabled]:opacity-45 [&_button:hover]:bg-muted">
        <button disabled={loading || !start} aria-label="Previous page" onClick={() => browse(start - size)}><span>←</span><span className="min-[370px]:inline hidden"> Previous</span></button>
        <span role="status">{loading ? "Reading images…" : `Page ${start / size + 1} of ${Math.ceil(total / size)}`}</span>
        <button disabled={loading || start + size >= total} aria-label="Next page" onClick={() => browse(start + size)}><span className="min-[370px]:inline hidden">Next </span>→</button>
      </div>
    </DialogContent>
  )
}
