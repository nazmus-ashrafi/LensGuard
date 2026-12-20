import { useEffect, useRef, useState, type ReactNode } from "react"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"

export function Help({ title, children }: { title: string; children: ReactNode }) {
  const [mode, setMode] = useState<"hover" | "pinned" | null>(null)
  const timer = useRef<number | undefined>(undefined)
  const cancel = () => window.clearTimeout(timer.current)
  useEffect(() => cancel, [])
  if (!children) return null

  function leave() {
    cancel()
    timer.current = window.setTimeout(() => setMode(value => value === "hover" ? null : value), 180)
  }

  return (
    <Popover open={mode !== null} onOpenChange={open => setMode(open ? "pinned" : null)}>
      <PopoverTrigger aria-label={`About ${title}`}
        onPointerEnter={event => {
          cancel()
          if (event.pointerType === "mouse" && !mode) setMode("hover")
        }}
        onPointerLeave={leave}
        onClick={event => {
          if (mode === "hover") {
            event.preventDefault()
            setMode("pinned")
          }
        }}
        className="group inline-grid size-7 shrink-0 place-items-center align-middle">
        <span className="silver-control grid size-5 place-items-center rounded-full text-xs font-bold group-hover:border-foreground">!</span>
      </PopoverTrigger>
      <PopoverContent collisionPadding={12} aria-label={title}
        onOpenAutoFocus={event => event.preventDefault()} onCloseAutoFocus={event => event.preventDefault()}
        onPointerEnter={cancel} onPointerLeave={leave}
        className="max-h-[min(70svh,var(--radix-popover-content-available-height))] w-[min(26rem,90vw)] space-y-2 overflow-auto rounded-xl text-left text-sm leading-relaxed font-normal tracking-normal whitespace-pre-line [overflow-wrap:anywhere]">
        {children}
      </PopoverContent>
    </Popover>
  )
}
