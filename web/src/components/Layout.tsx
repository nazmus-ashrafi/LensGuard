import { createContext, useContext, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { Outlet } from "react-router-dom"
import type { Project } from "@/lib/api"
import { ThemeToggle } from "@/components/ThemeToggle"
import { TooltipProvider } from "@/components/ui/tooltip"

const HeaderSlot = createContext<HTMLDivElement | null>(null)

export function HeaderActions({ children }: { children: ReactNode }) {
  const slot = useContext(HeaderSlot)
  return slot ? createPortal(children, slot) : children
}

export function Layout({ project }: { project: Project | null }) {
  const [slot, setSlot] = useState<HTMLDivElement | null>(null)
  const label = project?.screen === "label"
  const width = label ? "label-width" : "w-[min(1200px,93%)]"
  return (
    <TooltipProvider>
      <header className="border-b bg-card">
        <div className={`mx-auto flex min-h-[4.45rem] flex-wrap items-center gap-x-1 sm:gap-x-4 gap-y-2 py-3 ${width}`}>
          <div className="flex items-center gap-2.5 text-xl max-sm:gap-1 max-sm:text-base font-bold tracking-tight">
            <img src="/mark.svg" alt="" className="h-8 dark:hidden" />
            <img src="/mark-dark.svg" alt="" className="hidden h-8 dark:block" />
            LensGuard
          </div>
          {project && <span className="max-w-[35%] truncate border-l pl-4 text-muted-foreground max-sm:hidden"
            title={project.root}>
            {label ? project.name ?? "Label" : "Report"}
          </span>}
          <div ref={setSlot} className={`ml-auto flex items-center ${label ? "max-md:order-last max-md:w-full md:mx-auto" : "[&+button]:ml-0"}`} />
          <ThemeToggle />
        </div>
      </header>
      <main className={`mx-auto py-7 [overflow-wrap:anywhere] ${width}`}>
        <HeaderSlot.Provider value={slot}><Outlet /></HeaderSlot.Provider>
      </main>
    </TooltipProvider>
  )
}
