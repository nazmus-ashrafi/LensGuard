import { Outlet } from "react-router-dom"
import { Nav } from "@/components/Nav"
import { TooltipProvider } from "@/components/ui/tooltip"

export function Layout() {
  return (
    <TooltipProvider>
      <div className="mx-auto flex min-h-svh max-w-5xl flex-col px-4">
      <header className="flex flex-col gap-3 border-b border-border py-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-xl font-semibold text-foreground">LensGuard</h1>
          <p className="text-sm text-muted-foreground">
            Which metric can stand in for human judgement — and whether any can.
          </p>
        </div>
        <Nav />
      </header>

      <main className="flex-1 py-8">
        <Outlet />
      </main>

      <footer className="border-t border-border py-4 text-xs text-muted-foreground">
        Running locally. Nothing on this page left your machine.
      </footer>
      </div>
    </TooltipProvider>
  )
}
