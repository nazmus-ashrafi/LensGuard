import { Outlet } from "react-router-dom"
import { Nav } from "@/components/Nav"
import { TooltipProvider } from "@/components/ui/tooltip"
import { env } from "@/lib/env"

export function Layout() {
  return (
    <TooltipProvider>
      <div className="mx-auto flex min-h-svh max-w-5xl flex-col px-4">
      <header className="flex flex-col gap-3 border-b border-border py-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-xl font-semibold text-foreground">LensGuard</h1>
          <p className="text-sm text-muted-foreground">A visual asset quality gate.</p>
        </div>
        <Nav />
      </header>

      <main className="flex-1 py-8">
        <Outlet />
      </main>

      <footer className="border-t border-border py-4 text-xs text-muted-foreground">
        Backend: <code className="font-mono">{env.SPACE_ID}</code> · generated assets and
        rejections expire after 30 days.
      </footer>
      </div>
    </TooltipProvider>
  )
}
