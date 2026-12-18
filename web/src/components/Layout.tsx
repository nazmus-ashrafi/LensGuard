import { Outlet } from "react-router-dom"
import { getProject } from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { Nav } from "@/components/Nav"
import { ScoreSourceProvider } from "@/components/ScoreBadge"
import { ThemeToggle } from "@/components/ThemeToggle"
import { TooltipProvider } from "@/components/ui/tooltip"

export function Layout() {
  // Which project the local server has open. Shown on every screen so the header confirms
  // which corpus you are looking at — you cd into a project and run `lensguard studio`, and
  // this is what tells you it is the right one. It stays absent while loading or if the server
  // is unreachable, rather than breaking the shell; a dead server is reported by the page's own
  // ErrorNote, not here.
  const project = useAsync(getProject)

  return (
    <TooltipProvider>
      <div className="mx-auto flex min-h-svh max-w-5xl flex-col px-4">
        <header className="flex flex-col gap-3 border-b border-border py-5 sm:flex-row sm:items-start sm:justify-between">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2.5">
              <img src="/mark.svg" alt="" aria-hidden="true" className="h-8 w-auto dark:hidden" />
              <img src="/mark-dark.svg" alt="" aria-hidden="true" className="hidden h-8 w-auto dark:block" />
              <h1 className="text-xl font-semibold text-foreground">LensGuard</h1>
            </div>
            <p className="text-sm text-muted-foreground">
              How well each metric agrees with blind human judgements, and which ones beat chance.
            </p>
            {project.data && (
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 pt-0.5 text-xs">
                <span className="rounded bg-muted px-2 py-0.5 font-medium text-foreground">
                  {project.data.name ?? "corpus"}
                </span>
                <code
                  className="max-w-[22rem] truncate font-mono text-muted-foreground"
                  title={project.data.root}
                >
                  {project.data.root}
                </code>
              </div>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2 sm:justify-end">
            <Nav />
            <ThemeToggle />
          </div>
        </header>

        <main className="flex-1 py-8">
          <ScoreSourceProvider value={project.data?.score_provenance ?? {}}>
            <Outlet />
          </ScoreSourceProvider>
        </main>

        <footer className="border-t border-border py-4 text-xs text-muted-foreground">
          Served locally; no data on this page has left this computer.
        </footer>
      </div>
    </TooltipProvider>
  )
}
