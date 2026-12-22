import { createContext, useContext } from "react"
import { Badge } from "@/components/ui/badge"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { ScoreProvenance } from "@/lib/api"

const ScoreSources = createContext<ScoreProvenance>({})

export const ScoreSourceProvider = ScoreSources.Provider

export function ScoreBadge({ candidate }: { candidate: string }) {
  const entry = useContext(ScoreSources)[candidate]
  let label = "Source unknown"
  let description = "The score source was not recorded."
  let colour = "border-border bg-muted text-muted-foreground"

  if (entry?.origin === "imported") {
    label = entry.source ? `Imported from ${entry.source}` : "Imported"
    description = entry.source
      ? "The source was declared at import."
      : "These scores came from a CSV without a declared source."
    colour = "border-violet-500/30 bg-violet-500/10 text-violet-800 dark:text-violet-300"
  } else if (entry?.origin === "lensguard") {
    label = "Computed by LensGuard"
    description = "LensGuard ran this candidate on the project samples."
    colour = "border-blue-500/30 bg-blue-500/10 text-blue-800 dark:text-blue-300"
  } else if (entry?.origin === "supplied") {
    label = entry.source ? `Supplied in ${entry.source}` : "Supplied"
    description = "Read from a file frozen with the split, before any verdict. LensGuard did not compute these scores."
    colour = "border-teal-500/30 bg-teal-500/10 text-teal-800 dark:text-teal-300"
  }

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Badge
          variant="outline"
          tabIndex={0}
          className={`my-1 flex max-w-full cursor-help rounded-md px-1.5 py-0.5 text-left font-sans text-sm leading-tight whitespace-normal normal-case tracking-normal [overflow-wrap:anywhere] ${colour}`}
        >
          {label}
        </Badge>
      </TooltipTrigger>
      <TooltipContent className="max-w-64">{description}</TooltipContent>
    </Tooltip>
  )
}
