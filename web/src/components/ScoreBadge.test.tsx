import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, expect, it } from "vitest"
import { ScoreBadge, ScoreSourceProvider } from "@/components/ScoreBadge"
import { TooltipProvider } from "@/components/ui/tooltip"

afterEach(cleanup)

it("uses the recorded origin for each candidate, including names shared with local metrics", () => {
  render(
    <TooltipProvider>
      <ScoreSourceProvider value={{
        clipi: { origin: "imported", source: "DreamBench++" },
        dino: { origin: "imported", source: "Lab A" },
        dinov2: { origin: "imported", source: null },
        clip: { origin: "lensguard", source: null },
      }}>
        <ScoreBadge candidate="clipi" />
        <ScoreBadge candidate="dino" />
        <ScoreBadge candidate="dinov2" />
        <ScoreBadge candidate="clip" />
      </ScoreSourceProvider>
    </TooltipProvider>,
  )
  for (const label of ["Imported from DreamBench++", "Imported from Lab A", "Imported"]) {
    expect(screen.getByText(label).className).toContain("bg-violet-")
  }
  expect(screen.getByText("Computed by LensGuard").className).toContain("bg-blue-")
})

it("leaves unattributed frozen scores unknown even if the project now has a source", () => {
  render(
    <TooltipProvider>
      <ScoreSourceProvider value={{ dino: { origin: "lensguard", source: null } }}>
        <ScoreSourceProvider value={{}}>
          <ScoreBadge candidate="dino" />
        </ScoreSourceProvider>
      </ScoreSourceProvider>
    </TooltipProvider>,
  )
  expect(screen.getByText("Source unknown").className).toContain("bg-muted")
})

it("names the file that supplied a candidate's scores", () => {
  render(
    <TooltipProvider>
      <ScoreSourceProvider value={{ mymetric: { origin: "supplied", source: "scores/mymetric.csv" } }}>
        <ScoreBadge candidate="mymetric" />
      </ScoreSourceProvider>
    </TooltipProvider>,
  )
  expect(screen.getByText("Supplied in scores/mymetric.csv").className).toContain("bg-teal-")
})
