import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, expect, it } from "vitest"
import type { LeaderboardEntry, Sample } from "@/lib/api"
import { TooltipProvider } from "@/components/ui/tooltip"
import { ConfusionMatrix } from "./ConfusionMatrix"

const entry = { candidate: "dino", threshold: 0.5, heldout: {} } as unknown as LeaderboardEntry
const samples = ["calibration", "calibration", "calibration", "heldout", "heldout"].map((split, i) => ({
  sample_id: `s${i}`, split, verdict: "ACCEPT", gate: { dino: true },
})) as unknown as Sample[]

afterEach(cleanup)

it("opens on the held-out images, and shows the others only when asked", async () => {
  const user = userEvent.setup()
  render(<TooltipProvider><ConfusionMatrix samples={samples} entry={entry} /></TooltipProvider>)
  const pressed = () => screen.getByRole("button", { pressed: true }).textContent
  const bothAccepted = () => screen.getByRole("button", { name: /Both accepted/ }).textContent

  expect(pressed()).toBe("Held-out")
  expect(bothAccepted()).toBe("2Both accepted")
  expect(screen.getByText("2 images")).toBeTruthy()

  await user.click(screen.getByRole("button", { name: "Both splits" }))
  expect(pressed()).toBe("Both splits")
  expect(bothAccepted()).toBe("5Both accepted")
})
