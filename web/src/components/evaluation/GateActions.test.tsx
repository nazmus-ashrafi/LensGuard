import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, expect, it, vi } from "vitest"
import type { Report } from "@/lib/api"
import { GateActions } from "./GateActions"

const directions = { dino: true, lpips: false }
const report = {
  run_id: "saved-run", chosen: null, honesty: { selection_effect: null },
  deployment: { directions, selected: null, error: null },
  leaderboard: ["lpips", "dino", "excluded"].map(candidate => ({
    candidate, threshold: 0.5, heldout: {},
  })),
} as unknown as Report

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it("requires a deliberate choice and fresh confirmation, then sends only the saved run and choice", async () => {
  const user = userEvent.setup()
  const request = vi.fn().mockResolvedValue(Response.json({ directions, selected: "lpips", error: null }))
  vi.stubGlobal("fetch", request)
  render(<GateActions report={report} root="/project" />)
  await user.click(screen.getByText("Select a gate"))
  const submit = screen.getByText("Export selected gate")
  const confirm = screen.getByRole("checkbox")
  expect(screen.queryByRole("radio", { name: "excluded" })).toBeNull()
  expect(screen.queryByRole("radio", { checked: true })).toBeNull()
  expect(submit.hasAttribute("disabled")).toBe(true)
  await user.click(screen.getByRole("radio", { name: "dino" }))
  await user.click(confirm)
  await user.click(screen.getByRole("radio", { name: "lpips" }))
  expect(submit.hasAttribute("disabled")).toBe(true)
  expect(request).not.toHaveBeenCalled()
  await user.click(confirm)
  await user.click(submit)
  expect(request).toHaveBeenCalledTimes(1)
  expect(request.mock.calls[0][0]).toBe("/api/gate")
  expect(JSON.parse(request.mock.calls[0][1].body)).toEqual({
    candidate: "lpips", acknowledged: true, run_id: "saved-run",
  })
  expect((await screen.findByText(/Gate.load/, { selector: "code" })).textContent).toContain("lensguard-gate.json")
})

it("previews the workflow without writing or carrying a cancelled selection forward", async () => {
  const user = userEvent.setup()
  const request = vi.fn()
  vi.stubGlobal("fetch", request)
  render(<GateActions report={report} root="/project" />)
  await user.click(screen.getByText("How to use a gate"))
  await user.click(screen.getByRole("button", { name: "Select a gate" }))
  await user.click(screen.getByRole("radio", { name: "dino" }))
  await user.click(screen.getByRole("checkbox"))
  await user.click(screen.getByText("Cancel"))
  await user.click(screen.getByText("Select a gate"))
  expect(screen.queryByRole("radio", { checked: true })).toBeNull()
  expect(screen.getByText("Export selected gate").hasAttribute("disabled")).toBe(true)
  expect(request).not.toHaveBeenCalled()
})

it("uses the original file for automatic gates and offers no alternative export", async () => {
  const user = userEvent.setup()
  const automatic = {
    ...report, chosen: { candidate: "dino", threshold: 0.5, higher_is_better: true,
      youden_j: null, j_low: null, j_high: null },
    deployment: { directions: {}, selected: "dino", error: null },
  }
  render(<GateActions report={automatic} root="/project" />)
  expect(screen.queryByText("Select a gate")).toBeNull()
  await user.click(screen.getByText("How to use a gate"))
  expect(screen.getByText(/Gate.load/, { selector: "code" }).textContent).toContain('"lensguard.json"')
})
