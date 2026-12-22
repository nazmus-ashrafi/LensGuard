import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, expect, it, vi } from "vitest"
import type { Report } from "@/lib/api"
import { GateActions } from "./GateActions"

const directions = { dino: true, lpips: false }
const report = {
  run_id: "saved-run",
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

it("states the selection effect in the dialog where the gate is chosen", async () => {
  const user = userEvent.setup()
  render(<GateActions report={report} root="/project" />)
  await user.click(screen.getByText("Select a gate"))
  expect(screen.getByRole("dialog").textContent).toMatch(
    /Choosing the highest held-out J tends to overstate that candidate’s performance\./,
  )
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

it("lists eligible candidates in the project's order, not alphabetically", async () => {
  const user = userEvent.setup()
  render(<GateActions report={report} root="/project" />)
  await user.click(screen.getByText("Select a gate"))
  expect(screen.getAllByRole("radio").map(radio => radio.getAttribute("aria-label"))).toEqual(["lpips", "dino"])
})

it("shows a saved gate with its file and offers no second export", async () => {
  const user = userEvent.setup()
  const saved = { ...report, deployment: { directions, selected: "dino", error: null } } as Report
  render(<GateActions report={saved} root="/project" />)
  expect(screen.queryByText("Select a gate")).toBeNull()
  expect(screen.getByText("Selected gate")).toBeTruthy()
  await user.click(screen.getByText("How to use a gate"))
  expect(screen.getByText(/Gate.load/, { selector: "code" }).textContent).toContain('"lensguard-gate.json"')
})
