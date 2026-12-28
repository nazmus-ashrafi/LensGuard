import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import App from "@/App"
import { signed } from "@/lib/format"
import saved from "@/test/report.json"

/** 🔴 A field that the package no longer saves would leave this page blank, with no other error.
 *  The package wrote the saved report, and tests/test_full_path.py fails when it is outdated. */
beforeEach(() => {
  const answers: Record<string, unknown> = { "/api/project": saved.project, "/api/report": saved.report }
  vi.stubGlobal("fetch", vi.fn(async (path: string) => Response.json(answers[path])))
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
})
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })

it("opens a report as the package saves it, with the saved numbers", async () => {
  const problems = vi.spyOn(console, "error")
  render(<App />)
  const [results] = await screen.findAllByRole("table")
  for (const { candidate, heldout } of saved.report.leaderboard) {
    const row = within(results).getByRole("link", { name: candidate }).closest("tr")!
    expect(within(row).getByText(signed(heldout.youden_j))).toBeTruthy()
    expect(within(row).getByText(`${signed(heldout.j_low)} to ${signed(heldout.j_high)}`)).toBeTruthy()
    expect(screen.getByRole("heading", { name: candidate })).toBeTruthy()
  }
  await userEvent.click(screen.getByRole("button", { name: "Reading guide" }))
  expect(await screen.findByRole("dialog")).toBeTruthy()
  expect(problems).not.toHaveBeenCalled()
})
