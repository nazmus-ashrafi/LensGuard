import { afterEach, expect, it, vi } from "vitest"
import { render, screen } from "@testing-library/react"
import App from "@/App"

afterEach(() => {
  vi.unstubAllGlobals()
  window.history.replaceState(null, "", "/")
})

function openStudio(mode: "label" | "report", path = "/", reportStatus = 404) {
  const requests: string[] = []
  vi.stubGlobal("fetch", async (url: string) => {
    requests.push(url)
    if (url === "/api/project") return Response.json({ screen: mode, name: "Ducks", root: "/ducks" })
    if (url === "/api/label/queue") {
      return Response.json({
        sample: { sample_id: "a", prompt: "A duck on snow", has_reference: false },
        images: [{ sample_id: "a", verdict: null, thumbnail_url: "/api/images/a" }],
        index: 0,
        page_size: 12,
        locked: false,
        lock_reason: null,
        counts: { samples: 1, labelled: 0, verdicts: {} },
      })
    }
    if (url === "/api/report") {
      const detail = reportStatus === 404 ? "No bake-off has been run yet." : "Report read failed"
      return Response.json({ detail }, { status: reportStatus })
    }
    throw new Error(`Unexpected request to ${url}`)
  })
  window.history.replaceState(null, "", path)
  render(<App />)
  return requests
}

it("offers no navigation between screens", async () => {
  openStudio("report")
  await screen.findByText("Ducks")
  expect(screen.queryByRole("navigation")).toBeNull()
})

it("opens only the blind queue in label mode", async () => {
  const requests = openStudio("label")
  await screen.findByText("A duck on snow")
  expect(requests).toEqual(["/api/project", "/api/label/queue"])
})

it("opens only the report and explains how to run the first bake-off", async () => {
  const requests = openStudio("report")
  await screen.findByText("No bake-off has run yet.")
  expect(screen.getByText("lensguard bake-off")).toBeDefined()
  expect(requests).toEqual(["/api/project", "/api/report"])
})

it("keeps a report read error distinct from an empty project", async () => {
  openStudio("report", "/", 500)
  await screen.findByText("Report read failed")
  expect(screen.queryByText(/lensguard bake-off/)).toBeNull()
})

it.each(["/label", "/report", "/dataset", "/failures"])("does not select a screen via %s", async (path) => {
  const requests = openStudio("label", path)
  await screen.findByText("That page doesn’t exist.")
  expect(screen.getByRole("link").getAttribute("href")).toBe("/")
  expect(requests).toEqual(["/api/project"])
})
