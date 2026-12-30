/**
 * The Label screen's wiring.
 *
 * `labelSession.test.ts` proves the keymap is right. This file proves it is **connected**
 * — a correct keymap attached to the wrong handler, or a listener that survives a state
 * change, produces exactly the same silent corruption and would pass every test there.
 *
 * The assertions are mostly about what is *not* written. That is deliberate: a screen that
 * fails to record a verdict is a visible annoyance, and a screen that records one nobody
 * gave is the failure the whole product would be built on top of.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { Label } from "@/pages/Label"
import type { LabelQueue } from "@/lib/api"

const samples = [
  { sample_id: "a", prompt: "a rubber duck on snow", has_reference: true },
  { sample_id: "b", prompt: "a rubber duck at dusk", has_reference: false },
  { sample_id: "c", prompt: "a rubber duck underwater", has_reference: false },
]

const QUEUE: LabelQueue = {
  sample: samples[0],
  images: samples.map(({ sample_id }) => ({
    sample_id, filename: null, thumbnail_url: `/api/images/${sample_id}`, verdict: null,
  })),
  index: 0,
  page_size: 12,
  counts: { samples: 3, labelled: 0, verdicts: {} },
  locked: false,
  lock_reason: null,
  label_order: null,
}

const NEXT_IMAGE: LabelQueue = {
  ...QUEUE,
  sample: samples[1],
  index: 1,
  counts: { samples: 3, labelled: 1, verdicts: { accept: 1 } },
  images: QUEUE.images.map((image, i) => i === 0 ? { ...image, verdict: "accept" } : image),
}

/** Every POST the screen made, in order. The subject of most assertions below. */
let writes: { url: string; body: unknown }[] = []

function mockServer(queue = QUEUE, result = NEXT_IMAGE) {
  writes = []
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        writes.push({ url, body: init.body ? JSON.parse(init.body as string) : null })
        return new Response(JSON.stringify(result), { status: 200 })
      }
      if (url.startsWith("/api/label/queue?index=")) {
        const index = Number(url.split("=")[1])
        const start = index - index % queue.page_size
        return Response.json({
          ...queue, index, sample: samples[index],
          images: QUEUE.images.slice(start, start + queue.page_size).map(
            (image) => queue.images.find((i) => i.sample_id === image.sample_id) ?? image,
          ),
        })
      }
      return Response.json(queue)
    }),
  )
}

async function onFirstImage() {
  await screen.findByText("a rubber duck on snow")
  fireEvent.load(screen.getByAltText("Output"))
  fireEvent.load(screen.getByAltText("Reference"))
}

beforeEach(() => mockServer())
afterEach(() => vi.unstubAllGlobals())

describe("blind labelling", () => {
  it("🔴 shows no score, and says why", async () => {
    render(<Label />)
    await onFirstImage()
    expect(screen.queryByText(/Candidate scores and file names are not shown/)).toBeNull()
    await userEvent.click(screen.getByRole("button", { name: "About blind labelling" }))
    const notice = screen.getByText(/Candidate scores and file names are not shown during labelling/).closest("p")
    expect(notice).not.toBeNull()

    // Nothing that could be read as a score appears anywhere else on the screen. The
    // server cannot send one, but a screen that invented a placeholder — a dash, a "—",
    // a zero — would anchor a verdict just as effectively as a real number.
    const rest = (document.body.textContent ?? "").replace(notice!.textContent ?? "", "")
    expect(rest).not.toMatch(/\d\.\d{2,}/)
  })

  it("states the acceptance criterion above the images, and only when the project has one", async () => {
    const criterion = "Accept the copy if it could still be used in place of the original."
    mockServer({ ...QUEUE, criterion })
    const { unmount } = render(<Label />)
    expect((await screen.findByText("Criterion:")).parentElement?.textContent).toBe(`Criterion: ${criterion}`)
    unmount()
    mockServer({ ...QUEUE, criterion: null })
    render(<Label />)
    await screen.findByAltText("Output")
    expect(screen.queryByText("Criterion:")).toBeNull()
  })

  it("explains a random order only for a project that has one", async () => {
    for (const [label_order, sentences] of [["random", 1], [null, 0]] as const) {
      mockServer({ ...QUEUE, label_order })
      const { unmount } = render(<Label />)
      await onFirstImage()
      await userEvent.click(screen.getByRole("button", { name: "About blind labelling" }))
      screen.getByText(/Candidate scores and file names are not shown/)
      expect(screen.queryAllByText(
        "Images appear in a random order, drawn once when the project was prepared.",
      )).toHaveLength(sentences)
      unmount()
    }
  })

  it("🔴 shows no file name or image ID until verdicts are locked", async () => {
    const named = ["dog-sdxl", "dog-blip_diffusion", "cat-sdxl"].map(sample_id => ({
      sample_id, filename: `${sample_id}.png`, thumbnail_url: `/api/images/${sample_id}`, verdict: null,
    }))
    const queue: LabelQueue = {
      ...QUEUE, index: 1, images: named,
      sample: { sample_id: named[1].sample_id, prompt: null, has_reference: false },
    }
    mockServer(queue)
    const { unmount } = render(<Label />)
    await screen.findByRole("heading", { name: "Image 2" })
    fireEvent.error(screen.getByAltText("Output"))
    await userEvent.click(screen.getByRole("button", { name: "Queue" }))
    screen.getByRole("button", { name: "Image 2, unlabelled, selected" })
    // Image addresses need the ID. Nothing a person can read, hover over or hear may carry it,
    // and that includes the message for an image that could not be loaded.
    expect(document.body.innerHTML.replace(/ src="[^"]*"/g, "")).not.toMatch(/sdxl|blip_diffusion/)
    unmount()

    mockServer({ ...queue, locked: true, lock_reason: "Verdicts are locked because scoring has started." })
    render(<Label />)
    await screen.findByRole("heading", { name: "dog-blip_diffusion" })
    await userEvent.click(screen.getByRole("button", { name: "Queue" }))
    screen.getByRole("button", { name: "dog-blip_diffusion.png, unlabelled, selected" })
  })

  it("requests only the labelling queue — never the corpus or the report", async () => {
    render(<Label />)
    await onFirstImage()
    const reads = (fetch as unknown as { mock: { calls: [string][] } }).mock.calls.map(
      ([url]) => url,
    )
    expect(reads).toEqual(["/api/label/queue"])
  })
})

describe("the keyboard, as wired", () => {
  it("A commits an accept for the sample on screen", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0]).toEqual({
      url: "/api/labels/a",
      body: { verdict: "accept" },
    })
  })

  it("advances only after the verdict is committed", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    await screen.findByText("a rubber duck at dusk")
    expect(writes).toHaveLength(1)
  })

  it("R commits one rejection immediately and advances", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    expect(writes).toEqual([{ url: "/api/labels/a", body: { verdict: "reject" } }])
    await screen.findByText("a rubber duck at dusk")
    fireEvent.load(screen.getByAltText("Output"))
    fireEvent.keyDown(window, { key: "r", repeat: true })
    expect(writes).toHaveLength(1)
  })

  it("the Reject button commits one rejection", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.click(screen.getByRole("button", { name: /Reject/ }))
    expect(writes).toEqual([{ url: "/api/labels/a", body: { verdict: "reject" } }])
  })

  it("🔴 no arrow key writes a label", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("{ArrowRight}{ArrowUp}{ArrowDown}{ArrowLeft}")
    expect(writes).toEqual([])
  })

  it("🔴 no unbound key writes a label", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("{Enter}{ }{Backspace}zq{Tab}")
    expect(writes).toEqual([])
  })

  it("ignores a modified key, so ⌘R is a reload and not a rejection", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("{Meta>}r{/Meta}")
    expect(writes).toEqual([])
  })
})

it("offers no undo action and ignores U after a verdict", async () => {
  render(<Label />)
  await onFirstImage()
  await userEvent.keyboard("a")
  await screen.findByText("a rubber duck at dusk")
  await userEvent.keyboard("u")
  expect(writes).toHaveLength(1)
  expect(screen.queryByRole("button", { name: /Undo/ })).toBeNull()
})

describe("image navigation", () => {
  it("refuses a verdict until both the image and its reference are visible", async () => {
    render(<Label />)
    await screen.findByText("a rubber duck on snow")
    await userEvent.keyboard("a")
    expect(writes).toEqual([])
    fireEvent.load(screen.getByAltText("Output"))
    await userEvent.keyboard("r")
    expect(writes).toEqual([])
    fireEvent.error(screen.getByAltText("Reference"))
    expect(screen.getByText(/Reference image could not be loaded/)).toBeDefined()
    expect(screen.getByText(/to see which file is missing or has changed/)).toBeDefined()
  })

  it("keeps fast navigation quiet and explains a slow image without writing", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("{ArrowDown}{ArrowUp}")
    expect(fetch).toHaveBeenCalledTimes(1)
    await userEvent.keyboard("{ArrowRight}")
    await screen.findByText("a rubber duck at dusk")
    expect(screen.queryByText(/Loading|Updating|Opening/)).toBeNull()
    await screen.findByText("Opening image…")
    fireEvent.load(screen.getByAltText("Output"))
    expect(screen.queryByText("Opening image…")).toBeNull()
    await userEvent.keyboard("{ArrowLeft}")
    await onFirstImage()
    expect(writes).toEqual([])
  })

  it("blocks a verdict during navigation and while the new image is loading", async () => {
    render(<Label />)
    await onFirstImage()
    fireEvent.keyDown(window, { key: "ArrowRight" })
    fireEvent.keyDown(window, { key: "a" })
    await screen.findByText("a rubber duck at dusk")
    await userEvent.keyboard("r")
    expect(writes).toEqual([])
    fireEvent.load(screen.getByAltText("Output"))
    await userEvent.keyboard("a")
    expect(writes).toEqual([{ url: "/api/labels/b", body: { verdict: "accept" } }])
  })

  it("shows the recorded verdict in the queue and on its button without carrying it to the next pair", async () => {
    mockServer({
      ...NEXT_IMAGE,
      counts: { samples: 3, labelled: 2, verdicts: { accept: 1, reject: 1 } },
      images: NEXT_IMAGE.images.map((image, i) => i === 2 ? { ...image, verdict: "reject" } : image),
    })
    render(<Label />)
    await screen.findByText("a rubber duck at dusk")
    expect(screen.queryByRole("button", { pressed: true })).toBeNull()
    await userEvent.click(screen.getByRole("button", { name: "Queue" }))
    expect(screen.getByText("Accepted")).toBeDefined()
    expect(screen.getByText("Unlabelled")).toBeDefined()
    await userEvent.click(screen.getByText("Rejected"))
    await screen.findByText("a rubber duck underwater")
    expect(screen.getByRole("button", { name: /Reject/, pressed: true }).textContent).toContain("Saved")
    await userEvent.keyboard("{ArrowLeft}")
    await screen.findByText("a rubber duck at dusk")
    expect(screen.queryByText("Saved")).toBeNull()
    expect(screen.queryByRole("button", { pressed: true })).toBeNull()
    await userEvent.keyboard("{ArrowLeft}")
    await onFirstImage()
    expect(screen.getByRole("button", { name: /Accept/, pressed: true }).textContent).toContain("Saved")
    expect(writes).toEqual([])
  })

  it("opens a prior verdict without writing and posts its correction once", async () => {
    mockServer(NEXT_IMAGE)
    render(<Label />)
    await screen.findByText("a rubber duck at dusk")
    await userEvent.click(screen.getByRole("button", { name: "Queue" }))
    await userEvent.click(screen.getByRole("button", { name: "Image 1, accepted" }))
    await onFirstImage()
    expect(writes).toEqual([])
    await userEvent.keyboard("r")
    await screen.findByText("a rubber duck at dusk")
    expect(writes).toEqual([{ url: "/api/labels/a", body: { verdict: "reject" } }])
  })

  it("follows the server past images with a verdict", async () => {
    const images: LabelQueue["images"] = QUEUE.images.map(
      (image, i) => i === 1 ? { ...image, verdict: "reject" } : image,
    )
    mockServer({ ...QUEUE, images }, { ...NEXT_IMAGE, index: 2, sample: samples[2] })
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    await screen.findByText("a rubber duck underwater")
    expect(writes).toHaveLength(1)
  })

  it("navigates across pages and respects the ends of the list", async () => {
    mockServer({ ...QUEUE, page_size: 2, images: QUEUE.images.slice(0, 2) })
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("{ArrowLeft}{ArrowRight}")
    await screen.findByText("a rubber duck at dusk")
    await userEvent.keyboard("{ArrowRight}")
    await screen.findByText("a rubber duck underwater")
    await userEvent.click(screen.getByRole("button", { name: "Queue" }))
    expect(screen.getByRole("button", { name: "Next page" }).hasAttribute("disabled")).toBe(true)
    await userEvent.keyboard("{ArrowDown}{ArrowUp}")
    await screen.findByText("Image 2")
    await userEvent.click(screen.getByRole("button", { name: "Next page" }))
    await screen.findByText("Image 3")
    await userEvent.click(screen.getByRole("button", { name: "Previous page" }))
    await screen.findByText("Image 1")
    await userEvent.keyboard("{ArrowRight}")
    await screen.findByText("Image 3")
    await userEvent.keyboard("{ArrowLeft}")
    await screen.findByText("Image 1")
    await userEvent.keyboard("{ArrowDown}{Enter}")
    await screen.findByText("a rubber duck at dusk")
    expect(writes).toEqual([])
  })

  it("inspects original dimensions at display scale without recording a verdict", async () => {
    vi.stubGlobal("devicePixelRatio", 2)
    render(<Label />)
    await onFirstImage()
    const reference = screen.getByAltText("Reference")
    Object.defineProperties(reference, { naturalWidth: { value: 1600 }, naturalHeight: { value: 900 } })
    fireEvent.load(reference)
    expect(screen.getByText("1600 × 900")).toBeDefined()
    await userEvent.click(screen.getByRole("button", { name: "Enlarge Reference" }))
    const image = screen.getByRole("img", { name: "Reference" })
    await userEvent.click(screen.getByRole("button", { name: "100%" }))
    expect(image.style.width).toBe("800px")
    const box = screen.getByRole("region", { name: "Reference inspection area" })
    const surface = image.parentElement!
    surface.setPointerCapture = vi.fn()
    surface.hasPointerCapture = () => true
    await userEvent.pointer([
      { keys: "[MouseLeft>]", target: image, coords: { clientX: 140, clientY: 120 } },
      { target: image, coords: { clientX: 110, clientY: 80 } },
      { keys: "[/MouseLeft]" },
    ])
    expect([box.scrollLeft, box.scrollTop]).toEqual([30, 40])
    await userEvent.click(screen.getByRole("button", { name: "Zoom in" }))
    expect(parseFloat(image.style.width)).toBeGreaterThan(800)
    await userEvent.click(screen.getByRole("button", { name: "Zoom out" }))
    expect(image.style.width).toBe("800px")
    await userEvent.keyboard("ar{ArrowRight}")
    await userEvent.click(screen.getByRole("button", { name: "Fit" }))
    expect(image.style.width).toBe("")
    await userEvent.keyboard("{Escape}")
    expect(writes).toEqual([])
    expect(screen.getByText("a rubber duck on snow")).toBeDefined()
  })

  it("keeps verdict shortcuts inactive in the queue, help and zoom dialogs", async () => {
    render(<Label />)
    await onFirstImage()
    for (const name of ["Queue", "About blind labelling", "Enlarge Reference"]) {
      await userEvent.click(screen.getByRole("button", { name }))
      await screen.findByRole("dialog")
      await userEvent.keyboard("ar{ArrowRight}{Escape}")
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(screen.getByText("a rubber duck on snow")).toBeDefined()
    }
    expect(writes).toEqual([])
  })
})

describe("ledger progress and verdict locks", () => {
  it("uses global counts after a verdict even on a partial page", async () => {
    mockServer(QUEUE, { ...NEXT_IMAGE, counts: { samples: 501, labelled: 500, verdicts: { accept: 250, reject: 250 } } })
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    await screen.findByText("a rubber duck at dusk")
    expect(screen.getByRole("progressbar").getAttribute("value")).toBe("500")
    expect(screen.getByText("99%")).toBeDefined()
    expect(screen.queryByText("100%")).toBeNull()
  })

  it("allows correction after completion without increasing progress", async () => {
    const done: LabelQueue = {
      ...QUEUE, counts: { samples: 3, labelled: 3, verdicts: { accept: 3 } },
      images: QUEUE.images.map((image) => ({ ...image, verdict: "accept" })),
    }
    mockServer(done, {
      ...done, counts: { samples: 3, labelled: 3, verdicts: { accept: 2, reject: 1 } },
      images: done.images.map((image, i) => i === 0 ? { ...image, verdict: "reject" } : image),
    })
    render(<Label />)
    await onFirstImage()
    expect(screen.getByText("100%")).toBeDefined()
    expect(screen.getByText("lensguard bake-off")).toBeDefined()
    await userEvent.keyboard("r")
    await screen.findByRole("button", { name: /Reject/, pressed: true })
    expect(screen.getByRole("button", { name: /Accept/, pressed: false })).toBeDefined()
    expect(screen.getByText("100%")).toBeDefined()
    expect(writes).toHaveLength(1)
  })

  it("keeps navigation available while locking buttons and shortcuts", async () => {
    mockServer({ ...QUEUE, locked: true, lock_reason: "Verdicts are locked because scoring has started." })
    render(<Label />)
    await onFirstImage()
    expect(screen.getByText(/locked because scoring/)).toBeDefined()
    expect(screen.queryByRole("button", { name: /Accept|Reject/ })).toBeNull()
    expect(screen.queryByText("lensguard bake-off")).toBeNull()
    await userEvent.keyboard("ar{ArrowRight}")
    await screen.findByText("a rubber duck at dusk")
    expect(writes).toEqual([])
  })

  it("disables verdicts if scoring starts while the tab is open", async () => {
    const server = vi.fn(async (_url: string, init?: RequestInit) => init?.method === "POST"
      ? Response.json({ detail: "Verdicts are locked because scoring has started." }, { status: 409 })
      : Response.json(QUEUE))
    vi.stubGlobal("fetch", server)
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    await screen.findByText(/locked because scoring/)
    expect(screen.queryByRole("button", { name: /Accept|Reject/ })).toBeNull()
    await userEvent.keyboard("r")
    expect(server).toHaveBeenCalledTimes(2)
  })
})

describe("failure and completion", () => {
  it("keeps the image on screen when the commit fails and shows the error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) =>
        init?.method === "POST"
          ? new Response(JSON.stringify({ detail: "disk full" }), { status: 500 })
          : new Response(JSON.stringify(QUEUE), { status: 200 }),
      ),
    )
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    expect(await screen.findByText(/Could not confirm the saved verdict/)).toBeDefined()
    // Still on the same image: advancing would leave a sample nobody judged behind.
    expect(screen.getByText("a rubber duck on snow")).toBeDefined()
  })

  it("explains a genuinely empty project", async () => {
    mockServer({ ...QUEUE, sample: null, images: [], counts: { samples: 0, labelled: 0, verdicts: {} } })
    render(<Label />)
    expect(await screen.findByText(/No images are available/)).toBeDefined()
  })

  it("names the next command when the queue runs out", async () => {
    mockServer(QUEUE, { ...QUEUE, counts: { samples: 3, labelled: 3, verdicts: { accept: 3 } } })
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    expect(await screen.findByText("Labelling complete")).toBeDefined()
    expect(screen.getByText("lensguard bake-off")).toBeDefined()
  })
})

