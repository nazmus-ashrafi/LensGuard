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
    sample_id, thumbnail_url: `/api/images/${sample_id}`, verdict: null,
  })),
  index: 0,
  page_size: 12,
  counts: { samples: 3, labelled: 0, verdicts: {} },
  locked: false,
  lock_reason: null,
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
      return new Response(JSON.stringify(queue), { status: 200 })
    }),
  )
}

const onFirstImage = () => screen.findByText("a rubber duck on snow")

beforeEach(() => mockServer())
afterEach(() => vi.unstubAllGlobals())

describe("blind labelling", () => {
  it("🔴 shows no score, and says why", async () => {
    render(<Label />)
    await onFirstImage()
    const notice = screen.getByText(/Candidate scores are not shown during labelling/).closest("p")
    expect(notice).not.toBeNull()

    // Nothing that could be read as a score appears anywhere else on the screen. The
    // server cannot send one, but a screen that invented a placeholder — a dash, a "—",
    // a zero — would anchor a verdict just as effectively as a real number.
    const rest = (document.body.textContent ?? "").replace(notice!.textContent ?? "", "")
    expect(rest).not.toMatch(/\d\.\d{2,}/)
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

describe("failure and completion", () => {
  it("🔴 keeps the image on screen when the commit fails, and says nothing was saved", async () => {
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
    expect(await screen.findByText(/That verdict was not recorded/)).toBeDefined()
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

describe("the class-balance warning", () => {
  it("names both options, because they are not equivalent", async () => {
    mockServer({
      ...QUEUE,
      counts: { samples: 200, labelled: 40, verdicts: { accept: 2, reject: 38 } },
    })
    render(<Label />)
    await onFirstImage()
    expect(screen.getByText(/Only 2 of 40 samples were accepted/)).toBeDefined()
    expect(screen.getByText(/Continue labelling/)).toBeDefined()
    expect(screen.getByText(/no longer matches the production distribution/)).toBeDefined()
  })

  it("stays quiet on a healthy balance", async () => {
    mockServer({
      ...QUEUE,
      counts: { samples: 200, labelled: 40, verdicts: { accept: 18, reject: 22 } },
    })
    render(<Label />)
    await onFirstImage()
    expect(screen.queryByText(/cannot be fitted from this balance/)).toBeNull()
  })
})
