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
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { Label } from "@/pages/Label"

const QUEUE = {
  queue: [
    { sample_id: "a", prompt: "a rubber duck on snow", has_reference: true },
    { sample_id: "b", prompt: "a rubber duck at dusk", has_reference: false },
    { sample_id: "c", prompt: "a rubber duck underwater", has_reference: false },
  ],
  failure_tags: [
    { value: "GEOMETRY_DISTORTION", label: "Geometry distortion", hint: "shape is wrong" },
    { value: "TEXTURE_ARTIFACT", label: "Texture artifact", hint: "surface looks fake" },
  ],
  counts: { samples: 3, labelled: 0, verdicts: {} },
  label_type: "verdict" as const,
}

/** Every POST the screen made, in order. The subject of most assertions below. */
let writes: { url: string; body: unknown }[] = []

function mockServer(queue: typeof QUEUE = QUEUE) {
  writes = []
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        writes.push({ url, body: init.body ? JSON.parse(init.body as string) : null })
        return new Response(JSON.stringify(queue.counts), { status: 200 })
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
      body: { verdict: "accept", failure_tag: null, note: "" },
    })
  })

  it("advances only after the verdict is committed", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    await screen.findByText("a rubber duck at dusk")
    expect(writes).toHaveLength(1)
  })

  it("R opens the reasons and writes nothing yet", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    await screen.findByText("What was wrong?")
    expect(writes).toEqual([])
  })

  it("a numbered reason commits the rejection with its tag", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    await screen.findByText("What was wrong?")
    await userEvent.keyboard("2")
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0].body).toMatchObject({
      verdict: "reject",
      failure_tag: "TEXTURE_ARTIFACT",
    })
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

  it("🔴 typing a note never labels, however many verdict keys it contains", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    const note = await screen.findByLabelText(/Note/)
    // Contains a, r, u and a digit — every key that means something outside this field.
    await userEvent.type(note, "a rough surface, artifact 2")
    expect(writes).toEqual([])
    expect(screen.getByText("What was wrong?")).toBeDefined()
  })

  it("commits the note in the same write as the verdict", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    await userEvent.type(await screen.findByLabelText(/Note/), "doubled reflection")
    await userEvent.click(screen.getByRole("button", { name: /Geometry distortion/ }))
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0].body).toEqual({
      verdict: "reject",
      failure_tag: "GEOMETRY_DISTORTION",
      note: "doubled reflection",
    })
  })

  it("Esc leaves the reasons without writing", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    await screen.findByText("What was wrong?")
    await userEvent.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByText("What was wrong?")).toBeNull())
    expect(writes).toEqual([])
  })

  it("ignores a modified key, so ⌘R is a reload and not a rejection", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("{Meta>}r{/Meta}")
    expect(screen.queryByText("What was wrong?")).toBeNull()
    expect(writes).toEqual([])
  })
})

describe("back and undo", () => {
  it("← returns to the previous image and writes nothing", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    await screen.findByText("a rubber duck at dusk")
    await userEvent.keyboard("{ArrowLeft}")
    await onFirstImage()
    expect(writes).toHaveLength(1)
    expect(screen.getByText(/You marked this/)).toBeDefined()
  })

  it("U retracts the last verdict through the undo route", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    await screen.findByText("a rubber duck at dusk")
    await userEvent.keyboard("u")
    await waitFor(() => expect(writes).toHaveLength(2))
    expect(writes[1].url).toBe("/api/labels/a/undo")
    await onFirstImage()
  })

  it("has nothing to undo before anything has been committed", async () => {
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("u")
    expect(writes).toEqual([])
  })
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

  it("explains an empty queue rather than looking broken", async () => {
    mockServer({ ...QUEUE, queue: [], counts: { samples: 3, labelled: 3, verdicts: {} } })
    render(<Label />)
    expect(await screen.findByText("All samples have a verdict")).toBeDefined()
    expect(screen.getByText(/Every sample in this project has a verdict/)).toBeDefined()
    expect(screen.queryByText(/Imported corpora/)).toBeNull()
  })

  it("names the next command when the queue runs out", async () => {
    mockServer({ ...QUEUE, queue: [QUEUE.queue[0]] })
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("a")
    expect(await screen.findByText("Labelling complete")).toBeDefined()
    expect(screen.getByText("lensguard bake-off")).toBeDefined()
  })
})

describe("a project that declares no reject reasons", () => {
  it("says so instead of asking a question with no answers", async () => {
    mockServer({ ...QUEUE, failure_tags: [] })
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    expect(await screen.findByText("Reject this image?")).toBeDefined()
    expect(screen.getByText(/declares no reject reasons/)).toBeDefined()
  })

  it("still commits the rejection, untagged", async () => {
    mockServer({ ...QUEUE, failure_tags: [] })
    render(<Label />)
    await onFirstImage()
    await userEvent.keyboard("r")
    await userEvent.keyboard("0")
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0].body).toMatchObject({ verdict: "reject", failure_tag: null })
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
