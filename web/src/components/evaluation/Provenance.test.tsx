import { render, screen } from "@testing-library/react"
import { expect, it } from "vitest"
import { ScoreSourceProvider } from "@/components/ScoreBadge"
import { TooltipProvider } from "@/components/ui/tooltip"
import type { Report } from "@/lib/api"
import { Provenance } from "./Provenance"

const report = {
  corpus: { label_provenance: "studio", all_labels_blind: true, split_freeze: null, calibration: 84, heldout: 36 },
  leaderboard: [
    { candidate: "clip", model_snapshot: "openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268" },
    { candidate: "clipi", model_snapshot: null },
    { candidate: "lpips", model_snapshot: "lpips/alex" },
    { candidate: "mymetric", model_snapshot: `mymetric.csv@3f2a9c1${"0".repeat(57)}` },
    { candidate: "other", model_snapshot: `runs@2/other.csv@b4e1d07${"0".repeat(57)}` },
    { candidate: "unrecorded", model_snapshot: null },
  ],
  score_provenance: {
    clip: { origin: "lensguard", source: null },
    clipi: { origin: "imported", source: "DreamBench++" },
    lpips: { origin: "lensguard", source: null },
    mymetric: { origin: "supplied", source: "mymetric.csv" },
    other: { origin: "supplied", source: "runs@2/other.csv" },
  },
} as unknown as Report

/** Inside the providers that the Report page and the layout supply. */
const renderPanel = (shown: Report) => render(
  <TooltipProvider>
    <ScoreSourceProvider value={shown.score_provenance ?? {}}>
      <Provenance report={shown} />
    </ScoreSourceProvider>
  </TooltipProvider>,
)

it("marks each candidate's score source with the badge used in the results, in the project's order", () => {
  renderPanel(report)
  const rows = screen.getAllByTestId("score-origin").map((row) => {
    const [name, source] = row.children
    return [name, ...source.children]
  })
  expect(rows.map((row) => row.map((part) => part.textContent))).toEqual([
    ["clip", "Computed by LensGuard", "openai/clip-vit-base-patch32 @3d74acf"],
    ["clipi", "Imported from DreamBench++"],
    ["lpips", "Computed by LensGuard", "lpips/alex"],
    // The badge names the file, so only its version follows.
    ["mymetric", "Supplied in mymetric.csv", "@3f2a9c1"],
    ["other", "Supplied in runs@2/other.csv", "@b4e1d07"],
    ["unrecorded", "Source unknown"],
  ])
  const colours = rows.map(([, badge]) => badge.className.match(/ bg-(\w+)/)?.[1])
  expect(colours).toEqual(["blue", "violet", "blue", "teal", "teal", "muted"])
})

const verdictSource = () => screen.getByText("Verdicts").nextElementSibling?.textContent

it("qualifies hidden scores when supplied scores existed during labelling", () => {
  renderPanel(report)
  expect(verdictSource()).toBe(
    "Collected in the Label screen, with scores hidden. The scores supplied in mymetric.csv and " +
    "runs@2/other.csv existed during labelling, so LensGuard cannot verify that they were not seen.",
  )
})

it("adds nothing when no scores were supplied or no blindness is claimed", () => {
  const computed = { ...report, score_provenance: { clip: { origin: "lensguard", source: null } } } as Report
  const { unmount } = renderPanel(computed)
  expect(verdictSource()).toBe("Collected in the Label screen, with scores hidden.")
  unmount()
  const imported = { ...report, corpus: { ...report.corpus, label_provenance: "imported" } } as Report
  renderPanel(imported)
  expect(verdictSource()).toBe("Imported from a file, not collected in the Label screen.")
})

it("states a random order only when the project recorded one", () => {
  const sentence = (corpus: Partial<Report["corpus"]>) => {
    const { unmount } = renderPanel({
      ...report,
      corpus: { ...report.corpus, ...corpus },
      score_provenance: { clip: { origin: "lensguard", source: null } },
    } as Report)
    const text = verdictSource()
    unmount()
    return text
  }
  expect(sentence({ label_order: "random" })).toBe(
    "Collected in the Label screen, in a random order and with scores hidden.",
  )
  expect(sentence({ label_order: null })).toBe("Collected in the Label screen, with scores hidden.")
  expect(sentence({ label_order: "random", all_labels_blind: false })).toBe(
    "Collected in the Label screen, in a random order.",
  )
  expect(sentence({ all_labels_blind: false })).toBe("Collected in the Label screen.")
})

it.each([
  ["reference", "reference image"],
  ["prompt", "prompt"],
  ["scene", "the column `scene`"],
])("states that the split was grouped by %s", (group_by, words) => {
  renderPanel({
    ...report,
    corpus: { ...report.corpus, split_freeze: { seed: 42, grouped: true, group_by, units: 120, groups: 40 } },
  } as unknown as Report)
  expect(screen.getByText("Frozen split").nextElementSibling?.textContent).toBe(
    `84 calibration and 36 held-out images. Random seed 42. Grouped by ${words}: 120 images in 40 groups.`,
  )
})
