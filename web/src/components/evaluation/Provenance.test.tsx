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
  const rows = screen.getAllByTestId("score-origin").map((row) => [...row.children])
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

/** What a block says below its label: the fact, then what qualifies it. */
const block = (label: string) => {
  const heading = screen.queryByText(label)
  return heading && [...heading.parentElement!.children].slice(1).map((line) => line.textContent)
}

it("qualifies hidden scores when supplied scores existed during labelling", () => {
  renderPanel(report)
  expect(block("Verdicts")).toEqual([
    "Collected in the Label screen",
    "With scores hidden. The scores supplied in mymetric.csv and runs@2/other.csv existed during labelling, " +
    "so LensGuard cannot verify that they were not seen.",
  ])
})

it("adds nothing when no scores were supplied or no blindness is claimed", () => {
  const computed = { ...report, score_provenance: { clip: { origin: "lensguard", source: null } } } as Report
  const { unmount } = renderPanel(computed)
  expect(block("Verdicts")).toEqual(["Collected in the Label screen", "With scores hidden."])
  unmount()
  const imported = { ...report, corpus: { ...report.corpus, label_provenance: "imported" } } as Report
  renderPanel(imported)
  expect(block("Verdicts")).toEqual(["Imported from a file", "Not collected in the Label screen."])
})

it("names both sources when only some of the verdicts were imported", () => {
  renderPanel({ ...report, corpus: { ...report.corpus, label_provenance: "mixed" } } as Report)
  expect(block("Verdicts")).toEqual([
    "Partly imported from a file", "The other verdicts were collected in the Label screen.",
  ])
})

it("states a random order only when the project recorded one", () => {
  const verdicts = (corpus: Partial<Report["corpus"]>) => {
    const { unmount } = renderPanel({
      ...report,
      corpus: { ...report.corpus, ...corpus },
      score_provenance: { clip: { origin: "lensguard", source: null } },
    } as Report)
    const text = block("Verdicts")
    unmount()
    return text
  }
  const fact = "Collected in the Label screen"
  expect(verdicts({ label_order: "random" })).toEqual([fact, "In a random order and with scores hidden."])
  expect(verdicts({ label_order: null })).toEqual([fact, "With scores hidden."])
  expect(verdicts({ label_order: "random", all_labels_blind: false })).toEqual([fact, "In a random order."])
  expect(verdicts({ all_labels_blind: false })).toEqual([fact])
})

it("names the acceptance criterion with the verdicts, when the project stated one", () => {
  const { unmount } = renderPanel({ ...report, corpus: { ...report.corpus, criterion: "Accept usable copies." } } as Report)
  expect(screen.queryByText("Criterion: Accept usable copies.")).not.toBeNull()
  unmount()
  renderPanel(report)
  expect(screen.queryByText(/Criterion:/)).toBeNull()
})

it("states the size and the source of the split, whether prepare drew it or an imported file assigned it", () => {
  const { unmount } = renderPanel({
    ...report,
    corpus: { ...report.corpus, label_provenance: "imported", split_freeze: null },
  } as Report)
  expect(block("Split")).toEqual([
    "84 calibration · 36 held-out",
    "As assigned in the imported file. LensGuard cannot verify how they were assigned.",
  ])
  expect(block("Frozen split")).toBeNull()
  unmount()
  renderPanel({
    ...report,
    corpus: { ...report.corpus, split_freeze: { seed: 7, grouped: false, group_by: null, units: 60, groups: 60 } },
  } as unknown as Report)
  expect(block("Frozen split")).toEqual([
    "84 calibration · 36 held-out", "Random seed 7. Images were split individually.",
  ])
  expect(block("Split")).toBeNull()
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
  expect(block("Frozen split")).toEqual([
    "84 calibration · 36 held-out", `Random seed 42. Grouped by ${words}: 120 images in 40 groups.`,
  ])
})

it("states the version of LensGuard and of every library behind the results", () => {
  renderPanel({
    ...report,
    lensguard_version: "0.1.0",
    methods: { versions: { python: "3.13.5", numpy: "2.5.1", scipy: "1.18.0", "scikit-learn": "1.10.0" } },
  } as Report)
  expect(block("Software")).toEqual([
    "LensGuard 0.1.0", "Python 3.13.5 · NumPy 2.5.1 · SciPy 1.18.0 · scikit-learn 1.10.0",
  ])
  // A line may end between two libraries, never inside a name or before its version.
  expect(screen.getByText("scikit-learn 1.10.0").className).toContain("whitespace-nowrap")
})

const question = "Images in order: reference, output.\nRate the copy.\n\nLook at the edges.\n1 = Bad\n5 = Good"
const instruction = "\n\nReply with one integer from 1 to 5 and nothing else."

/** The same report, in which one of two computed candidates is a judge that was asked this. */
const withJudge = (full_prompt: string) => ({
  ...report,
  leaderboard: [
    { candidate: "lpips", model_snapshot: "lpips/alex" },
    {
      candidate: "ollama:qwen3.5:4b", model_snapshot: `qwen3.5:4b@7f3251f${"a".repeat(57)}`,
      judge: { full_prompt, digest: `7f3251f${"a".repeat(57)}`, ollama_version: "0.40.26", options: { temperature: 0 } },
    },
  ],
  score_provenance: {
    lpips: { origin: "lensguard", source: null }, "ollama:qwen3.5:4b": { origin: "lensguard", source: null },
  },
}) as unknown as Report

const settings = () => [...document.querySelectorAll("dt")]
  .map((name) => [name.textContent, name.nextElementSibling!.textContent])

it("shows a judge's complete question and settings below its score source, and none for a metric", () => {
  renderPanel(withJudge(question + instruction))
  const [metric, judge] = screen.getAllByTestId("score-origin")
  expect(metric.children).toHaveLength(3)
  expect([...judge.children].slice(0, 3).map((part) => part.textContent)).toEqual([
    "ollama:qwen3.5:4b", "Computed by LensGuard", "qwen3.5:4b @7f3251f",
  ])
  const label = screen.getByText("Question sent to the judge")
  expect(judge.contains(label)).toBe(true)
  // Open at first. Folded, the settings go with the question, so several judges take one line each.
  const record = label.closest("details")!
  expect(record.open).toBe(true)
  expect(record.contains(screen.getByText("Model digest"))).toBe(true)
  // Word for word, with only LensGuard's own closing instruction set back.
  const text = record.querySelector("p")!
  expect(text.textContent).toBe(question + instruction)
  expect(text.querySelector("span")!.textContent).toBe(instruction)
  expect(settings()).toEqual([
    ["Ollama", "0.40.26"], ["Temperature", "0"], ["Score", "(rating − 1) / 4"],
    ["Model digest", `7f3251f${"a".repeat(57)}`],
  ])
})

it("explains the placeholder only when the question contains it", () => {
  const note = ["{{prompt}}", "The prompt of each image, in quotation marks"]
  const { unmount } = renderPanel(withJudge(question + instruction))
  expect(settings()).not.toContainEqual(note)
  unmount()
  renderPanel(withJudge(`Does the image show {{prompt}}?${instruction}`))
  // Beside the question, not below it, where it would read as part of what was sent.
  expect(settings()).toContainEqual(note)
})
