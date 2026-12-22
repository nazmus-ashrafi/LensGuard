import { render, screen } from "@testing-library/react"
import { expect, it } from "vitest"
import type { Report } from "@/lib/api"
import { Provenance } from "./Provenance"

const report = {
  corpus: { label_provenance: "studio", all_labels_blind: true, split_freeze: null },
  leaderboard: [
    { candidate: "clip", model_snapshot: "openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268" },
    { candidate: "clipi", model_snapshot: null },
    { candidate: "lpips", model_snapshot: "lpips/alex" },
    { candidate: "mymetric", model_snapshot: `mymetric.csv@3f2a9c1${"0".repeat(57)}` },
    { candidate: "other", model_snapshot: `runs@2/other.csv@b4e1d07${"0".repeat(57)}` },
  ],
  score_provenance: {
    clip: { origin: "lensguard", source: null },
    clipi: { origin: "imported", source: "DreamBench++" },
    lpips: { origin: "lensguard", source: null },
    mymetric: { origin: "supplied", source: "mymetric.csv" },
    other: { origin: "supplied", source: "runs@2/other.csv" },
  },
} as unknown as Report

it("states where each candidate's scores came from, in the project's order", () => {
  render(<Provenance report={report} />)
  const lines = screen.getAllByTestId("score-origin").map((line) => line.textContent)
  expect(lines).toEqual([
    "clip · computed by LensGuard · openai/clip-vit-base-patch32 @3d74acf",
    "clipi · imported · DreamBench++",
    "lpips · computed by LensGuard · lpips/alex",
    "mymetric · supplied · mymetric.csv @3f2a9c1",
    "other · supplied · runs@2/other.csv @b4e1d07",
  ])
})

const verdictSource = () => screen.getByText("Verdicts").nextElementSibling?.textContent

it("qualifies hidden scores when supplied scores existed during labelling", () => {
  render(<Provenance report={report} />)
  expect(verdictSource()).toBe(
    "Collected in the Label screen, with scores hidden. The scores supplied in mymetric.csv and " +
    "runs@2/other.csv existed during labelling, so LensGuard cannot verify that they were not seen.",
  )
})

it("adds nothing when no scores were supplied or no blindness is claimed", () => {
  const computed = { ...report, score_provenance: { clip: { origin: "lensguard", source: null } } } as Report
  const { unmount } = render(<Provenance report={computed} />)
  expect(verdictSource()).toBe("Collected in the Label screen, with scores hidden.")
  unmount()
  const imported = { ...report, corpus: { ...report.corpus, label_provenance: "imported" } } as Report
  render(<Provenance report={imported} />)
  expect(verdictSource()).toBe("Imported from a file, not collected in the Label screen.")
})
