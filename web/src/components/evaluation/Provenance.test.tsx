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
  ],
  score_provenance: {
    clip: { origin: "lensguard", source: null },
    clipi: { origin: "imported", source: "DreamBench++" },
    lpips: { origin: "lensguard", source: null },
  },
} as unknown as Report

it("states where each candidate's scores came from, in the project's order", () => {
  render(<Provenance report={report} />)
  const lines = screen.getAllByTestId("score-origin").map((line) => line.textContent)
  expect(lines).toEqual([
    "clip · computed by LensGuard · openai/clip-vit-base-patch32 @3d74acf",
    "clipi · imported · DreamBench++",
    "lpips · computed by LensGuard · lpips/alex",
  ])
})
