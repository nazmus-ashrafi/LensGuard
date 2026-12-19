import { expect, it } from "vitest"
import { reportSampleDetails, type Sample } from "@/lib/api"

it("keeps recorded ratings distinct from metric scores and historical scores", () => {
  const judge = "ollama:vision:local"
  const sample: Sample = {
    sample_id: "pair", split: "heldout", image: "a.png", reference: "b.png",
    metadata: {}, prompt: null, verdict: "REJECT", gate: { [judge]: false },
    [`${judge}_score`]: 0.5, dino_score: 0.5,
  }
  expect(reportSampleDetails(sample).scores.every(s => s.rating === undefined)).toBe(true)
  sample.ratings = { [judge]: 3 }
  const scores = reportSampleDetails(sample).scores
  expect(scores.find(s => s.candidate === judge)).toMatchObject({ rating: 3, value: 0.5, passed: false })
  expect(scores.find(s => s.candidate === "dino")?.rating).toBeUndefined()
})
