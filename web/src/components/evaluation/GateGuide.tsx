import { useState } from "react"
import { Check, Copy } from "lucide-react"
import type { LeaderboardEntry } from "@/lib/api"
import { Button } from "@/components/ui/button"
import { DialogDescription, DialogTitle } from "@/components/ui/dialog"

function example(filename: string, judge: boolean) {
  const read = judge
    ? `    if raw not in {"1", "2", "3", "4", "5"}:
        raise ValueError("Enter one integer from 1 to 5.")
    scores[gate.candidate] = (int(raw) - 1) / 4`
    : `    score = float(raw)
    if not math.isfinite(score):
        raise ValueError("Enter a finite score.")
    scores[gate.candidate] = score`
  return `${judge ? "" : "import math\n"}from pathlib import Path
from lensguard import Gate

gate = Gate.load(Path(__file__).with_name("${filename}"))
print("Candidate:", gate.candidate)
raw = input("${judge ? "Rating (1 to 5)" : "Score"} (blank if missing): ").strip()
scores = {}
if raw:
${read}

result = gate.check(scores)
print(result)
if result != "passed":
    print("Send this image for human review.")`
}

interface GuideProps {
  entry?: LeaderboardEntry
  root: string
  filename: string
  higher: boolean
  onSelect: () => void
}

export function GateGuide({ entry, root, filename, higher, onSelect }: GuideProps) {
  const [copy, setCopy] = useState<"idle" | "done" | "failed">("idle")
  const code = example(filename, !!entry?.judge)
  async function copyExample() {
    try {
      await navigator.clipboard.writeText(code)
      setCopy("done")
    } catch {
      setCopy("failed")
    }
  }

  return (
    <>
      <DialogTitle>How to use a gate</DialogTitle>
      <DialogDescription>
        A gate applies a saved cutoff to a score for a new image. Your scoring tool supplies
        the number. The gate does not open images or run the model.
      </DialogDescription>
      {!entry ? (
        <div className="space-y-4 text-sm">
          <ol className="list-decimal space-y-3 pl-5">
            <li>Choose a scorer you can run on new images. LensGuard keeps its fitted threshold.</li>
            <li>Export your choice to <code>{filename}</code>. The evaluation stays in <code>lensguard.json</code>.</li>
            <li>After export, this guide opens with your exact rule and a Python example for your scorer.</li>
          </ol>
          <Button onClick={onSelect}>Select a gate</Button>
        </div>
      ) : (
        <div className="space-y-5 text-sm leading-relaxed">
          <div className="rounded-lg border bg-muted/40 p-4">
            <h3 className="font-semibold">1. Check your rule for {entry.candidate}</h3>
            <p className="my-1">
              {entry.rating_rule && <strong className="block">{entry.rating_rule}</strong>}
              {entry.judge ? "Normalized scores" : "Scores"} at or {higher ? "above" : "below"}{" "}
              <code className="font-semibold">{entry.threshold}</code> pass.
            </p>
            <p>Use the same model and preprocessing for each new score.</p>
            <p className="break-all font-mono text-xs text-muted-foreground">
              {entry.model_snapshot ?? "No model snapshot recorded. Check the original scoring procedure."}
            </p>
            {entry.judge && (
              <details className="mt-2">
                <summary className="cursor-pointer font-medium">Match the judge prompt and settings</summary>
                <p>Ollama {entry.judge.ollama_version} · temperature {entry.judge.options.temperature} · {entry.judge.images.join(" → ")}</p>
                <p className="my-2 whitespace-pre-wrap break-words">{entry.judge.full_prompt}</p>
                <p>Send this complete text, with the response format saved in the judge settings.
                  {entry.judge.full_prompt.includes("{{prompt}}")
                    && " Replace {{prompt}} with the description of the image, written as a JSON string."}
                  {" "}The example converts the integer rating with (rating − 1) / 4.</p>
              </details>
            )}
          </div>
          <section>
            <h3 className="font-semibold">2. Save a Python file beside your gate</h3>
            <p>In the folder below, look for <code>{filename}</code>. Create a file called
              {" "}<code>check_gate.py</code> beside it and paste in this code.</p>
            <code className="my-2 block break-all text-xs text-muted-foreground">{root}</code>
            <div className="rounded-lg bg-slate-950 text-slate-100">
              <div className="flex items-center justify-between border-b border-slate-700 px-3 py-1.5">
                <span className="font-mono text-xs">check_gate.py</span>
                <Button variant="ghost" size="sm" onClick={copyExample}>
                  {copy === "done" ? <Check /> : <Copy />}
                  {copy === "done" ? "Copied" : "Copy Python code"}
                </Button>
              </div>
              <pre className="overflow-x-auto p-3 text-xs leading-relaxed"><code>{code}</code></pre>
            </div>
            {copy === "failed" && <p role="alert">Select the code above and copy it manually.</p>}
          </section>
          <section>
            <h3 className="font-semibold">3. Try one new image</h3>
            <p>Open a terminal in that folder with LensGuard installed. Run
              {" "}<code>python check_gate.py</code>. Enter the {entry.judge ? "original 1–5 rating" : "numeric score"} from
              {" "}{entry.candidate}, or press Enter to try a missing score.</p>
            <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
              <dt className="font-mono">passed</dt><dd>The score met your rule.</dd>
              <dt className="font-mono">failed</dt><dd>The score fell outside your rule.</dd>
              <dt className="font-mono">not_scored</dt><dd>The score was missing. No decision was made.</dd>
            </dl>
            <p className="mt-2 text-muted-foreground">The example sends both failed and missing scores to review.
              In your pipeline, replace the keyboard input with the output of your scorer.</p>
          </section>
        </div>
      )}
    </>
  )
}
