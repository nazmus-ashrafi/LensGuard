import { useEffect, useState } from "react"
import {
  generate,
  getDataset,
  getCalibrationReport,
  QuotaError,
  type GenerateResult,
  type GenerateStatus,
} from "@/lib/api"
import { VerdictPanel } from "@/components/evaluation/VerdictPanel"
import { recordGeneration, recordMeasured } from "@/lib/quota"
import { useAsync } from "@/lib/useAsync"
import { QuotaMeter } from "@/components/QuotaMeter"
import {
  MODES,
  DEFAULT_MODE,
  EDIT_MODE,
  type GenerateMode,
} from "@/lib/constants"
import { Markdown } from "@/components/Markdown"
import { GenerateStatusView } from "@/components/GenerateStatus"
import { ErrorNote } from "@/components/ErrorNote"
import { CircleAlert } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Textarea } from "@/components/ui/textarea"
import { Input } from "@/components/ui/input"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"

const UNGATED_NOTICE = `> ### You judge it first. Then you see what the machine thought.
>
> Every image is scored on CLIP and DINO — but **the scores stay hidden until you give a verdict**. A judgement made while looking at \`DINO 0.94\` is anchored to the machine's opinion, and a threshold fitted to anchored judgements is circular. Deciding first is what keeps your verdict usable as evidence.
>
> **And the gate does not decide either.** It failed its own held-out validation (Youden's J = **-0.052** — no better than chance on data it hadn't seen), so **nothing is blocked**: it measures, shows its work, and withholds the verdict. We did not re-tune the thresholds to fix that, because re-fitting after seeing the held-out result is exactly the self-deception a held-out split exists to prevent.`

export function Generate() {
  const references = useAsync(getDataset)
  // The thresholds a score is shown against, read from the frozen artifact rather than
  // hard-coded here — one source of truth for what was actually derived.
  const calibration = useAsync(getCalibrationReport)

  const [referenceUrl, setReferenceUrl] = useState<string | null>(null)
  const [prompt, setPrompt] = useState("a photo of sks toy on fresh snow")
  const [mode, setMode] = useState<GenerateMode>(DEFAULT_MODE)
  const [seed, setSeed] = useState(0)

  const [status, setStatus] = useState<GenerateStatus | null>(null)
  const [generating, setGenerating] = useState(false)
  const [genError, setGenError] = useState<string | null>(null)
  const [genErrorIsQuota, setGenErrorIsQuota] = useState(false)
  const [result, setResult] = useState<GenerateResult | null>(null)

  // Default the reference to the first dataset photo once it loads.
  useEffect(() => {
    if (!referenceUrl && references.data && references.data.length > 0) {
      setReferenceUrl(references.data[0].url)
    }
  }, [references.data, referenceUrl])

  const editing = mode === EDIT_MODE
  const canGenerate = prompt.trim().length > 0 && (!editing || Boolean(referenceUrl)) && !generating

  async function onGenerate() {
    setGenError(null)
    setResult(null)
    setGenerating(true)
    try {
      const r = await generate({ prompt, referenceUrl, mode, seed }, setStatus)
      setResult(r)
      recordGeneration()
    } catch (err) {
      const isQuota = err instanceof QuotaError
      if (err instanceof QuotaError) recordMeasured(err.quota)
      setGenErrorIsQuota(isQuota)
      setGenError(err instanceof Error ? err.message : String(err))
    } finally {
      setGenerating(false)
    }
  }

  return (
    <section className="space-y-6">
      <Markdown className="rounded-md border border-border bg-muted/40 p-4 prose-headings:mt-0">
        {UNGATED_NOTICE}
      </Markdown>

      <div className="grid gap-8 lg:grid-cols-2">
        {/* Controls */}
        <div className="space-y-5">
          <QuotaMeter />

          <div className="space-y-2">
            <label className="text-sm font-medium">How should it make the image?</label>
            <RadioGroup value={mode} onValueChange={(v) => setMode(v as GenerateMode)} className="gap-3">
              {MODES.map((m) => (
                <label key={m.value} htmlFor={m.value} className="flex cursor-pointer gap-3">
                  <RadioGroupItem value={m.value} id={m.value} className="mt-1" />
                  <span>
                    <span className="block text-sm font-medium">{m.label}</span>
                    <span className="block text-xs text-muted-foreground">{m.help}</span>
                  </span>
                </label>
              ))}
            </RadioGroup>
          </div>

          <div className="space-y-2">
            <label className="text-sm font-medium">Reference photograph (the real product)</label>
            {references.error ? (
              <ErrorNote error={references.error} />
            ) : (
              <Select
                value={referenceUrl ?? undefined}
                onValueChange={setReferenceUrl}
                disabled={!editing || references.loading}
              >
                <SelectTrigger className="w-full">
                  <SelectValue placeholder={references.loading ? "Loading…" : "Choose a photo"} />
                </SelectTrigger>
                <SelectContent>
                  {(references.data ?? []).map((item) => (
                    <SelectItem key={item.url} value={item.url}>
                      {item.caption || item.url.split("/").pop()}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
            {editing && referenceUrl && (
              <img
                src={referenceUrl}
                alt="reference"
                className="mt-2 h-40 w-40 rounded-md border border-border object-cover"
              />
            )}
            {!editing && (
              <p className="text-xs text-muted-foreground">
                From-scratch ignores the reference — the prompt places the product from pure noise.
              </p>
            )}
          </div>

          <div className="space-y-2">
            <label htmlFor="prompt" className="text-sm font-medium">
              Put it somewhere new
            </label>
            <Textarea id="prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={2} />
          </div>

          <div className="space-y-2">
            <label htmlFor="seed" className="text-sm font-medium">
              Seed
            </label>
            <Input
              id="seed"
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number.parseInt(e.target.value, 10) || 0)}
            />
            <p className="text-xs text-muted-foreground">
              The starting random noise. Same seed + prompt = the same image. Both images below share
              this seed — that is what makes the comparison fair.
            </p>
          </div>

          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <Button onClick={onGenerate} disabled={!canGenerate}>
                {generating ? "Generating…" : "Generate"}
              </Button>
              <Popover>
                <PopoverTrigger asChild>
                  <button
                    type="button"
                    aria-label="Prompt tips: what works and what to avoid"
                    className="text-muted-foreground transition-colors hover:text-foreground"
                  >
                    <CircleAlert className="size-5" />
                  </button>
                </PopoverTrigger>
                <PopoverContent align="start" className="w-80 text-sm">
                  <p className="font-medium">What to prompt (and why)</p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    The model learned the product from 4 photos on plain, evenly-lit ground.
                    Scenes with similar light let the background change while the product’s
                    identity holds.
                  </p>

                  <p className="mt-3 font-medium text-foreground">Works well</p>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs">
                    <li>a photo of sks toy on snow</li>
                    <li>a photo of sks toy on a sandy beach</li>
                    <li>a photo of sks toy on green grass</li>
                    <li>a photo of sks toy on a white marble countertop</li>
                    <li>a photo of sks toy on a wooden table surrounded by flowers</li>
                  </ul>

                  <p className="mt-3 font-medium text-foreground">Avoid</p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    lava, volcano, water, night, sunset, mountaintop — dark or dramatically-lit
                    scenes are far from the training photos, so the product’s identity breaks.
                    “lava”/“water” also tend to render as dark wet rock that resembles the
                    training ground, making a working model look broken.
                  </p>
                </PopoverContent>
              </Popover>
            </div>
            <p className="text-xs text-muted-foreground">
              This runs on the shared free GPU and is charged to your own daily quota. It usually
              takes a second or two once you reach the front of the queue.
            </p>
            <GenerateStatusView status={status} />
            {genError && (
              <ErrorNote
                error={genError}
                title={genErrorIsQuota ? "Out of free GPU quota for now" : undefined}
                hint={
                  genErrorIsQuota
                    ? "Anonymous quota is 2 min/day and resets 24 hours after your first use. Signing in to Hugging Face raises it to 5 min/day."
                    : undefined
                }
              />
            )}
          </div>
        </div>

        {/* Output */}
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <figure>
              <img
                src={result?.assetUrl ?? undefined}
                alt="LensGuard output"
                className="aspect-square w-full rounded-md border border-border bg-muted object-cover"
              />
              <figcaption className="mt-1 text-xs text-muted-foreground">
                LensGuard (fine-tuned on this product)
              </figcaption>
            </figure>
            <figure>
              <img
                src={result?.comparisonUrl ?? undefined}
                alt="Base SD 1.5 output"
                className="aspect-square w-full rounded-md border border-border bg-muted object-cover"
              />
              <figcaption className="mt-1 text-xs text-muted-foreground">
                Base SD 1.5 (never saw this product)
              </figcaption>
            </figure>
          </div>
          {result && (
            <>
              <p className="text-sm text-muted-foreground">
                <span className="font-medium text-foreground">Same prompt. Same seed. Same sampler.</span>{" "}
                The only difference between these two images is the fine-tune.
              </p>
              <p className="text-xs text-muted-foreground">Model version used: {result.version || "—"}</p>
            </>
          )}
        </div>
      </div>

      {/* The verdict, and only then the scores. The HUD lives inside VerdictPanel now:
          rendering it here would put DINO on screen before the visitor has decided, which is
          the anchoring the whole protocol exists to prevent. */}
      {result?.assetId && (
        <div className="border-t border-border pt-6">
          <VerdictPanel
            key={result.assetId}
            assetId={result.assetId}
            scores={result.scores}
            report={calibration.data ?? null}
          />
        </div>
      )}
    </section>
  )
}
