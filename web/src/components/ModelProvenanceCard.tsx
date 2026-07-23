import { Box, CalendarDays, Images, Sparkles } from "lucide-react"
import { Markdown } from "@/components/Markdown"
import { Badge } from "@/components/ui/badge"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"

interface Provenance {
  version: string
  promotedAt: string
  baseModel: string
  photoCount: string
  subject: string
  caption: string
  token: string
  tokenExplanation: string
  datasetInsight: string
}

function capture(markdown: string, pattern: RegExp): string | null {
  return markdown.match(pattern)?.[1]?.trim() ?? null
}

function parseProvenance(markdown: string): Provenance | null {
  const version = capture(markdown, /### Active model: `([^`]+)`/)
  const promotedAt = capture(markdown, /\*\*Promoted:\*\* ([^\n]+)/)
  const baseModel = capture(markdown, /\*\*Base model:\*\* `([^`]+)`/)
  const photoCount = capture(markdown, /\*\*Learned from:\*\* (\d+) photographs/)
  const subject = capture(markdown, /photographs of \*([^*]+)\*/)
  const caption = capture(markdown, /\*\*Caption used:\*\* `([^`]+)`/)
  const token = capture(markdown, /\*\*Caption used:\*\* `[^`]+` — `([^`]+)`/)
  const tokenExplanation = capture(markdown, /` is a (.+?)\n\n\*\*Four photographs/)
  const datasetInsight = capture(markdown, /\*\*Four photographs is enough\*\*,? (.+)$/s)

  if (
    !version ||
    !promotedAt ||
    !baseModel ||
    !photoCount ||
    !subject ||
    !caption ||
    !token ||
    !tokenExplanation ||
    !datasetInsight
  ) {
    return null
  }

  return {
    version,
    promotedAt,
    baseModel,
    photoCount,
    subject,
    caption,
    token,
    tokenExplanation: tokenExplanation.replaceAll("*", ""),
    datasetInsight: datasetInsight.replaceAll("*", ""),
  }
}

function promotedLabel(value: string): string {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value

  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date)
}

export function ModelProvenanceCard({ markdown }: { markdown: string }) {
  const provenance = parseProvenance(markdown)
  if (!provenance) return <Markdown>{markdown}</Markdown>

  return (
    <Card className="overflow-hidden py-0">
      <div className="grid md:grid-cols-[15rem_1fr]">
        <div className="flex min-h-56 items-center justify-center border-b bg-muted/40 p-8 md:min-h-full md:border-r md:border-b-0">
          <div className="relative">
            <div className="absolute inset-3 rounded-full bg-primary/20 blur-3xl" />
            <img
              src="/stable-diffusion-1-5.webp"
              alt="Stable Diffusion 1.5 model mark"
              className="relative size-36 rounded-2xl border border-border/70 shadow-lg"
            />
          </div>
        </div>

        <div>
          <CardHeader className="border-b py-6">
            <div className="flex items-center gap-2">
              <Badge className="gap-1.5">
                <span className="size-1.5 rounded-full bg-primary-foreground" />
                Active
              </Badge>
              <span className="text-xs text-muted-foreground">Production model</span>
            </div>
            <CardTitle className="mt-2 text-2xl tracking-tight">{provenance.version}</CardTitle>
            <CardDescription className="flex items-center gap-1.5">
              <CalendarDays className="size-3.5" />
              Promoted {promotedLabel(provenance.promotedAt)}
            </CardDescription>
          </CardHeader>

          <CardContent className="space-y-5 py-6">
            <dl className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-1">
                <dt className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                  <Box className="size-3.5" /> Base model
                </dt>
                <dd className="font-mono text-sm text-foreground">{provenance.baseModel}</dd>
              </div>
              <div className="space-y-1">
                <dt className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                  <Images className="size-3.5" /> Learned from
                </dt>
                <dd className="text-sm text-foreground">
                  <span className="font-semibold">{provenance.photoCount} photographs</span> of{" "}
                  <span className="italic">{provenance.subject}</span>
                </dd>
              </div>
            </dl>

            <div className="rounded-lg border bg-muted/35 p-4">
              <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                Training caption
              </p>
              <p className="mt-2 font-mono text-sm font-semibold text-foreground">
                {provenance.caption}
              </p>
              <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                <code className="rounded bg-primary/15 px-1.5 py-0.5 font-mono text-primary">
                  {provenance.token}
                </code>{" "}
                is a {provenance.tokenExplanation}
              </p>
            </div>

            <div className="flex gap-3 rounded-lg border border-primary/25 bg-primary/5 p-4">
              <Sparkles className="mt-0.5 size-4 shrink-0 text-primary" />
              <p className="text-sm leading-relaxed text-muted-foreground">
                <span className="font-semibold text-foreground">Four photographs can be enough.</span>{" "}
                {provenance.datasetInsight}
              </p>
            </div>
          </CardContent>
        </div>
      </div>
    </Card>
  )
}
