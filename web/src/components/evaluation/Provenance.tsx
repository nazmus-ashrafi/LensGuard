import { ChevronDown } from "lucide-react"
import { Fragment, type ReactNode } from "react"
import { ScoreBadge } from "@/components/ScoreBadge"
import type { LeaderboardEntry, Report } from "@/lib/api"

/** Files of scores that existed while verdicts were given, outside the ledger the Label screen reads. */
function suppliedFiles({ leaderboard, score_provenance }: Report) {
  const files = leaderboard.flatMap(({ candidate }) => {
    const entry = score_provenance?.[candidate]
    return entry?.origin === "supplied" && entry.source ? [entry.source] : []
  })
  return [...new Set(files)]
}

/**
 * The source of the verdicts, then what qualifies it. Claims blindness only when the ledger recorded it
 * for every label, and states its limit.
 */
function verdictSource(report: Report): [fact: string, detail: string] | null {
  const { label_provenance, all_labels_blind, label_order } = report.corpus
  if (label_provenance === "studio") {
    const conditions = [
      label_order === "random" && "in a random order",
      all_labels_blind && "with scores hidden",
    ].filter(Boolean).join(" and ")
    const files = all_labels_blind ? suppliedFiles(report) : []
    const limit = files.length === 0 ? "" : ` The scores supplied in ${new Intl.ListFormat("en").format(files)} ` +
      "existed during labelling, so LensGuard cannot verify that they were not seen."
    const detail = conditions && `${conditions[0].toUpperCase()}${conditions.slice(1)}.${limit}`
    return ["Collected in the Label screen", detail]
  }
  if (label_provenance === "imported") return ["Imported from a file", "Not collected in the Label screen."]
  if (label_provenance === "mixed")
    return ["Partly imported from a file", "The other verdicts were collected in the Label screen."]
  return null
}

/**
 * What produced the scores, beside the badge that states their source. A snapshot reads
 * "repo@revision", or "file@sha256" for supplied scores, whose badge already names the file. A short
 * revision is enough to tell versions apart. Split at the last "@", since a file path may contain one.
 */
function scoreVersion(report: Report, { candidate, model_snapshot: snapshot }: LeaderboardEntry) {
  const origin = report.score_provenance?.[candidate]?.origin
  if (!snapshot || (origin !== "lensguard" && origin !== "supplied")) return null
  const at = snapshot.lastIndexOf("@")
  if (at < 0) return snapshot
  const revision = `@${snapshot.slice(at + 1, at + 8)}`
  return origin === "supplied" ? revision : `${snapshot.slice(0, at)} ${revision}`
}

/** The terminal names the grouping in the same words. */
function groupedBy(name: string | null) {
  if (name === "reference") return "reference image"
  return name === "prompt" ? name : `the column \`${name}\``
}

const BLOCK = "rounded-lg bg-muted/50 px-4 py-3 dark:bg-muted"

function Block({ label, fact, children }: { label: string; fact: string; children?: ReactNode }) {
  return (
    <section className={BLOCK}>
      <h3>{label}</h3>
      <p className="text-base font-semibold text-foreground">{fact}</p>
      {children && <p>{children}</p>}
    </section>
  )
}

/** A judge's score depends on what it was asked as much as on its model, so both are shown together. */
function JudgeRecord({ judge }: { judge: NonNullable<LeaderboardEntry["judge"]> }) {
  // The last paragraph is LensGuard's own instruction, the same for every judge.
  const instruction = judge.full_prompt.lastIndexOf("\n\n")
  return (
    <details open className="col-span-full my-2 rounded-lg border bg-card px-4 py-3">
      <summary className="cursor-pointer">Question sent to the judge</summary>
      <div className="grid gap-x-6 gap-y-3 md:grid-cols-[1fr_18rem]">
        <p className="max-w-2xl whitespace-pre-wrap text-foreground">
          {judge.full_prompt.slice(0, instruction)}
          <span className="text-muted-foreground">{judge.full_prompt.slice(instruction)}</span>
        </p>
        <dl className="[&_dd]:mb-2 [&_dd]:text-foreground">
          {judge.full_prompt.includes("{{prompt}}") && <>
            <dt>{"{{prompt}}"}</dt><dd>The prompt of each image, in quotation marks</dd>
          </>}
          <dt>Ollama</dt><dd>{judge.ollama_version}</dd>
          <dt>Temperature</dt><dd>{judge.options.temperature}</dd>
          <dt>Score</dt><dd>(rating − 1) / 4</dd>
          <dt>Model digest</dt><dd className="font-mono text-xs break-all">{judge.digest}</dd>
        </dl>
      </div>
    </details>
  )
}

/**
 * Shows what differs between runs: where the verdicts, the split and the scores came from, what a judge
 * was asked, and the software versions. The calculation rules are identical in every report, so they stay
 * saved in lensguard.json with the results rather than repeated on screen.
 */
export function Provenance({ report }: { report: Report }) {
  const { methods, lensguard_version, corpus } = report
  const versions = methods?.versions
  const split = corpus.split_freeze
  const sizes = `${corpus.calibration} calibration · ${corpus.heldout} held-out`
  const verdicts = verdictSource(report)

  return (
    <details className="group rounded-xl border bg-card text-sm">
      <summary className="flex cursor-pointer list-none items-center gap-3 rounded-xl px-4 py-3 focus-visible:outline-ring [&::-webkit-details-marker]:hidden">
        <span className="shrink-0 font-semibold">Provenance</span>
        <span className="text-muted-foreground">Where the verdicts came from and what produced this report</span>
        <ChevronDown aria-hidden className="ml-auto size-4 shrink-0 group-open:rotate-180" />
      </summary>
      <div className="grid gap-3 border-t p-4 leading-relaxed text-muted-foreground [overflow-wrap:anywhere] lg:grid-cols-3">
        {verdicts && (
          <Block label="Verdicts" fact={verdicts[0]}>
            {(verdicts[1] || corpus.criterion) && (
              <>
                {verdicts[1]}
                {corpus.criterion && <span className="mt-1 block">Criterion: {corpus.criterion}</span>}
              </>
            )}
          </Block>
        )}
        {split ? (
          <Block label="Frozen split" fact={sizes}>
            Random seed {split.seed}. {split.grouped
              ? `Grouped by ${groupedBy(split.group_by)}: ${split.units} images in ${split.groups} groups.`
              : "Images were split individually."}
          </Block>
        ) : (
          // Only an import has no recorded split: its CSV names the side of every image.
          <Block label="Split" fact={sizes}>
            As assigned in the imported file. LensGuard cannot verify how they were assigned.
          </Block>
        )}
        {lensguard_version && (
          <Block label="Software" fact={`LensGuard ${lensguard_version}`}>
            {versions && [
              ["Python", versions.python],
              ["NumPy", versions.numpy],
              ["SciPy", versions.scipy],
              ["scikit-learn", versions["scikit-learn"]],
            ].map(([name, version], i) => (
              <Fragment key={name}>
                {i > 0 && " · "}<span className="whitespace-nowrap">{`${name} ${version}`}</span>
              </Fragment>
            ))}
          </Block>
        )}
        <section className={`${BLOCK} lg:col-span-3`}>
          <h3>Scores</h3>
          <div className="grid gap-x-6 sm:grid-cols-[fit-content(40%)_fit-content(40%)_1fr]">
            {report.leaderboard.map((e) => {
              const version = scoreVersion(report, e)
              return (
                <div key={e.candidate} data-testid="score-origin" className="col-span-full grid grid-cols-subgrid items-baseline border-t py-1 first:border-t-0">
                  <span className="font-semibold text-foreground">{e.candidate}</span>
                  <ScoreBadge candidate={e.candidate} />
                  {version && <code className="text-xs text-foreground">{version}</code>}
                  {e.judge && <JudgeRecord judge={e.judge} />}
                </div>
              )
            })}
          </div>
        </section>
      </div>
    </details>
  )
}
