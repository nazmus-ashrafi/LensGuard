import { ChevronDown } from "lucide-react"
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

/** Claims blindness only when the ledger recorded it for every label, and states its limit. */
function verdictSource(report: Report) {
  const { label_provenance, all_labels_blind, label_order } = report.corpus
  if (label_provenance === "studio") {
    const conditions = [
      label_order === "random" && "in a random order",
      all_labels_blind && "with scores hidden",
    ].filter(Boolean).join(" and ")
    const files = all_labels_blind ? suppliedFiles(report) : []
    const limit = files.length === 0 ? "" : ` The scores supplied in ${new Intl.ListFormat("en").format(files)} ` +
      "existed during labelling, so LensGuard cannot verify that they were not seen."
    return `Collected in the Label screen${conditions && `, ${conditions}`}.${limit}`
  }
  if (label_provenance === "imported") return "Imported from a file, not collected in the Label screen."
  if (label_provenance === "mixed") return "Partly collected in the Label screen and partly imported from a file."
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

/**
 * Shows what differs between runs: where the verdicts and scores came from, the frozen split
 * and the software versions. The calculation rules are identical in every report, so they stay saved
 * in lensguard.json with the results rather than repeated on screen.
 */
export function Provenance({ report }: { report: Report }) {
  const { methods, lensguard_version, corpus } = report
  const versions = methods?.versions
  const software = [
    ["LensGuard", lensguard_version],
    ["Python", versions?.python],
    ["NumPy", versions?.numpy],
    ["SciPy", versions?.scipy],
    ["scikit-learn", versions?.["scikit-learn"]],
  ]
  const split = corpus.split_freeze
  const sizes = `${corpus.calibration} calibration and ${corpus.heldout} held-out images`
  const verdicts = verdictSource(report)

  return (
    <details className="group rounded-xl border bg-card text-sm">
      <summary className="flex cursor-pointer list-none items-center gap-3 rounded-xl px-4 py-3 focus-visible:outline-ring [&::-webkit-details-marker]:hidden">
        <span className="font-semibold">Provenance</span>
        <span className="text-muted-foreground">Where the verdicts came from and what produced this report</span>
        <ChevronDown aria-hidden className="ml-auto size-4 shrink-0 group-open:rotate-180" />
      </summary>
      <div className="grid items-start gap-5 border-t p-4 leading-relaxed text-muted-foreground lg:grid-cols-[1fr_16rem]">
        <dl className="grid gap-x-5 gap-y-1 sm:grid-cols-[8rem_1fr] sm:items-baseline sm:gap-y-3 [&_dt]:font-medium [&_dt]:text-foreground [&_dd]:mb-2 sm:[&_dd]:mb-0 [&_dd]:[overflow-wrap:anywhere]">
          {verdicts && <><dt>Verdicts</dt><dd className="max-w-prose">{verdicts}</dd></>}
          {split && <>
            <dt>Frozen split</dt>
            <dd className="max-w-prose">{sizes}. Random seed {split.seed}. {split.grouped
              ? `Grouped by ${groupedBy(split.group_by)}: ${split.units} images in ${split.groups} groups.`
              : "Images were split individually."}</dd>
          </>}
          {report.leaderboard.length > 0 && <>
            <dt>Scores</dt>
            <dd className="grid grid-cols-[fit-content(50%)_1fr] items-baseline gap-x-3">{report.leaderboard.map((e) => {
              const version = scoreVersion(report, e)
              return (
                <div key={e.candidate} data-testid="score-origin" className="contents">
                  <span>{e.candidate}</span>
                  {/* The version wraps below its badge when the two do not fit on one line. */}
                  <div className="flex flex-wrap items-baseline gap-x-2">
                    <ScoreBadge candidate={e.candidate} />
                    {version && <span>{version}</span>}
                  </div>
                </div>
              )
            })}</dd>
          </>}
        </dl>
        {software.some(([, value]) => value) && (
          <div className="rounded-lg bg-muted/50 p-4">
            <h3 className="mb-2 font-semibold text-foreground">Software versions</h3>
            {software.map(([name, value]) => value && (
              <div key={name} className="flex items-baseline justify-between gap-3 py-1">
                {name} <code className="break-all text-xs text-foreground">{value}</code>
              </div>
            ))}
          </div>
        )}
      </div>
    </details>
  )
}
