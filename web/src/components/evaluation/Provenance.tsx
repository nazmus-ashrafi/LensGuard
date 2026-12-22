import { ChevronDown } from "lucide-react"
import type { Report } from "@/lib/api"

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
  const { label_provenance, all_labels_blind } = report.corpus
  if (label_provenance === "studio") {
    if (!all_labels_blind) return "Collected in the Label screen."
    const files = suppliedFiles(report)
    const limit = files.length === 0 ? "" : ` The scores supplied in ${new Intl.ListFormat("en").format(files)} ` +
      "existed during labelling, so LensGuard cannot verify that they were not seen."
    return `Collected in the Label screen, with scores hidden.${limit}`
  }
  if (label_provenance === "imported") return "Imported from a file, not collected in the Label screen."
  if (label_provenance === "mixed") return "Partly collected in the Label screen and partly imported from a file."
  return null
}

/**
 * A snapshot reads "repo@revision", or "file@sha256" for supplied scores; a short revision is
 * enough to tell versions apart. Split at the last "@", since a file path may contain one.
 */
function snapshotText(snapshot: string) {
  const at = snapshot.lastIndexOf("@")
  return at < 0 ? snapshot : `${snapshot.slice(0, at)} @${snapshot.slice(at + 1, at + 8)}`
}

function scoreOrigin(report: Report, candidate: string, snapshot?: string | null) {
  const entry = report.score_provenance?.[candidate]
  if (entry?.origin === "lensguard") {
    return [candidate, "computed by LensGuard", snapshot && snapshotText(snapshot)].filter(Boolean).join(" · ")
  }
  if (entry?.origin === "supplied") {
    return [candidate, "supplied", snapshot ? snapshotText(snapshot) : entry.source].filter(Boolean).join(" · ")
  }
  if (entry?.origin === "imported") return [candidate, "imported", entry.source].filter(Boolean).join(" · ")
  return `${candidate} · source not recorded`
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
  const verdicts = verdictSource(report)

  return (
    <details className="group rounded-xl border bg-card text-sm">
      <summary className="flex cursor-pointer list-none items-center gap-3 rounded-xl px-4 py-3 focus-visible:outline-ring [&::-webkit-details-marker]:hidden">
        <span className="font-semibold">Provenance</span>
        <span className="text-muted-foreground">Where the verdicts came from and what produced this report</span>
        <ChevronDown aria-hidden className="ml-auto size-4 shrink-0 group-open:rotate-180" />
      </summary>
      <div className="grid items-start gap-5 border-t p-4 leading-relaxed text-muted-foreground lg:grid-cols-[1fr_16rem]">
        <dl className="grid gap-x-5 gap-y-1 sm:grid-cols-[8rem_1fr] sm:gap-y-3 [&_dt]:font-medium [&_dt]:text-foreground [&_dd]:mb-2 sm:[&_dd]:mb-0 [&_dd]:max-w-prose [&_dd]:[overflow-wrap:anywhere]">
          {verdicts && <><dt>Verdicts</dt><dd>{verdicts}</dd></>}
          {split && <>
            <dt>Frozen split</dt>
            <dd>Random seed {split.seed}. {split.grouped
              ? `Grouped by ${split.group_by}: ${split.units} images in ${split.groups} groups.`
              : "Images were split individually."}</dd>
          </>}
          {report.leaderboard.length > 0 && <>
            <dt>Scores</dt>
            <dd>{report.leaderboard.map((e) => (
              <span key={e.candidate} data-testid="score-origin" className="block">
                {scoreOrigin(report, e.candidate, e.model_snapshot)}
              </span>
            ))}</dd>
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
