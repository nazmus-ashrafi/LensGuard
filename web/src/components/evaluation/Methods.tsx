import { ChevronDown } from "lucide-react"
import type { Report } from "@/lib/api"

/** Claims blindness only when the ledger recorded it for every label. */
function verdictSource({ label_provenance, all_labels_blind }: Report["corpus"]) {
  if (label_provenance === "studio") {
    return all_labels_blind ? "Collected in the Label screen, with scores hidden." : "Collected in the Label screen."
  }
  if (label_provenance === "imported") return "Imported from a file, not collected in the Label screen."
  if (label_provenance === "mixed") return "Partly collected in the Label screen and partly imported from a file."
  return null
}

export function Methods({ report }: { report: Report }) {
  const { methods, interval_method, lensguard_version, corpus } = report
  const versions = methods?.versions
  const software = [
    ["LensGuard", lensguard_version],
    ["Python", versions?.python],
    ["NumPy", versions?.numpy],
    ["SciPy", versions?.scipy],
    ["scikit-learn", versions?.["scikit-learn"]],
  ]
  const split = corpus.split_freeze
  const verdicts = verdictSource(corpus)

  return (
    <details className="group rounded-xl border bg-card text-sm">
      <summary className="flex cursor-pointer list-none items-center gap-3 rounded-xl px-4 py-3 focus-visible:outline-ring [&::-webkit-details-marker]:hidden">
        <span className="font-semibold">Methods</span>
        <span className="text-muted-foreground">How this report was calculated</span>
        <ChevronDown aria-hidden className="ml-auto size-4 shrink-0 group-open:rotate-180" />
      </summary>
      <div className="grid items-start gap-5 border-t p-4 leading-relaxed text-muted-foreground lg:grid-cols-[1fr_16rem]">
        {!methods && (
          <p className="col-span-full">This report did not record detailed methods or scientific library versions. Only saved details are shown.</p>
        )}
        <dl className="grid gap-x-5 gap-y-1 sm:grid-cols-[8rem_1fr] sm:gap-y-3 [&_dt]:font-medium [&_dt]:text-foreground [&_dd]:mb-2 sm:[&_dd]:mb-0 [&_dd]:max-w-prose [&_dd]:[overflow-wrap:anywhere]">
          {verdicts && <><dt>Verdicts</dt><dd>{verdicts}</dd></>}
          {split && <>
            <dt>Frozen split</dt>
            <dd>Random seed {split.seed}. {split.group_by
              ? `Grouping field · ${split.group_by}.`
              : "Images were split individually."}</dd>
          </>}
          {methods && <>
            <dt>Calibration</dt><dd>{methods.calibration}</dd>
            <dt>Cutoff choice</dt><dd>{methods.threshold}</dd>
            <dt>Validation</dt><dd>{methods.validation}</dd>
          </>}
          {interval_method && <><dt>J interval</dt><dd>{interval_method}</dd></>}
          {methods && <>
            <dt>Uncertainty</dt><dd>{methods.intervals}</dd>
            <dt>Selection</dt><dd>{methods.selection}</dd>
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
