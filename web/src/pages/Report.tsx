import {
  getProject,
  getReport,
  type LeaderboardEntry,
  type Performance,
  type Project,
} from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { ErrorNote } from "@/components/ErrorNote"
import { LoadingState, EmptyState } from "@/components/PageState"
import { SeparationPlot } from "@/components/evaluation/SeparationPlot"
import { ConfusionMatrix } from "@/components/evaluation/ConfusionMatrix"
import { RocCurve } from "@/components/evaluation/RocCurve"

/**
 * Which candidate can stand in for human judgement — and whether any of them can.
 *
 * Every number here is read from the frozen artifact, never recomputed in the browser: a
 * page that re-derives what it displays can drift from what was actually frozen, and then
 * the page and the record disagree about what was measured.
 *
 * The honesty blocks are deliberately placed **above** the per-candidate detail rather than
 * in a footer. A reader who stops after the leaderboard must still have seen them, because
 * the leaderboard on its own is exactly the misleading artifact this product exists to
 * criticise elsewhere.
 */

function signed(value: number | null | undefined) {
  return value === null || value === undefined ? "—" : `${value >= 0 ? "+" : ""}${value.toFixed(2)}`
}

function pct(value: number | null | undefined) {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(0)}%`
}

/** The interval drawn, so its width is obvious rather than something to compute. */
function IntervalBar({ p }: { p: Performance }) {
  if (p.j_low === null || p.j_high === null) return null
  // J runs -1..1; map to 0..100%.
  const toPct = (j: number) => ((Math.max(-1, Math.min(1, j)) + 1) / 2) * 100
  const left = toPct(p.j_low)
  const width = Math.max(1.5, toPct(p.j_high) - left)
  return (
    <div className="relative mt-1 h-1.5 w-full max-w-[180px] rounded bg-muted">
      {/* Zero is the line that matters: an interval crossing it has shown nothing. */}
      <div className="absolute left-1/2 h-1.5 w-px bg-foreground/40" />
      <div
        className={`absolute h-1.5 rounded ${p.beats_chance ? "bg-emerald-500" : "bg-foreground/45"}`}
        style={{ left: `${left}%`, width: `${width}%` }}
      />
    </div>
  )
}

function Verdict({ entry }: { entry: LeaderboardEntry }) {
  if (!entry.applicable) {
    return <span className="text-xs text-muted-foreground">{entry.skipped_reason}</span>
  }
  if (entry.composite) {
    return (
      <span className="text-xs text-muted-foreground">
        {entry.heldout.beats_chance ? "beats chance · " : ""}measured, not fitted
      </span>
    )
  }
  if (entry.heldout.beats_chance) {
    return <span className="text-sm font-medium text-emerald-600 dark:text-emerald-400">beats chance</span>
  }
  if (entry.ties_with.length > 0) {
    return (
      <span className="text-sm text-amber-600 dark:text-amber-400">
        ties {entry.ties_with.join(", ")}
      </span>
    )
  }
  return (
    <span className="text-sm font-medium text-destructive">no better than chance</span>
  )
}

/**
 * A candidate's own account of itself, from `lensguard.yaml`.
 *
 * Renders nothing when the project declared none — an invented explanation would be worse
 * than an absent one, since the whole point is stating a limit the author knows about.
 */
function Explanation({ project, candidate }: { project: Project | null; candidate: string }) {
  const entry = project?.explanations.find((x) => x.candidate === candidate)
  if (!entry) return null
  return (
    <div className="max-w-prose space-y-0.5 pt-1 text-xs text-muted-foreground">
      {entry.measures && <p>{entry.measures}</p>}
      {entry.misses && (
        <p>
          <span className="font-medium text-foreground">Blind to:</span> {entry.misses}
        </p>
      )}
    </div>
  )
}

/** The left-edge accent that colours a candidate card by its held-out verdict, matching the
 *  leaderboard's Verdict column so the cards can be scanned by outcome before being read. */
function verdictAccent(entry: LeaderboardEntry): string {
  if (entry.heldout.beats_chance) return "border-l-emerald-500/60"
  if (entry.ties_with.length > 0) return "border-l-amber-500/60"
  return "border-l-destructive/60"
}

export function Report() {
  const report = useAsync(getReport)
  const project = useAsync(getProject)

  if (report.loading) return <LoadingState label="Reading the frozen report…" />
  if (report.error) {
    return (
      <ErrorNote
        error={report.error}
        title="No report yet"
        hint="Run `lensguard bake-off` in the project directory, then reload."
      />
    )
  }
  if (!report.data)
    return (
      <EmptyState title="No report yet.">
        Run <code className="font-mono">lensguard bake-off</code> in the project directory to
        derive and freeze a result, then reload.
      </EmptyState>
    )

  const r = report.data
  const usable = r.leaderboard.filter((e) => e.applicable && !e.composite)
  const combined = r.leaderboard.find((e) => e.composite && e.applicable)

  return (
    <section className="space-y-8">
      <header className="space-y-2">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 className="text-lg font-semibold">{r.project ?? "Report"}</h2>
          <span className="text-sm text-muted-foreground">
            {r.corpus.labelled} labelled · {r.corpus.calibration} calibration /{" "}
            {r.corpus.heldout} held-out
          </span>
          <span className="rounded bg-muted px-2 py-0.5 font-mono text-xs text-muted-foreground">
            frozen {r.derived_at.slice(0, 10)}
          </span>
        </div>
        <p className="max-w-prose text-sm text-muted-foreground">
          Each candidate's threshold was fitted on the calibration split alone, then read{" "}
          <span className="font-medium text-foreground">once</span> on held-out data it had
          never seen. Youden's J is sensitivity + specificity − 1, so{" "}
          <span className="font-medium text-foreground">zero means no discrimination</span>.
        </p>
      </header>

      {(r.corpus.label_provenance === "imported" || r.corpus.label_provenance === "mixed") && (
        <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
          <span className="font-semibold">These verdicts were imported.</span> LensGuard did
          not run the labelling session, so it cannot verify that the labeller was unable to
          see a score. Blindness here is the source's claim, not a fact this tool checked —
          everything below inherits that assumption.
        </div>
      )}

      {r.corpus.split_freeze?.grouped && (
        <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
          <span className="font-semibold">
            The split was grouped by {r.corpus.split_freeze.group_by}.
          </span>{" "}
          {r.corpus.split_freeze.units} images fall into{" "}
          {r.corpus.split_freeze.groups} groups, and images sharing a group stayed on the
          same side — so no group was fitted and validated at once. But the effective
          sample size is {r.corpus.split_freeze.groups}, while every interval below is
          computed on {r.corpus.split_freeze.units}.{" "}
          <span className="font-medium text-foreground">
            Read the intervals as narrower than the evidence supports.
          </span>
        </div>
      )}

      {!r.corpus.all_labels_blind && (
        <div className="rounded-md border border-destructive/50 bg-destructive/5 p-4 text-sm">
          <span className="font-semibold">Some labels were made with a score visible.</span> A
          verdict anchored to the machine's opinion makes the threshold fitted from it
          circular. These numbers cannot be trusted.
        </div>
      )}

      {/* The leaderboard. */}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[620px] text-left">
          <thead>
            <tr className="text-xs uppercase tracking-wide text-muted-foreground">
              <th className="pb-2 pr-4 font-medium">Candidate</th>
              <th className="pb-2 pr-4 font-medium">Held-out J</th>
              <th className="pb-2 pr-4 font-medium">95% CI</th>
              <th className="pb-2 pr-4 font-medium">Sens / Spec</th>
              <th className="pb-2 font-medium">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {r.leaderboard.map((e) => (
              <tr
                key={e.candidate}
                className={`border-t border-border align-top ${
                  e.composite ? "bg-muted/40" : ""
                }`}
              >
                <td className="py-3 pr-4">
                  <span className="font-mono text-sm font-semibold">{e.candidate}</span>
                  {e.composite && (
                    <div className="text-xs text-muted-foreground">
                      {e.components.join(" AND ")}
                    </div>
                  )}
                  {e.applicable && !e.composite && e.threshold !== null && (
                    <div className="text-xs text-muted-foreground">
                      threshold {e.threshold.toFixed(4)}
                    </div>
                  )}
                </td>
                <td className="py-3 pr-4">
                  <span className="font-mono text-sm font-semibold tabular-nums">
                    {e.applicable ? signed(e.heldout.youden_j) : "—"}
                  </span>
                  {e.applicable && <IntervalBar p={e.heldout} />}
                </td>
                <td className="py-3 pr-4 font-mono text-xs tabular-nums text-muted-foreground">
                  {e.applicable ? `${signed(e.heldout.j_low)} – ${signed(e.heldout.j_high)}` : "—"}
                </td>
                <td className="py-3 pr-4 font-mono text-xs tabular-nums text-muted-foreground">
                  {e.applicable
                    ? `${pct(e.heldout.sensitivity)} / ${pct(e.heldout.specificity)}`
                    : `${e.coverage}/${e.total} scored`}
                </td>
                <td className="py-3">
                  <Verdict entry={e} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {r.leaderboard.some((e) => e.composite) && (
        <div className="rounded-md border border-border bg-muted/30 p-4 text-sm">
          <span className="font-semibold">About “all of them”.</span> That row is the rule a
          pipeline would actually deploy — an image passes only if{" "}
          <span className="font-medium">every</span> candidate passes. It is{" "}
          <span className="font-medium">measured, not fitted</span>: each threshold was
          chosen to maximise its own candidate's J, and the conjunction of individually
          optimal thresholds is generally not the best conjunction. Fitting it jointly would
          mean sweeping a grid of threshold pairs against a handful of accepts, which finds a
          corner that separates the calibration split perfectly and generalises to nothing.
          So this number is what <em>this specific rule</em> does — neither the best
          achievable combined gate nor an estimate of one. It is also excluded from the
          winner above, because the frozen artifact carries one candidate and one threshold.
        </div>
      )}

      {/* Placed here, directly beneath the table, and never below the fold: a reader who
          stops after the leaderboard must still have seen these. */}
      <div className="space-y-3">
        {r.honesty.selection_effect && (
          <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
            <span className="font-semibold">⚠ Selection effect.</span>{" "}
            {r.honesty.selection_effect}
          </div>
        )}
        {r.honesty.labels_to_separate && (
          <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
            <span className="font-semibold">⚠ Cannot separate the leaders.</span> Their
            intervals overlap at this sample size, so ordering them would invent a precision
            this corpus does not have. About{" "}
            <span className="font-medium">{r.honesty.labels_to_separate} more labels</span>{" "}
            would resolve it.
          </div>
        )}
        {r.holdout_queries.length > 1 && (
          <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
            <span className="font-semibold">⚠ The held-out split has been read</span>{" "}
            {r.holdout_queries.length} times under different inputs. Only the first reading
            was unbiased; each later one was taken after seeing the previous result.
          </div>
        )}
        {r.honesty.majority_baseline !== null && (
          <p className="text-xs text-muted-foreground">
            Always answering with the majority class would agree{" "}
            {pct(r.honesty.majority_baseline)} of the time. That is why this reports J and
            not accuracy — on a corpus this lopsided, accuracy flatters any rule.
          </p>
        )}
      </div>

      {/* The decision, stated plainly. */}
      {r.honesty.no_candidate_beat_chance ? (
        <div className="space-y-2 rounded-md border border-destructive/50 bg-destructive/5 p-4">
          <h3 className="text-base font-semibold">No candidate beat chance on held-out data</h3>
          <p className="text-sm">
            That is a finding, not a failure. None of these can stand in for human judgement
            on this corpus, and shipping one anyway would be a verdict wearing authority it
            has not earned.
          </p>
        </div>
      ) : (
        r.chosen && (
          <div className="space-y-2 rounded-md border border-emerald-500/40 bg-emerald-500/5 p-4">
            <h3 className="text-base font-semibold">
              {r.chosen.candidate} at {r.chosen.threshold.toFixed(4)}
            </h3>
            {r.chosen.caveat && <p className="text-sm text-muted-foreground">{r.chosen.caveat}</p>}
          </div>
        )
      )}

      {/* Per-candidate evidence. */}
      <div className="space-y-5">
        <h3 className="text-base font-semibold">Does each candidate separate the classes?</h3>
        <p className="max-w-prose text-sm text-muted-foreground">
          Every sample as one real dot — nothing bucketed, smoothed or averaged. Shown on the
          calibration split, which is the data each threshold was fitted to, i.e. the
          candidate's best case. If the two rows overlap across the line, it cannot separate
          what a human could.
        </p>
        {/* The composite comes first and is styled apart: it is the rule a pipeline would
            actually deploy, so it is the row a reader should meet before the parts it is
            built from. A primary-tinted border and ground set it off from the individual
            candidates without competing with the green/red verdict colours. */}
        {combined && (
          <div className="space-y-1 rounded-md border-2 border-primary/50 bg-primary/5 p-4">
            <div className="flex flex-wrap items-baseline gap-x-3">
              <h4 className="font-mono text-sm font-semibold text-primary">
                {combined.candidate}
              </h4>
              <span className="rounded bg-primary/15 px-1.5 py-0.5 text-[11px] font-medium text-primary">
                the rule you'd deploy
              </span>
              <span className="text-xs text-muted-foreground">
                {combined.components.join(" AND ")} · calibration{" "}
                {signed(combined.calibration.youden_j)} → held-out{" "}
                {signed(combined.heldout.youden_j)}
              </span>
            </div>
            <p className="max-w-prose pt-1 text-xs text-muted-foreground">
              An image passes only if every candidate passes. Measured, not fitted — see the
              note under the leaderboard.
            </p>
            {/* No separation plot: a conjunction has no single axis to plot along. The
                matrix is the only honest picture of it. */}
            <div className="pt-3">
              <ConfusionMatrix samples={r.samples} candidate={combined.candidate} />
            </div>
          </div>
        )}

        {usable.map((e) => (
          <div
            key={e.candidate}
            className={`space-y-4 rounded-md border border-l-4 border-border bg-muted/20 p-4 ${verdictAccent(e)}`}
          >
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-baseline gap-x-3">
                <h4 className="font-mono text-sm font-semibold">{e.candidate}</h4>
                <Verdict entry={e} />
                <span className="ml-auto text-xs text-muted-foreground">
                  calibration J {signed(e.calibration.youden_j)} → held-out{" "}
                  {signed(e.heldout.youden_j)}
                </span>
              </div>
              {/* The held-out numbers surfaced on the card itself, so it reads on its own
                  without scrolling back to the leaderboard. Same values, same frozen artifact. */}
              <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs tabular-nums text-muted-foreground">
                <span>
                  95% CI ({signed(e.heldout.j_low)} – {signed(e.heldout.j_high)})
                </span>
                <span>
                  sens/spec {pct(e.heldout.sensitivity)} / {pct(e.heldout.specificity)}
                </span>
                {e.threshold !== null && <span>threshold {e.threshold.toFixed(4)}</span>}
              </div>
              {/* What this candidate measures and — the half that matters — what it is
                  blind to. Declared per project in lensguard.yaml, so the Report can
                  explain any project's candidates rather than the three the demo app
                  happened to use. A score shown without its blind spot invites more trust
                  than it has earned. */}
              <Explanation project={project.data} candidate={e.candidate} />
            </div>

            {/* The scatter takes the full width — its job is the horizontal spread of scores,
                which a half-width column would cramp. */}
            <SeparationPlot
              samples={r.samples.filter((s) => s.split === "calibration")}
              candidate={e.candidate}
              threshold={e.threshold ?? 0}
            />

            {/* ROC and the confusion matrix are both compact and roughly square, so they sit
                side by side to save vertical space; they stack on narrow screens. */}
            {e.roc ? (
              <div className="grid gap-6 lg:grid-cols-2 lg:items-start">
                <RocCurve roc={e.roc} candidate={e.candidate} heldoutPerf={e.heldout} />
                <ConfusionMatrix samples={r.samples} candidate={e.candidate} />
              </div>
            ) : (
              <ConfusionMatrix samples={r.samples} candidate={e.candidate} />
            )}
          </div>
        ))}
      </div>

      <p className="text-xs text-muted-foreground">
        {project.data && (
          <>
            Project at <code className="font-mono">{project.data.root}</code>.{" "}
          </>
        )}
        Artifact v{r.artifact_version}, derived {r.derived_at.slice(0, 10)}. The split was
        assigned before any labelling and stored, so it could not be reshaped once the
        outcomes were visible.
      </p>
    </section>
  )
}
