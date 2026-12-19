import {
  getReport,
  type LeaderboardEntry,
  type Project,
  type Report as FrozenReport,
} from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { ErrorNote } from "@/components/ErrorNote"
import { ScoreBadge, ScoreSourceProvider } from "@/components/ScoreBadge"
import { LoadingState, EmptyState } from "@/components/PageState"
import { SeparationPlot } from "@/components/evaluation/SeparationPlot"
import { ConfusionMatrix } from "@/components/evaluation/ConfusionMatrix"
import { RocCurve } from "@/components/evaluation/RocCurve"
import { HeldOutMeter, MeterScale, NotMeasured } from "@/components/evaluation/HeldOutMeter"
import { ReadingGuide } from "@/components/evaluation/ReadingGuide"
import { count, pct, signed } from "@/lib/format"

/**
 * How well each candidate agrees with the human verdicts, and whether any beats chance.
 *
 * Every number here is read from the frozen artifact, never recomputed in the browser: a
 * page that re-derives what it displays can drift from what was actually frozen, and then
 * the page and the record disagree about what was measured.
 *
 * The decision card sits above the per-candidate detail rather than in a footer. A reader who
 * stops after the leaderboard must still see whether there is one winner, several supported
 * candidates, or none, because the leaderboard alone invites a ranking the evidence may not.
 */

function Verdict({ entry }: { entry: LeaderboardEntry }) {
  if (!entry.applicable) {
    return (
      <span className="block max-w-64 text-xs leading-snug text-muted-foreground">
        {entry.skipped_reason}
      </span>
    )
  }
  if (entry.heldout.beats_chance) {
    return <span className="whitespace-nowrap text-sm font-bold text-emerald-600 dark:text-emerald-400">beats chance</span>
  }
  if (entry.ties_with.length > 0) {
    return (
      <span className="text-sm font-bold text-amber-600 dark:text-amber-400">
        ties {entry.ties_with.join(", ")}
      </span>
    )
  }
  return (
    <span className="whitespace-nowrap text-sm font-bold text-destructive">no better than chance</span>
  )
}

/** One held-out rate with the images behind it; a class with no images has no rate. */
function RateLine({ label, rate, n, noun }: { label: string; rate: number | null; n: number; noun: string }) {
  return (
    <div className="whitespace-nowrap">
      {label}{" "}
      {rate === null ? `undefined (no ${noun} images)` : `${pct(rate)} (${count(rate, n)}/${n})`}
    </div>
  )
}

/**
 * A candidate's own account of itself, from `lensguard.yaml`.
 *
 * Renders nothing when the project declared none — an invented explanation would be worse
 * than an absent one, since the whole point is stating a limit the author knows about.
 */
function Explanation({ project, candidate }: { project: Project; candidate: string }) {
  const entry = project.explanations.find((x) => x.candidate === candidate)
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

export function Report({ project }: { project: Project }) {
  const report = useAsync(getReport)

  if (report.loading) return <LoadingState label="Reading the frozen report…" />
  if (report.error) return <ErrorNote error={report.error} title="Could not read the report." />
  if (!report.data)
    return (
      <EmptyState title="No bake-off has run yet.">
        Run <code className="font-mono">lensguard bake-off</code> in the project directory, then reload.
      </EmptyState>
    )

  return (
    <ScoreSourceProvider value={report.data.score_provenance ?? {}}>
      <ReportContent report={report.data} project={project} />
    </ScoreSourceProvider>
  )
}

function ReportContent({ report: r, project }: { report: FrozenReport; project: Project }) {
  const usable = r.leaderboard.filter((e) => e.applicable)
  // Something beat chance, yet no gate was frozen: the leader's interval overlaps another
  // candidate's. Same reasoning and wording as the terminal report.
  const winners = usable.filter((e) => e.heldout.beats_chance)
  const leader = winners[0]
  const unseparated = !r.honesty.no_candidate_beat_chance && !r.chosen && leader !== undefined
  const tiedWinners = leader
    ? leader.ties_with.filter((name) => winners.some((w) => w.candidate === name))
    : []
  // The reading guide is taught on the first row that has a held-out result.
  const guideRow = usable.find((e) => e.heldout.youden_j !== null)
  const listNames = (names: string[]) =>
    new Intl.ListFormat("en", { type: "conjunction" }).format(names)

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
          {guideRow && (
            <span className="ml-auto">
              <ReadingGuide entry={guideRow} verdict={<Verdict entry={guideRow} />} />
            </span>
          )}
        </div>
        <p className="max-w-prose text-sm text-muted-foreground">
          Each candidate's threshold was fitted on the calibration split alone, then read{" "}
          <span className="font-medium text-foreground">once</span> on held-out data it had
          never seen. Youden's J is sensitivity + specificity − 1, so{" "}
          <span className="font-medium text-foreground">zero means no discrimination</span>.
        </p>
      </header>

      {!r.demo &&
        (r.corpus.label_provenance === "imported" || r.corpus.label_provenance === "mixed") && (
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
            The intervals are therefore narrower than the evidence supports.
          </span>
        </div>
      )}

      {!r.corpus.all_labels_blind && (
        <div className="rounded-md border border-destructive/50 bg-destructive/5 p-4 text-sm">
          <span className="font-semibold">Some labels were given with a score visible.</span> A
          threshold fitted to verdicts anchored on a score is circular, so these results are
          not valid.
        </div>
      )}

      {/* The leaderboard. */}
      <div className="overflow-x-auto">
        <table className="min-w-[620px] text-left">
          <thead>
            <tr className="text-xs uppercase tracking-wide text-muted-foreground">
              <th className="pb-2 pr-4 align-bottom font-medium">Candidate</th>
              <th className="w-[420px] min-w-[320px] pb-2 pr-8 align-bottom font-medium">
                Held-out J · 95% CI
                <MeterScale />
              </th>
              <th className="pb-2 pr-6 align-bottom font-medium">Sensitivity / Specificity</th>
              <th className="pb-2 align-bottom font-medium">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {r.leaderboard.map((e) => (
              <tr key={e.candidate} className="border-t border-border align-middle">
                <td className="whitespace-nowrap py-3 pr-4">
                  <span className="font-mono text-sm font-semibold">{e.candidate}</span>
                  {e.coverage > 0 && <ScoreBadge candidate={e.candidate} />}
                  {e.applicable && e.threshold !== null && (
                    <div className="text-xs text-muted-foreground">
                      threshold {e.threshold.toFixed(4)}
                    </div>
                  )}
                </td>
                <td className="py-3 pr-8">
                  {e.applicable ? (
                    <HeldOutMeter p={e.heldout} />
                  ) : (
                    <NotMeasured>
                      not measured · {e.coverage}/{e.total} scored
                    </NotMeasured>
                  )}
                </td>
                <td className="py-3 pr-6">
                  {e.applicable && (
                    <div className="text-xs tabular-nums text-muted-foreground">
                      <RateLine label="sensitivity" rate={e.heldout.sensitivity} n={e.heldout.accepts} noun="accepted" />
                      <RateLine label="specificity" rate={e.heldout.specificity} n={e.heldout.rejects} noun="rejected" />
                    </div>
                  )}
                </td>
                <td className="py-3">
                  <Verdict entry={e} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {r.interval_method && (
          <p className="pt-2 text-xs text-muted-foreground">95% CI: {r.interval_method}.</p>
        )}
      </div>

      {/* The decision, stated plainly. */}
      {r.honesty.no_candidate_beat_chance ? (
        <div className="space-y-2 rounded-md border border-destructive/50 bg-destructive/5 p-4">
          <h3 className="text-base font-semibold">No candidate beat chance on held-out data</h3>
          <p className="text-sm">
            On {r.corpus.heldout} held-out images, no candidate agreed with the human verdicts
            better than chance; this evidence supports none of them as a gate. Further
            evaluation requires a new project with fresh held-out images.
          </p>
        </div>
      ) : unseparated && leader ? (
        <div className="space-y-2 rounded-md border border-amber-500/40 bg-amber-500/5 p-4">
          <h3 className="text-base font-semibold">
            No gate was frozen: the leading candidates cannot be separated
          </h3>
          {tiedWinners.length > 0 ? (
            <p className="text-sm">
              <span className="font-mono">{listNames([leader.candidate, ...tiedWinners])}</span>{" "}
              beat chance, but their intervals overlap, so this evidence cannot separate them
              and no gate was frozen.
            </p>
          ) : (
            <p className="text-sm">
              <span className="font-mono">{leader.candidate}</span> beats chance, but its
              interval overlaps{" "}
              <span className="font-mono">{listNames(leader.ties_with)}</span>, which{" "}
              {leader.ties_with.length === 1 ? "does" : "do"} not, so this evidence cannot
              separate them and no gate was frozen.
            </p>
          )}
          {r.honesty.labels_to_separate && (
            <p className="text-sm">
              If the gap observed here reflects a real difference, separating them would take
              on the order of{" "}
              <span className="font-medium">{r.honesty.labels_to_separate} more labels</span>{" "}
              in a new project; a smaller real difference would take more, and there may be
              none.
            </p>
          )}
          {r.honesty.selection_effect && (
            <p className="text-xs text-muted-foreground">{r.honesty.selection_effect}</p>
          )}
        </div>
      ) : (
        r.chosen && (
          <div className="space-y-2 rounded-md border border-emerald-500/40 bg-emerald-500/5 p-4">
            <h3 className="text-base font-semibold">
              {r.chosen.candidate} at {r.chosen.threshold.toFixed(4)}
            </h3>
            <ScoreBadge candidate={r.chosen.candidate} />
            {r.honesty.selection_effect && (
              <p className="text-xs text-muted-foreground">{r.honesty.selection_effect}</p>
            )}
          </div>
        )
      )}

      <div className="space-y-3">
        {r.holdout_queries.length > 1 && (
          <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
            <span className="font-semibold">⚠ The held-out split has been read</span>{" "}
            {r.holdout_queries.length} times under different inputs. Only the first reading
            was unbiased; each later one was taken after seeing the previous result.
          </div>
        )}
        {r.honesty.majority_baseline !== null && (
          <p className="text-xs text-muted-foreground">
            A rule that always returns the majority class would agree with{" "}
            {pct(r.honesty.majority_baseline)} of the verdicts. J is reported instead of
            accuracy because accuracy credits such a rule.
          </p>
        )}
      </div>

      {/* Per-candidate evidence. */}
      <div className="space-y-5">
        <h3 className="text-base font-semibold">Class separation by candidate</h3>
        <p className="max-w-prose text-sm text-muted-foreground">
          Each point is one sample; no binning, smoothing or averaging is applied. The plots
          use the calibration split, on which each threshold was fitted, and therefore show
          each candidate at its most favourable.
        </p>
        {usable.map((e) => (
          <div
            key={e.candidate}
            className={`space-y-4 rounded-md border border-l-4 border-border bg-muted/20 p-4 ${verdictAccent(e)}`}
          >
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-baseline gap-x-3">
                <div>
                  <h4 className="font-mono text-sm font-semibold">{e.candidate}</h4>
                  <ScoreBadge candidate={e.candidate} />
                </div>
                <Verdict entry={e} />
                <span className="ml-auto text-xs text-muted-foreground">
                  calibration J {signed(e.calibration.youden_j)} → held-out{" "}
                  {signed(e.heldout.youden_j)}
                </span>
              </div>
              {/* The held-out numbers surfaced on the card itself, so it reads on its own
                  without scrolling back to the leaderboard: the same meter and scale as the
                  leaderboard, from the same frozen artifact. */}
              <div className="flex flex-wrap items-end gap-x-8 gap-y-2 pt-1">
                <div className="w-[420px] max-w-full">
                  <div className="text-[11px] uppercase tracking-wide text-muted-foreground">
                    Held-out J · 95% CI
                    <MeterScale />
                  </div>
                  <HeldOutMeter p={e.heldout} />
                </div>
                <div className="pb-3 font-mono text-xs tabular-nums text-muted-foreground">
                  sens/spec {pct(e.heldout.sensitivity)} / {pct(e.heldout.specificity)}
                  {e.threshold !== null && (
                    <>
                      <br />
                      threshold {e.threshold.toFixed(4)}
                    </>
                  )}
                </div>
              </div>
              {/* What this candidate measures and — the half that matters — what it is
                  blind to. Declared per project in lensguard.yaml, so the Report can
                  explain any project's candidates rather than the three the demo app
                  happened to use. A score shown without its blind spot invites more trust
                  than it has earned. */}
              <Explanation project={project} candidate={e.candidate} />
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
        Project at <code className="font-mono">{project.root}</code>.{" "}
        Artifact v{r.artifact_version}, derived {r.derived_at.slice(0, 10)}. {r.demo ? (
          <>LensGuard converted DreamBench++ human ratings to binary verdicts and
            assigned the calibration and held-out sets.</>
        ) : r.corpus.split_freeze ? (
          <>
            The split was assigned before any labelling and stored, so it could not be
            reshaped once the outcomes were visible.
          </>
        ) : (
          <>The split arrived with the imported corpus; LensGuard did not assign it.</>
        )}
      </p>
    </section>
  )
}
