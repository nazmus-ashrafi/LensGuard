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
import { ConfusionMatrix, Rate } from "@/components/evaluation/ConfusionMatrix"
import { RocCurve } from "@/components/evaluation/RocCurve"
import { outcome, outcomes, thresholdText } from "@/lib/results"
import { HeldOutMeter, MeterScale, Verdict } from "@/components/evaluation/HeldOutMeter"
import { GateActions } from "@/components/evaluation/GateActions"
import { FigureExport } from "@/components/evaluation/FigureExport"
import { Methods } from "@/components/evaluation/Methods"
import { ReadingGuide } from "@/components/evaluation/ReadingGuide"
import { pct, signed } from "@/lib/format"

import { HeaderActions } from "@/components/Layout"
import { Help } from "@/components/Help"

function calibrationNote({ sensitivity, specificity, youden_j }: LeaderboardEntry["calibration"]) {
  if (sensitivity === 0 && specificity === 1) return "The fitted rule rejected every calibration image."
  if (sensitivity === 1 && specificity === 0) return "The fitted rule accepted every calibration image."
  if (youden_j === 0) return "The fitted rule had J = 0 on the calibration images."
  return null
}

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

export function Report({ project }: { project: Project }) {
  const report = useAsync(getReport)

  if (report.loading) return <LoadingState label="Reading the frozen report…" />
  if (report.error) return <ErrorNote error={report.error} title="Could not read the report." />
  if (!report.data)
    return (
      <EmptyState title="No bake-off has run yet.">
        <p>{project.name}</p>
        Run <code className="font-mono">lensguard bake-off</code> in the project directory, then reload.
      </EmptyState>
    )

  return (
    <ScoreSourceProvider value={report.data.score_provenance ?? {}}>
      <ReportContent report={report.data} project={project} />
    </ScoreSourceProvider>
  )
}

function Warnings({ r }: { r: FrozenReport }) {
  return (
    <>
      {!r.demo &&
        (r.corpus.label_provenance === "imported" || r.corpus.label_provenance === "mixed") && (
        <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
          <span className="font-semibold">This project includes imported verdicts.</span> LensGuard cannot verify
          whether those labellers saw candidate scores.
        </div>
      )}

      {r.corpus.split_freeze?.grouped && (
        <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
          <span className="font-semibold">
            The split was grouped by {r.corpus.split_freeze.group_by}.
          </span>{" "}
          {r.corpus.split_freeze.units} images fall into{" "}
          {r.corpus.split_freeze.groups} groups, and images sharing a group stayed on the
          same side. The intervals count images individually.{" "}
          <span className="font-medium text-foreground">
            They may be too narrow if results within a group are correlated.
          </span>
        </div>
      )}

      {!r.corpus.all_labels_blind && (
        <div className="rounded-md border border-destructive/50 bg-destructive/5 p-4 text-sm">
          <span className="font-semibold">Some labels were given with a score visible.</span> This
          may have influenced the verdicts.
        </div>
      )}

        {r.holdout_queries.length > 1 && (
          <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-4 text-sm">
            <span className="font-semibold">⚠ The held-out split has been read</span>{" "}
            {r.holdout_queries.length} times under different inputs. Later readings may
            reflect earlier results.
          </div>
        )}
    </>
  )
}

function Conclusion({ r }: { r: FrozenReport }) {
  const measured = r.leaderboard.filter(e => e.applicable && e.heldout.youden_j !== null)
  const supported = measured.filter(e => e.heldout.beats_chance)
  const leader = supported[0]
  const n = r.leaderboard.length
  const all = n === supported.length
  const tied = !r.chosen && leader?.ties_with.length > 0
  const names = new Intl.ListFormat("en").format(leader?.ties_with ?? [])
  const allOverlap = all && supported.every(e => e.ties_with.length === n - 1)
  let headline = `${supported.length} of ${n} candidates beat chance`
  if (!measured.length) headline = "No held-out J available"
  else if (!leader) headline = "No candidate clearly beat chance"
  else if (n === 1) headline = `${leader.candidate} beats chance`
  else if (all) headline = n === 2 ? "Both candidates beat chance" : `All ${n === 3 ? "three" : n} candidates beat chance`

  return (
    <section className="grid items-center gap-5 rounded-2xl border bg-card p-5 sm:p-6 lg:grid-cols-[32%_1fr]">
      <h2 className="text-2xl leading-tight font-bold tracking-tight lg:max-w-[15rem]">
        {headline}{" "}
        {tied && <Help title="overlapping intervals">
          <p>The interval for {leader.candidate} overlaps {names}. LensGuard leaves these candidates unranked under its overlap rule.</p>
          {r.honesty.labels_to_separate && <p>If the observed gap persists, a rough estimate is {r.honesty.labels_to_separate} more labels in a new project for non-overlapping intervals. The gap may change or disappear.</p>}
        </Help>}
      </h2>
      <div className="space-y-1.5 border-t pt-4 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-6">
        {r.chosen ? (
          <p>LensGuard selected <strong>{r.chosen.candidate}</strong> at a threshold of {r.chosen.threshold}. Scores at or {r.chosen.higher_is_better ? "above" : "below"} it pass.</p>
        ) : tied ? (
          <p>{allOverlap ? "Their 95% confidence intervals overlap, so LensGuard cannot rank them or select one automatically." :
            `The 95% confidence interval for ${leader.candidate} overlaps ${names}. LensGuard cannot rank those candidates or select one automatically.`}</p>
        ) : (
          <p>LensGuard froze no gate. Further evaluation requires a new project with fresh held-out images.</p>
        )}
        {(r.honesty.selection_effect || measured.length > 1) && <p className="text-sm text-muted-foreground">
          Choosing the highest held-out J tends to overstate the selected candidate’s performance on new images.
        </p>}
      </div>
    </section>
  )
}

function Results({ r }: { r: FrozenReport }) {
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center gap-1">
        <h2 className="text-xl font-semibold tracking-tight">Held-out results</h2>
        <Help title="held-out results">
          <p>LensGuard fits each threshold on calibration images and measures agreement on held-out images. Youden’s J is sensitivity + specificity − 1. The chance benchmark is J = 0.</p>
          {r.honesty.majority_baseline !== null && <p>A rule that always returns the majority class would agree with {pct(r.honesty.majority_baseline)} of the verdicts. J is reported instead of accuracy because accuracy credits such a rule.</p>}
        </Help>
        <span className="ml-auto flex items-center gap-2 text-sm text-muted-foreground">
          <span className="size-2.5 rounded-full bg-foreground" /> Youden’s J
          <span className="ml-2 h-0.5 w-6 bg-emerald-500" /> 95% confidence interval
        </span>
      </div>
      <div className="overflow-hidden rounded-2xl border bg-card">
        <table className="block w-full table-fixed text-left text-sm tabular-nums lg:table">
          <thead className="hidden bg-muted text-muted-foreground lg:table-header-group">
            <tr className="[&_th]:px-2 [&_th]:py-3.5 [&_th]:font-medium">
              <th className="w-[14%] pl-5!">Candidate</th>
              <th className="w-[23%]"><MeterScale /></th>
              <th className="w-[13%]">J and 95% CI</th>
              <th>Sensitivity</th><th>Specificity</th><th className="w-[13%]">Verdict</th>
              <th className="w-[14%]">Overlaps with</th>
            </tr>
          </thead>
          <tbody className="block lg:table-row-group">
            {r.leaderboard.map(e => {
              const h = e.heldout
              const note = e.applicable && calibrationNote(e.calibration)
              return (
                <tr key={e.candidate} className="grid grid-cols-2 items-center gap-3 border-t p-4 first:border-t-0 lg:table-row lg:[&_td]:px-2 lg:[&_td]:py-3.5 [&_td>small]:block [&_td>small]:text-sm [&_td>small]:text-muted-foreground lg:[&_td>small]:hidden">
                  <td className="col-span-2 lg:pl-5!">
                    {e.applicable ? <>
                      <a className="studio-link text-lg" href={`#candidate-${encodeURIComponent(e.candidate)}`}>{e.candidate}</a>
                      <div className="text-muted-foreground">Threshold {thresholdText(e)}</div>
                      {e.rating_rule && <div>{e.rating_rule}</div>}
                    </> : <strong>{e.candidate}</strong>}
                  </td>
                  {e.applicable ? <>
                    <td className="relative col-span-2 lg:before:absolute lg:before:inset-y-0 lg:before:left-1/2 lg:before:border-l lg:before:border-dashed lg:before:border-muted-foreground/40">
                      <div className="lg:hidden"><MeterScale /></div>
                      <HeldOutMeter p={h} />
                    </td>
                    <td className="col-span-2">
                      <small>J and 95% CI</small>
                      <strong className="block text-lg">{signed(h.youden_j)}</strong>
                      <span className="text-muted-foreground">{signed(h.j_low)} to {signed(h.j_high)}</span>
                    </td>
                    <td><small>Sensitivity</small><Rate entry={e} samples={r.samples} sensitivity /></td>
                    <td><small>Specificity</small><Rate entry={e} samples={r.samples} sensitivity={false} /></td>
                    <td><small>Verdict</small><Verdict p={h} />{note && <p className="text-amber-700 dark:text-amber-400">{note}</p>}</td>
                    <td><small>Overlaps with</small>{e.ties_with.join(", ") || (outcome(h) === outcomes.missing ? "Unavailable" : "None")}</td>
                  </> : (
                    <td colSpan={6} className="col-span-2">Not measured · {e.coverage}/{e.total} scored · {e.skipped_reason}</td>
                  )}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function Source({ r, project }: { r: FrozenReport; project: Project }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 text-sm text-muted-foreground">
      <div className="flex flex-wrap items-center gap-1">
        {r.demo ? <strong className="rounded-md border border-violet-500/30 bg-violet-500/10 px-2 py-1 font-medium text-violet-800 dark:text-violet-300">
          Imported scores and human ratings from DreamBench++
        </strong> : <span>Report details</span>}
        <Help title="report details">
          {r.demo ? <>
            <p>The source was declared at import. LensGuard cannot independently verify it or whether reviewers saw scores.</p>
            <p>LensGuard converted DreamBench++ human ratings to binary verdicts and assigned the calibration and held-out sets.</p>
          </> : <p>{r.corpus.split_freeze ? "LensGuard froze the split before recording verdicts in this project." : "The split arrived with the imported corpus. LensGuard did not assign it."}</p>}
          <p>{r.corpus.verdicts.accept ?? 0} images were accepted and {r.corpus.verdicts.reject ?? 0} rejected.</p>
          {!r.interval_method && <p>This saved report does not identify its interval method.</p>}
          <p>Project at <code>{project.root}</code>. Artifact v{r.artifact_version}, derived {r.derived_at.slice(0, 10)}.</p>
        </Help>
        {r.interval_method && <span>95% CI · {r.interval_method}</span>}
      </div>
      {r.deployment?.error && <p>Gate export unavailable. {r.deployment.error}</p>}
    </div>
  )
}

function Candidate({ e, r, project }: { e: LeaderboardEntry; r: FrozenReport; project: Project }) {
  const h = e.heldout
  return (
    <article id={`candidate-${e.candidate}`} className={`scroll-mt-4 space-y-5 rounded-2xl border border-l-[3px] bg-card p-4 sm:p-7 ${outcome(h).edge}`}>
      <div className="flex flex-wrap items-center gap-x-8 gap-y-2">
        <div className="min-w-0">
          <h3 className="text-xl font-bold">{e.candidate}</h3>
          <ScoreBadge candidate={e.candidate} />
        </div>
        <div className="text-sm">
          <Verdict p={h} />
          {!!e.ties_with.length && <p className="text-muted-foreground">Overlaps with {e.ties_with.join(", ")}</p>}
        </div>
        <span className="ml-auto text-sm text-muted-foreground">
          Calibration J {signed(e.calibration.youden_j)}　→　Held-out {signed(h.youden_j)}
        </span>
        {r.run_id && <FigureExport entry={e} runId={r.run_id} />}
      </div>
      <div className="flex flex-wrap items-center gap-x-9 gap-y-3 border-y py-4 text-sm text-muted-foreground tabular-nums [&_strong]:block [&_strong]:text-lg [&_strong]:text-foreground">
        <div className="mr-auto w-full max-w-[22rem]"><MeterScale /><HeldOutMeter p={h} /></div>
        <div>Held-out J · 95% CI<strong>{signed(h.youden_j)}　[{signed(h.j_low)}, {signed(h.j_high)}]</strong></div>
        <div>Sensitivity<strong>{pct(h.sensitivity)}</strong></div>
        <div>Specificity<strong>{pct(h.specificity)}</strong></div>
        <div>Threshold<strong>{thresholdText(e)}</strong>{e.rating_rule}</div>
      </div>
      <Explanation project={project} candidate={e.candidate} />
      {e.judge && (
        <details className="mt-2 text-sm">
          <summary className="cursor-pointer">Judge prompt and settings</summary>
          <p className="my-2 whitespace-pre-wrap break-words">{e.judge.judge_prompt}</p>
          <p>Image order · {e.judge.images.join(" → ")}</p>
          <p>Ollama {e.judge.ollama_version} · temperature {e.judge.options.temperature}</p>
          <p className="break-all font-mono text-xs">Model digest · {e.judge.digest}</p>
          <p>Score = (rating − 1) / 4. LensGuard fits the threshold on calibration data.</p>
        </details>
      )}
      {e.threshold !== null && <SeparationPlot samples={r.samples.filter(s => s.split === "calibration")} candidate={e.candidate} threshold={e.threshold} />}
      <div className={`grid gap-8 border-t pt-5 ${e.roc ? "lg:grid-cols-2" : ""}`}>
        {e.roc && <RocCurve roc={e.roc} candidate={e.candidate} heldoutPerf={h} />}
        <ConfusionMatrix samples={r.samples} entry={e} />
      </div>
    </article>
  )
}

function ReportContent({ report: r, project }: { report: FrozenReport; project: Project }) {
  const usable = r.leaderboard.filter(e => e.applicable)
  const guide = usable.find(e => outcome(e.heldout) !== outcomes.missing) ?? usable[0]
  return (
    <div className="space-y-6">
      {guide && <HeaderActions><ReadingGuide entry={guide} /></HeaderActions>}
      <div className="space-y-2">
        <h1 className="text-3xl font-bold tracking-tight">{r.project ?? project.name ?? "Report"}</h1>
        <p className="text-muted-foreground">{r.corpus.labelled} labelled images · {r.corpus.calibration} calibration · {r.corpus.heldout} held-out · Frozen {r.derived_at.slice(0, 10)}</p>
      </div>
      <Conclusion r={r} />
      <Warnings r={r} />
      <div className="space-y-2">
        <Results r={r} />
        <Source r={r} project={project} />
        <Methods report={r} />
      </div>
      {!r.deployment?.error && !r.honesty.no_candidate_beat_chance && <GateActions report={r} root={project.root} />}
      {!!usable.length && <>
        <div className="flex items-center gap-1 border-t pt-5">
          <h2 className="text-xl font-semibold tracking-tight">Candidate details</h2>
          <Help title="candidate details">
            <p>Each point is one sample. No binning, smoothing or averaging is applied. The plots use the calibration split, on which each threshold was fitted, and therefore show each candidate at its most favourable.</p>
          </Help>
        </div>
        {usable.map(e => <Candidate key={e.candidate} e={e} r={r} project={project} />)}
      </>}
    </div>
  )
}
