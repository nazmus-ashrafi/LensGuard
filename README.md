<div align="center">

<h1><img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/web/public/favicon.svg" alt="LensGuard logo: an eye with a shield as iris and pupil" height="32" align="absmiddle"> LensGuard</h1>

**Validation of image-quality metrics and LLM judges against blind human verdicts.**

LensGuard compares image-quality metrics and local LLM judges with human verdicts.
It fits thresholds on calibration images and reports agreement and uncertainty on held-out images.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/nazmus-ashrafi/LensGuard/blob/main/LICENSE.txt)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

[Demo](#demo) · [The problem](#the-problem) · [Quick start](#quick-start) · [Methodology](#methodology)

</div>

---

## Demo

A report on a pre-scored demo corpus, derived live with no model download, account or
configuration:

```sh
pip install lensguard
lensguard demo                 # derives live from shipped scores and opens the Studio
```

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/demo-studio.png" alt="The LensGuard demo report" width="760">
</p>

## The problem

Image-generation pipelines often gate outputs with a fixed metric threshold, such as
`if clip_score > 0.25`, copied from another project or chosen without validation on the images
being produced. Whether such a threshold separates acceptable from unacceptable images on that
data is rarely measured, and neither is whether DINO, SigLIP or an LLM judge would perform
better.

**A metric returns a score whether or not it agrees with human judgement**, so a poorly chosen
threshold can admit unacceptable images, such as those with warped edges or garbled text,
without any visible error.

## What LensGuard found on its own data

LensGuard grew out of an image-generation app gated by CLIP and DINO. Its rule was fitted to
97 blind human labels on a calibration split, then validated once on held-out data:

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/calibration-trap-branded.png" alt="LensGuard's measured calibration trap: the rule scored Youden's J plus 0.582 on the calibration data where it was fitted, but the same frozen rule scored minus 0.052 on held-out data, with 60 percent sensitivity and 34.8 percent specificity." width="760">
</p>

The rule scored J = +0.582 on calibration data and J = −0.052 on held-out data.
We kept the original threshold after seeing the held-out result.

This result cannot be obtained without comparing candidate scores with human decisions.
LensGuard makes that comparison repeatable on any labelled image set.

## Quick start

LensGuard takes one local project through six stages:

```sh
pip install lensguard
```

1. **Raw images and metadata** — organize output images, their prompts, and source images.
2. **`lensguard init`** — add `lensguard.yaml` to the project folder.
3. **`lensguard prepare`** — create `lensguard.db` and freeze the split.
4. **`lensguard label`** — add blind human verdicts to the ledger.
5. **`lensguard bake-off`** — score, validate once, and freeze `lensguard.json`.
6. **`lensguard studio`** — read the stored report.

**Already have human verdicts?** Add `verdicts: ./verdicts.csv` to `lensguard.yaml`
alongside your images, metadata and candidates. Use exactly these two columns.

```csv
filename,verdict
first.png,accept
second.png,reject
```

Include each output filename once, even when using `sample`. Run `lensguard prepare`
and then `lensguard bake-off`. Skip `lensguard label`. LensGuard freezes the split
before attaching the selected verdicts, locks them, and checks for both classes in
each split. It records the verdicts as imported and computes the scores locally.
It cannot verify whether the original labellers saw scores. Keep the CSV unchanged.
This workflow creates a new split. Use it only for data without a prescribed split.

Already have scores and human verdicts for a corpus? `lensguard import corpus.csv` loads
them in place of `prepare` and `label`. LensGuard records those verdicts as imported,
because it cannot check that they were given blind.

Each score column must use one source, model version and scoring procedure throughout.
For a single source, `lensguard import corpus.csv --source "Lab A"` records the attribution
for all scores. For different sources, supply a column such as `dino_score_source` alongside
`dino_score`. An optional `dino_score_snapshot` column identifies the model version.
Declarations must agree across all scored rows for each candidate. LensGuard checks
these declarations for consistency. The data provider is responsible for ensuring
that the same model and preprocessing were used throughout each column.

Studio displays score provenance beneath each candidate. Imported scores can be
unnamed or carry a declared source. Locally scored candidates are marked
`Computed by LensGuard`, and scores read from a `scores` file are marked `Supplied`.
Use distinct candidate names for imported and local scores.

### 1. Organize raw images and metadata

LensGuard pairs each output image with a reference image. Include a prompt for candidates
that compare the output with a description. Use this layout:

```text
my-project/
├── images/                  # output images
│   ├── result-001.png
│   └── result-002.png
├── references/              # source images used to create outputs
│   ├── source-001.png
│   └── source-002.png
└── metadata.csv
```

```csv
filename,prompt,reference
result-001.png,"A product on a beach",references/source-001.png
result-002.png,"A product in snow",references/source-002.png
```

Output filenames must be unique, and reference paths are relative to the project folder.
Browse the repository's [`examples/img2img-project`](https://github.com/nazmus-ashrafi/LensGuard/tree/main/examples/img2img-project) template for
the same structure as one complete image-to-image pair. Copy its structure, then replace the
example pair with your own data.

The number of pairs you need depends on class balance, image diversity and the size of the
differences you want to detect. Each CSV row links an output image to its reference image
and optional prompt. If you reuse a reference, group by reference to keep related outputs
together. Both calibration and held-out data need accepted and rejected examples.

### 2. Initialize the project

Add LensGuard's project configuration to the folder:

```sh
lensguard init --example my-project
```

This creates `my-project/lensguard.yaml`. It does not move or modify your images. The generated
file points LensGuard at the inputs from Step 1 and chooses a sensible starting experiment:

```yaml
images: ./images
metadata: ./metadata.csv

sample: 150
split: 0.7

candidates:
  - clip
  - dino
  - siglip
```

- `sample` is the maximum number of image pairs LensGuard will ask you to label. If your
  project has fewer, LensGuard uses them all.
- `split` keeps 70% for fitting thresholds and 30% for the one held-out validation.
- `candidates` are the metrics or local LLM judges LensGuard will compare against your
  verdicts. LensGuard currently implements:

| Candidate | What it checks | Uses |
| --- | --- | --- |
| `clip` | Whether the output image matches the prompt | Prompt |
| `siglip` | Prompt matching with a stronger image–text model | Prompt |
| `dino` | Whether the output image still contains the same subject | Reference image |
| `lpips` | How perceptually different the output image is | Reference image |
| `ollama:<model>` | User-defined image criteria | Installed local vision model, image order and grading prompt |
| Any other name, with `scores` | The researcher's own metric | A CSV of its score for each image |

To use the local CLIP, DINO, SigLIP, or LPIPS candidates, install their model dependencies once:

```sh
pip install "lensguard[metrics]"
```

To use the free local LLM judge, start Ollama and pull a model with vision support:

```sh
ollama pull qwen3.5:4b
```

Then select it in `lensguard.yaml`:

```yaml
candidates:
  - name: ollama:qwen3.5:4b
    images: [reference, output]
    judge_prompt: |
      Rate how well the output preserves the subject in the reference.
      1 means a different subject, 3 means partial resemblance,
      and 5 means the same subject with distinguishing features intact.
```

Use the exact model name and tag from `ollama list`. Each judge needs its own
`judge_prompt` and an explicit image order. Choose `[reference, output]` for a pair
or `[output]` to send just the output from each pair. To include an image description,
write `{{prompt}}` in the rubric. Every selected row then needs a metadata prompt.
For example, use `How closely does the output match {{prompt}}?` with `[output]`.

LensGuard requests one integer from 1 to 5, with higher ratings indicating better
results. It converts the rating to a score with `(rating - 1) / 4`, fits the decision
threshold on calibration data and reports the corresponding rating rule. A malformed
response stops scoring. The model's ratings are candidate scores, separate from human verdicts.

The local judge needs no extra Python package. Use a local Ollama server with vision
support and structured responses. Check your rubric and image order on separate
practice data first. Vision support alone does not establish how a model handles
two images. The same settings can produce different responses.

The rubric is stored in the project and exported in `lensguard.json`. Keep secrets
out of it. Before new scoring and evaluation, LensGuard checks the model digest,
Ollama version and grading settings against the prepared project. A previously
evaluated report opens in Studio without Ollama. Older projects with bare judge
names need a new project with explicit settings for new scoring.

To test a metric LensGuard does not run, supply its scores in a CSV file with exactly
two columns:

```csv
filename,score
first.png,0.82
second.png,0.47
```

Name the file under a candidate of its own and state which way the scores point:

```yaml
candidates:
  - clip
  - name: mymetric
    scores: ./mymetric.csv
    higher_is_better: true
```

Every selected image needs one finite score. Rows for images that `sample` leaves out are
allowed. A filename that is not in the image folder is refused. `prepare` records the file's
SHA-256 with the split, before any verdict exists, and `bake-off` refuses the project if the
file has changed. The scores enter the ledger only at `bake-off`, so the Label screen cannot
show them. LensGuard cannot know whether the person labelling has seen the file, and it
cannot recompute supplied scores. Studio marks them as supplied, with the file name, and
`lensguard.json` records the file's digest with each threshold.

Review `sample`, `split`, and `candidates` before continuing. Running `init` again will not
replace this file or erase your changes.

### 3. Prepare and freeze the project

Check the inputs and create the project ledger:

```sh
lensguard prepare my-project
```

Before asking you to label anything, `prepare` checks that the images, metadata, references,
candidates, and any supplied scores are usable. On the first run it may download the selected
candidates' model weights so scoring will not be interrupted later.

It then creates `my-project/lensguard.db` and assigns the selected image pairs to two groups:

- **Calibration** — used later to learn a threshold for each candidate.
- **Held-out** — used once to test whether that threshold agrees with human verdicts.

The assignment follows `split` from `lensguard.yaml`. Images sharing the exact same prompt text
stay on the same side, so repeated examples cannot leak between calibration and held-out. This
can make the final counts differ slightly from the requested percentage.

The split is now frozen. `prepare` does **not** score the images or show candidate results, so
the next step remains blind. To change the corpus or split after this point, start a new project
folder rather than preparing this one again.

### 4. Label the images blind

Open the Studio's Label screen:

```sh
lensguard label my-project
```

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/label-studio.png" alt="Blind labelling in LensGuard Studio" width="760">
</p>

For each pair, the Studio shows the output image, its prompt, and its reference image. It
does not receive or display candidate scores. Judge each output using the same standard you
would use in your real workflow:

- **Accept** if you would allow the output image through.
- **Reject** if you would not. You can add a failure reason and an optional note.

Verdicts should not be balanced deliberately: each image is judged independently and
consistently, so that the measurement reflects the decisions made in practice.

Use the buttons or press `A` to accept and `R` to reject. Every verdict is saved immediately in
`lensguard.db`, so you can stop the server with `Ctrl-C` and resume later with the same command.
When every image has a verdict, the screen points you to `lensguard bake-off`.

### 5. Run the candidate bake-off

Once you have labelled every image, run the bake-off:

```sh
lensguard bake-off \
  --db my-project/lensguard.db \
  --out my-project/lensguard.json
```

This is the first time LensGuard computes candidate scores or reads supplied ones. It performs
the experiment in a fixed order:

1. Score every image with each candidate from `lensguard.yaml`, or read its supplied scores,
   and store the results in `lensguard.db`.
2. Use only the calibration split to find the candidate's best threshold.
3. Apply that fixed threshold once to the held-out split.
4. Print the results and freeze them in `lensguard.json`.

The results list every candidate in the order of `lensguard.yaml`, with its held-out
Youden's J and confidence interval, and name the candidates whose interval lies entirely
above zero. LensGuard ranks no candidate and selects no gate. After an interactive run, it
offers to open the saved Studio report.

Scores and completed results are cached. Running the same command again without changing the
inputs returns the stored result without evaluating the held-out split again. After that first
result, LensGuard refuses changed labels, scores, or candidates in the same project. Evaluate
new evidence in a new project with fresh held-out samples.

### 6. Read the report in Studio

Open the completed report:

```sh
lensguard studio my-project
```

Studio shows each candidate's held-out result and the evidence behind it.

Open **Provenance** for the source of the verdicts, the frozen split and the software versions.
The calculation rules are saved with each run in `lensguard.json` and summarised under
[Methodology](#methodology).

To download vector figures, install the optional renderer in the same Python environment
and restart Studio.

```sh
pip install "lensguard[figures]"
```

Choose **Export figure** beside a candidate. **Studio** follows the current theme.
**Publication** uses a white background and a 3.5-inch column width. Both styles support
PDF and SVG. Exports use the saved report and never run another evaluation.

In Studio, **Select a gate** lets you choose a candidate for operational reasons such as
runtime or compatibility. The candidate must have full coverage, a verified score direction
and a held-out J interval entirely above zero. Nothing is selected by default.

Confirm the choice to export `lensguard-gate.json` beside the original report. The export
records the selected candidate, its source run and the fitted rule. It never changes
`lensguard.json`, fits another threshold or replaces an existing export. When no interval
lies entirely above zero, no gate can be selected.

Choose **How to use a gate** for a Python example tailored to your selected scorer.

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/report-studio.png" alt="A completed LensGuard report in Studio" width="760">
</p>

Studio only reads the last bake-off stored in `lensguard.db`. Opening or refreshing it does not
score images, fit another threshold, or read the held-out split again. Stop the local server with
`Ctrl-C`; `lensguard.json` remains the frozen result.

## Use a gate

A gate selected in Studio is saved as `lensguard-gate.json`. It records the threshold,
direction, model snapshot, sample sizes, held-out J, confidence interval and derivation
date. New scores must come from the original scoring procedure and model snapshot.

```python
from lensguard import Gate

gate = Gate.load("lensguard-gate.json")

for image, scores in new_batch:  # scores produced by your own scoring pass
    if gate.check(scores) != "passed":
        route_to_human_review(image)
```

`Gate` does not load or run the model. It applies the frozen decision to the scores your
pipeline already computes. If the selected candidate has no score for an image, it returns
`"not_scored"` instead of pretending the image failed.

## Methodology

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/why-lensguard-branded.png" alt="Three design principles: blind labels, a frozen split and a single held-out read; local operation through SQLite, localhost, local metrics and Ollama; and a scope limited to evaluating image-to-image pairs, without training, hosting or Node." width="760">
</p>

LensGuard reports every candidate and selects none. A candidate can be selected as a gate
only when its held-out J interval lies entirely above zero. Choosing the candidate with the
highest held-out J tends to overstate its performance, because the same held-out images
both select and evaluate it. When the split is grouped, for example by photograph, the
intervals still count individual images. They may be too narrow if results within a group
are correlated.

<details>
<summary><strong>Safeguards in detail</strong></summary>

### Evidence

- **Labels collected in the Studio are blind.** People give verdicts without seeing candidate
  scores. Verdicts loaded from a CSV are marked as imported, because LensGuard
  cannot check how they were collected.
- **Prepare freezes the split before recording verdicts.** It groups images by prompt
  by default when prompts are available. A pre-scored import uses the supplied split.
  Prepare also records the digest of any supplied scores file, so those scores cannot
  change after labelling.
- **Held-out data is used once.** Thresholds are fitted only on calibration data; LensGuard
  does not re-fit them to rescue a disappointing result.
- **Uncertainty is reported.** Each held-out J carries a 95% interval, the continuity-corrected
  Wilson score square-and-add interval (Newcombe 1998, method 11). Related images can make
  intervals based on individual images too narrow.
- **Youden's J is reported instead of accuracy.** Accuracy is inflated when one verdict is much
  more common than the other.
- **Incomplete data stops evaluation.** A candidate that could not score every image, or a split without both
  verdicts, stops the bake-off before held-out data is read.

### Local by default

Everything runs on your machine: a SQLite ledger in the project folder and a Studio server
bound to `127.0.0.1`. There is no account, upload, or telemetry. Opening the report never
reruns the experiment. The metrics and Ollama judge run locally, so images never leave your
machine. No paid provider is required.

### Scope

LensGuard prepares output and reference image pairs with an optional prompt. It does not train models, generate images, or run as a
hosted service. The Studio is pre-built into the Python package, so users do not need Node.

</details>

## License

[MIT](https://github.com/nazmus-ashrafi/LensGuard/blob/main/LICENSE.txt).
