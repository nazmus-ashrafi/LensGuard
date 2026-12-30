<div align="center">

<h1><img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/web/public/favicon.svg" alt="LensGuard logo: an eye with a shield as iris and pupil" height="34" align="absmiddle"> LensGuard</h1>

**Validation of image-quality metrics and LLM judges against blind human verdicts**

[![CI](https://github.com/nazmus-ashrafi/LensGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/nazmus-ashrafi/LensGuard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/lensguard.svg)](https://pypi.org/project/lensguard/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25723585-blue.svg)](https://doi.org/10.5281/zenodo.25723585)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/nazmus-ashrafi/LensGuard/blob/main/LICENSE.txt)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

[Installation](#installation) · [First look](#first-look) · [Example project](https://github.com/nazmus-ashrafi/LensGuard/tree/main/examples/compressed-photographs) · [Choosing a path](#choosing-a-path) · [Step by step](#a-project-step-by-step) · [Report](#reading-the-report) · [Gate](#using-a-gate) · [Method](#method) · [Limitations](#limitations) · [Reference](#reference)

</div>

LensGuard measures how well each image-quality metric, or local LLM judge, agrees with blind human
judgements on images it has not seen, and screens out the ones that do not beat chance. It fits one
threshold per candidate on calibration images, applies each threshold once to held-out images, and
reports the held-out agreement with a 95% confidence interval. It runs on a single computer and
needs no account.

**Status:** version 0.1.1 is feature-complete. Maintenance is on a best-effort basis, and problems
can be reported as [issues](https://github.com/nazmus-ashrafi/LensGuard/issues).

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/report.png" alt="The LensGuard report for the packaged demo. A table lists the candidates clipi, dino and dinov2 with their held-out J, confidence interval, sensitivity and specificity. All three intervals lie above zero." width="800">
</p>
<p align="center"><em>The report of the packaged demo. Three metrics are compared with the verdicts of one
DreamBench++ rater on 44 held-out images.</em></p>

## Purpose

Image pipelines often accept or reject outputs with a metric such as CLIP, DINO or LPIPS and a
fixed threshold. A metric returns a score for every image, whether or not the score agrees with
human judgement, and a threshold appears more reliable than it is on the images it was fitted to.

LensGuard tests the agreement for one set of images and one acceptance criterion. Verdicts are given
blind, held-out images are evaluated once, and every candidate is reported with its uncertainty,
including candidates that do not agree with the verdicts better than chance. A candidate is any
metric or judge under evaluation. LensGuard ranks no candidates and chooses none, and it does not
train models or generate images.

Labelling projects need an output image and a reference image for every pair, as in compression,
restoration, image editing or subject-driven generation. Scores and verdicts of other tasks, such
as text-to-image generation, can be imported as a table.

## Installation

LensGuard requires Python 3.12 or later and is tested on Linux, macOS and Windows. `python3 --version`
shows the installed version. The following commands install LensGuard with its image metrics in a
virtual environment:

```sh
python3 -m venv lensguard-env          # on Windows: py -m venv lensguard-env
source lensguard-env/bin/activate      # on Windows: lensguard-env\Scripts\activate
pip install "lensguard[metrics]"
```

| Command | Purpose | Download |
| --- | --- | --- |
| `pip install "lensguard[metrics]"` | Projects with image pairs. Includes CLIP, SigLIP, DINO and LPIPS, through PyTorch | About 180 MB on macOS (Apple silicon only), 250 MB on Windows, 3.3 GB on Linux |
| `pip install lensguard` | The Studio, the demo and the evaluation of existing scores | About 60 to 80 MB |
| `pip install "lensguard[figures]"` | Adds the export of report charts as PDF and SVG | About 15 MB more |

On Linux, PyTorch includes the GPU libraries of NVIDIA. Without an NVIDIA GPU, the CPU version of PyTorch
can be installed first, which reduces the download to about 340 MB:

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Model weights are downloaded once, by the first `lensguard prepare`. Their sizes are listed under
[Built-in metrics](#reference). A GPU is used when one is available and is not required. A local LLM
judge needs [Ollama](https://ollama.com) with a vision model.

## First look

```sh
lensguard demo
```

This command opens a finished report in the browser. The demo contains 150 image pairs from
[DreamBench++](https://github.com/yuangpeng/dreambench_plus), the published scores of three metrics
and the ratings of one human rater. No model is needed. The image files (28 MB) are fetched once,
and the report also opens without them.

The [example project](https://github.com/nazmus-ashrafi/LensGuard/tree/main/examples/compressed-photographs) covers every step from the image files to a gate. It contains 80 image
pairs, human verdicts and a guide.

## Choosing a path

| Available data | Path |
| --- | --- |
| None yet | `lensguard demo`, or the [example project](https://github.com/nazmus-ashrafi/LensGuard/tree/main/examples/compressed-photographs) |
| Image pairs | `init`, `prepare`, `label`, `bake-off`, `studio`, as described in the next section |
| Image pairs and human verdicts | The same path without `label`, with a [verdicts file](#reference) |
| Image pairs and the scores of another metric | The same path, with a [scores file](#reference) for that metric |
| One table with scores and verdicts | `import`, `bake-off`, `studio`, see [Importing a table](#reference) |

`lensguard <command> --help` describes the options of each command.

## A project step by step

This section follows the [example project](https://github.com/nazmus-ashrafi/LensGuard/tree/main/examples/compressed-photographs). It asks which metrics recognise that a compressed
photograph can still be used in place of the original. The results below come from it.

```sh
git clone --depth 1 https://github.com/nazmus-ashrafi/LensGuard.git
cd LensGuard/examples/compressed-photographs
```

Each command works on the current folder. Another folder can be given as an argument, as in
`lensguard prepare my-project`.

### 1. Arrange the files

```text
compressed-photographs/
├── images/            output images, the images to be judged
│   ├── photo-01.jpg
│   └── ...
├── references/        reference images, from which the outputs were made
│   ├── photo-01.jpg
│   └── ...
├── metadata.csv
└── lensguard.yaml
```

```csv
filename,reference
photo-01.jpg,references/photo-01.jpg
photo-02.jpg,references/photo-02.jpg
```

Each row links one output image to its reference image. Several output images can share a reference
image. A third column, `prompt`, is needed only by candidates that compare an image with a text.

### 2. Write the configuration

```sh
lensguard init my-project
```

For a new project, `init` writes `my-project/lensguard.yaml`, which is then edited by hand. It uses the
name of the folder as the project name and lists the candidates `dino` and `lpips`, which need no
prompts. The example already has its configuration:

```yaml
project: Compressed photographs
images: ./images
metadata: ./metadata.csv
criterion: Accept the compressed copy if it could still be used in place of the original.

split: 0.7         # 70% calibration, 30% held-out

candidates:
  - dino
  - lpips
```

`criterion` states when an output image is acceptable. It is optional, appears above every pair while
the verdicts are given, and is saved with the result.

A local LLM judge is also optional and needs [Ollama](https://ollama.com). It is added to the list of
candidates, with a question and a description of each rating:

```yaml
  - name: ollama:qwen3.5:4b
    images: [reference, output]
    judge_prompt: Rate how well the output preserves the reference image.
    ratings:
      1: Severe visible damage.
      2: Clear damage that spoils the image.
      3: Visible damage, but the image is still usable.
      4: Slight damage that is hard to notice.
      5: No visible difference.
```

The [Reference](#reference) lists the rules under "Local LLM judge".

| Candidate | Question | Needs |
| --- | --- | --- |
| `clip` | Does the image match the prompt? | Prompt of at most 77 tokens |
| `siglip` | Does the image match the prompt? | Prompt of at most 64 tokens |
| `dino` | Does the image show the same subject as the reference image? | Reference image |
| `lpips` | How far is the image from the reference image in appearance? Lower is closer | Reference image |
| `ollama:<model>` | A question written for the project, rated from 1 to 5 | A local vision model |
| Any other name | The researcher's own metric | A scores file |

### 3. Check the files and freeze the split

```sh
lensguard prepare
```

`prepare` checks every file and setting, and then downloads missing model weights. If a candidate could
not score every image, it stops before anything is frozen. Once the weights are on the computer, the
example prints:

```text
  Scanned 80 images  ·  80 matched metadata

  Candidates available: dino, lpips

  Checking model weights and downloading missing files
    dino     facebook/dino-vits16@abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd
             done (2.9s)
    lpips    lpips/alex
             done (0.2s)

  🔒 Split frozen: 56 calibration / 24 held-out  (seed 42)
     Locked in the ledger before labelling — it cannot be reshaped later.

  Ledger → lensguard.db
  Next: lensguard label
```

Output images that share a reference image stay on one side of the split. Where no reference image
repeats, output images with the same prompt stay together. The setting `split.group_by` names
another column for this purpose. From this point on, a change to the images, the settings or the
split needs a new project folder.

### 4. Give the verdicts

```sh
lensguard label
```

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/label.jpg" alt="The Label screen. A photograph of a red panda is shown as the reference image beside a strongly compressed copy as the output image, with the acceptance criterion above and the buttons Accept and Reject below." width="720">
</p>

The Label screen opens in the browser and shows the image pairs in a random order. `A` accepts the
output image, `R` rejects it, and the arrow keys move between pairs. Every verdict is saved at once,
so labelling can stop and continue later. Verdicts can be corrected until scoring starts.

Every pair needs a verdict before the evaluation. For a smaller project, the setting `sample` limits
the number of pairs. It must be set before `prepare`. The 80 pairs of the example took one person six
minutes. The example also supplies verdicts, and its [guide](https://github.com/nazmus-ashrafi/LensGuard/blob/main/examples/compressed-photographs/README.md#running-the-example)
describes how the labelling is skipped.

### 5. Evaluate the candidates

```sh
lensguard bake-off
```

`bake-off` asks for confirmation, locks the verdicts and computes the scores. It then fits one
threshold per candidate on the calibration images and applies it once to the held-out images. With the
supplied verdicts, the result is:

```text
  Compressed photographs  ·  80 labelled  ·  56 calibration / 24 held-out

  Scores · Computed by LensGuard

  candidate       held-out J   95% CI            verdict
  ──────────────────────────────────────────────────────────────
  dino                 +0.62   (+0.18 – +0.85)   CI above 0
  lpips                +0.45   (+0.01 – +0.72)   CI above 0

  Held-out CI above 0: dino and lpips.
```

The result is saved as `lensguard.json` and is never overwritten. Running the command again shows
the stored result without a second evaluation.

### 6. Open the report

```sh
lensguard studio
```

The Studio shows the saved result. It cannot start a new evaluation.

## Reading the report

Youden's J is sensitivity + specificity − 1. Sensitivity is the share of accepted images that pass
the threshold, and specificity is the share of rejected images that it blocks. J is 1 when the
threshold reproduces every verdict and 0 when it is no better than chance. Accuracy is not reported,
because it can be high for a useless threshold when most verdicts are the same.

| Studio | Terminal | Meaning |
| --- | --- | --- |
| Beats chance | `CI above 0` | The whole interval lies above zero |
| Inconclusive | `CI includes 0` | The interval includes zero, so the data do not settle the question |
| Below chance | `CI below 0` | The whole interval lies below zero |

Candidates appear in the order of the configuration, not in the order of their results. For each
candidate, the report also shows the score distribution, the ROC curve and the agreement with the
verdicts, with links to the images behind each count. **Provenance** states the acceptance criterion and
where the verdicts, the split and the scores came from. **Export figure** saves a chart as PDF or SVG.

In Provenance, the code after `@` names the exact version behind the scores, as in
`qwen3.5:4b @7f3251f`. Two versions of one model can have the same name and give different scores.
The code comes from Hugging Face for CLIP, SigLIP and DINO, from Ollama for a local judge, and from
the content of the file for supplied scores. Only its first seven characters are shown there.
`lensguard.json` contains the complete code.

## Using a gate

A gate applies one frozen threshold to new images. **Select a gate** in the report offers every
candidate whose interval lies entirely above zero. Nothing is selected in advance. The choice is
saved as `lensguard-gate.json` and leaves the evaluation unchanged. The example contains four further
image pairs in `new/`, to which this script applies the gate:

```python
from pathlib import Path

from lensguard import Gate
from lensguard.candidates import registry
from lensguard.candidates.images import open_image

gate = Gate.load("lensguard-gate.json")
metric = registry.get(gate.candidate)
assert metric.model_snapshot == gate.model_snapshot

for path in sorted(Path("new/images").iterdir()):
    reference = Path("new/references") / path.name
    score = metric.score(open_image(path), reference=open_image(reference))
    print(path.name, f"{score:.3f}", gate.check({gate.candidate: score}))
```

With the supplied verdicts and `dino` as the gate, it prints:

```text
new-1.jpg 0.987 passed
new-2.jpg 0.958 passed
new-3.jpg 0.852 failed
new-4.jpg 0.986 passed
```

`Gate` runs no model. `check` compares a score with the threshold and returns `"passed"`,
`"failed"`, or `"not_scored"` when the dictionary has no score for the selected candidate. The script
opens the images and computes the scores with the same functions as the evaluation. For `clip` and
`siglip`, `metric.score` also needs the text of the image, as in `prompt="A cup of coffee"`. Scores of
any other metric must come from the same model version and procedure as the evaluated ones. The gate
also holds the threshold, the held-out J with its interval, and the sample sizes, for example as
`gate.threshold`.

## Method

<p align="center">
  <img src="https://raw.githubusercontent.com/nazmus-ashrafi/LensGuard/main/assets/workflow.svg" alt="Image pairs enter a frozen split. Calibration images fit one threshold per candidate. Each threshold is tested once on held-out images. The report lists the held-out J and interval of every candidate. A gate is an optional choice of the researcher." width="800">
</p>

- **Threshold.** Each candidate receives the threshold with the highest J on the calibration images.
- **Interval.** The 95% interval of the held-out J is the Wilson score square-and-add interval with
  continuity correction (Newcombe 1998, method 11).
- **Complete data.** Every candidate must score every image, and both sides of the split need
  accepted and rejected images. Otherwise the run stops before held-out images are evaluated.
- **Frozen inputs.** `prepare` records a SHA-256 digest of every file, the model versions and the
  settings. A project whose files have changed is refused. After the evaluation, the project accepts
  no new verdicts, scores or candidates.
- **Record.** `lensguard.json` holds the criterion, thresholds, results, scores, verdicts, model
  versions, library versions and split. Two results with equal codes in `corpus.split_sha256` used the same
  images.
- **Local operation.** The Studio runs on `127.0.0.1`, and the project is one folder with a SQLite
  file. Images are not uploaded.

## Limitations

- **Sample size.** The interval depends on the numbers of accepted and rejected held-out images.
  With few of either, even a high J is inconclusive.
- **One verdict per image.** Agreement between several annotators is not measured.
- **One fixed split.** There is no cross-validation, and another split could give another result.
- **Related images.** Intervals count individual images. They can be too narrow when images are
  related, even if related images stay on one side of the split.
- **Choice of a candidate.** The highest held-out J tends to overstate the performance of the
  candidate that has it, because the same images select and evaluate that candidate.
- **Imported data.** LensGuard cannot verify that imported verdicts were given blind, how an
  imported split was drawn, or how supplied scores were computed.
- **Repeated evaluation.** The single use of held-out images is enforced within one project folder.
  The same images in a new folder count as a new project. Copies of an image are recognised only
  when the files are identical.
- **Validity.** A result applies to the evaluated images, acceptance criterion and model versions.

## Reference

<details>
<summary><strong>Settings in <code>lensguard.yaml</code></strong></summary>

| Setting | Meaning | Default |
| --- | --- | --- |
| `project` | Name shown in the Studio and in the result. `init` enters the name of the folder | `corpus` |
| `images` | Folder of output images: PNG, JPEG, WebP or BMP, including subfolders | Required |
| `metadata` | CSV that links output images, reference images and prompts | Required by `prepare` |
| `criterion` | Acceptance criterion, shown on the Label screen and saved with the result | None |
| `verdicts` | CSV of existing human verdicts | None |
| `sample` | Largest number of image pairs, drawn at random and spread evenly over the groups | All pairs |
| `split` | Calibration share, or a block such as `{heldout_fraction: 0.3, seed: 42, group_by: scene}`, where `scene` is a column of the metadata | `0.7`, seed 42 |
| `candidates` | List of names, or blocks with the settings below | Required by `prepare` |

| Candidate setting | Meaning |
| --- | --- |
| `name` | A built-in metric, `ollama:<model>`, or a new name for supplied scores |
| `scores` | CSV of supplied scores |
| `higher_is_better` | `true` or `false`, for supplied and imported scores |
| `images`, `judge_prompt`, `ratings` | Images, question and rating scale for a local LLM judge |
| `measures`, `misses` | Optional notes for the report: what the candidate measures and what it is blind to |

</details>

<details>
<summary><strong>Built-in metrics</strong></summary>

| Candidate | Model | Score | Weights |
| --- | --- | --- | --- |
| `clip` | `openai/clip-vit-base-patch32` | Cosine similarity of the image and prompt embeddings | 610 MB |
| `siglip` | `google/siglip-base-patch16-224` | Cosine similarity of the image and prompt embeddings | 820 MB |
| `dino` | `facebook/dino-vits16` | Cosine similarity of the class-token embeddings of both images | 90 MB |
| `lpips` | LPIPS 0.1 with AlexNet | Perceptual distance between both images | 240 MB |

The model revisions are fixed in LensGuard and recorded in every result. The prompt limits include
the start and end marks that each model adds. DINO and LPIPS resize both images to a square, of 224
and 512 pixels. For a pair with different aspect ratios, this is part of the measured difference.

</details>

<details>
<summary><strong>Metadata file</strong></summary>

`metadata.csv` has one row for every output image.

- `filename` is the name of the output image. Names must differ in more than their
  extension.
- `reference` is the path of the reference image, relative to the project folder.
- `prompt` is optional. Prompts are refused when they exceed the limit of a listed candidate, and
  never shortened.
- Further columns are kept with the images and can serve as `split.group_by`.

When `prepare` finds unusable images or prompts, it writes the full list to `image-problems.txt`.

</details>

<details>
<summary><strong>Verdicts file</strong></summary>

Existing human verdicts replace the Label screen.

```yaml
verdicts: ./verdicts.csv
```

```csv
filename,verdict
photo-01.jpg,reject
photo-02.jpg,accept
```

The file has exactly these two columns and lists every output image once. LensGuard draws a new
split, locks the verdicts and records them as imported. Data with a prescribed split are imported as
a table instead.

</details>

<details>
<summary><strong>Scores file</strong></summary>

A metric that LensGuard does not compute takes part through a file of its scores.

```yaml
candidates:
  - dino
  - name: mymetric
    scores: ./mymetric.csv
    higher_is_better: true
```

```csv
filename,score
photo-01.jpg,0.47
photo-02.jpg,0.82
```

The file has exactly these two columns and one finite number for every image in use. The direction
has no default. `prepare` freezes the file, and `bake-off` reads it. The report marks these scores as
supplied, because LensGuard cannot recompute them. They exist while verdicts are given, so LensGuard
cannot verify that they were not seen.

</details>

<details>
<summary><strong>Local LLM judge</strong></summary>

A vision model in [Ollama](https://ollama.com) can take part as a candidate. The name and tag must
match the output of `ollama list`. [Step 2](#2-write-the-configuration) shows an example.

- `images` is `[reference, output]` or `[output]`.
- `judge_prompt` should be short and specific. `{{prompt}}` inserts the prompt of each image.
- `ratings` describes each number of the fixed scale from 1 (worst) to 5 (best). `prepare` refuses a
  missing number and any number outside the scale. A scale written in `judge_prompt` is not checked.
  A description that contains a colon needs quotation marks.
- LensGuard joins the order of the images, the question, the scale and the form of the answer into
  one text. **Provenance** in the Studio shows this text, and `lensguard.json` contains it.
- The score is (rating − 1) / 4. Any answer other than a whole number from 1 to 5 stops the run.
- Each rating is saved as soon as it is given. A stopped run continues with the remaining images.
- Model version, Ollama version and settings are frozen by `prepare` and saved in `lensguard.json`.
  The model version is the model digest, a code that Ollama computes from the model. `ollama list`
  shows its first characters as the ID.
- The same settings can produce different ratings. Support for images does not show how well a model
  compares two of them.

</details>

<details>
<summary><strong>Importing a table</strong></summary>

`lensguard import` reads a CSV in a new project folder, in place of `init`, `prepare` and `label`. Two
rows of such a table:

```csv
sample_id,image,reference,split,verdict,dino_score,dino_score_snapshot
cat-1,images/cat-1.jpg,references/cat.jpg,calibration,reject,0.47,DINO ViT-S/16
mug-2,images/mug-2.jpg,references/mug.jpg,heldout,accept,0.82,DINO ViT-S/16
```

```sh
lensguard import my-table/corpus.csv --source "Lab A"
lensguard bake-off my-table
```

| Column | Content |
| --- | --- |
| `sample_id` | A unique name |
| `image` | Path of an existing output image, relative to the table |
| `split` | `calibration` or `heldout` |
| `verdict` | `accept` or `reject` |
| `<metric>_score` | One number for every image. Each such column is a candidate |
| `<metric>_score_snapshot` | Model version or method, the same in every row |
| `<metric>_score_source` | Origin of the scores, the same in every row |
| `reference`, `prompt` | Optional |

`--source` names one origin for the scores of all metrics. It is left out when the table has a
`<metric>_score_source` column for every metric.

Higher scores count as better. For a distance, a `lensguard.yaml` beside the table states the
direction:

```yaml
images: ./images
candidates:
  - name: mydistance
    higher_is_better: false
```

</details>

Internal settings, such as the computing device and the model versions, can be changed through
environment variables. They are listed in [`.env.example`](https://github.com/nazmus-ashrafi/LensGuard/blob/main/.env.example).

## Development

The Studio is a React application that is built into the Python package. Building it needs Node.js
and [pnpm](https://pnpm.io). The Python environment is managed with [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/nazmus-ashrafi/LensGuard.git
cd LensGuard
(cd web && pnpm install && pnpm build)
uv sync --extra metrics

uv run pytest -m "not integration"     # no network and no model files
uv run pytest -m integration           # needs the metrics extra and downloads model weights
(cd web && pnpm test)
```

`uv sync` installs the exact package versions recorded in
[`uv.lock`](https://github.com/nazmus-ashrafi/LensGuard/blob/main/uv.lock), including PyTorch 2.13.0.
This set serves to repeat a result. Newer versions or another computing device can change the last
digits of a score. For scores computed by LensGuard, `lensguard.json` records both.

[AGENTS.md](https://github.com/nazmus-ashrafi/LensGuard/blob/main/AGENTS.md) contains the rules for contributions.

## Citation

```bibtex
@software{lensguard,
  author  = {Ashrafi, Nazmus},
  title   = {LensGuard},
  version = {0.1.1},
  year    = {2026},
  doi     = {10.5281/zenodo.25723585},
  url     = {https://github.com/nazmus-ashrafi/LensGuard}
}
```

## License

LensGuard is released under the [MIT License](https://github.com/nazmus-ashrafi/LensGuard/blob/main/LICENSE.txt). The demo contains data from DreamBench++
(Peng et al., 2024) under the Apache License 2.0, as described in its [notice](https://github.com/nazmus-ashrafi/LensGuard/blob/main/lensguard/demo/NOTICE).
The calibration weights of LPIPS (Zhang et al., 2018) are included under the BSD 2-Clause License, as
described in their [notice](https://github.com/nazmus-ashrafi/LensGuard/blob/main/lensguard/candidates/lpips_weights/NOTICE).
The photographs of the example project come from Wikimedia Commons under CC0 1.0, as listed in its
[sources](https://github.com/nazmus-ashrafi/LensGuard/blob/main/examples/compressed-photographs/sources.csv).
