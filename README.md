<div align="center">

<h1><img src="web/public/favicon.svg" alt="LensGuard shield and lens logo" width="42" align="absmiddle"> LensGuard</h1>

**Your image-quality metric is probably lying to you. This finds out.**

LensGuard tells you which image-quality metric — or LLM judge — can actually stand in
for human judgement **on your own data**. And it tells you when none of them can.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

[Demo](#demo) · [Quick start](#quick-start) · [The problem](#the-problem) · [Why trust LensGuard](#why-trust-lensguard)

</div>

> **Pre-release.** Everything below runs end to end today, from source. Coming to PyPI, where
> `pip install lensguard && lensguard demo` is the ten-second onboarding.

---

## Demo

See LensGuard first: a real report on a pre-scored demo corpus, derived live with no models, no
account, no config:

```sh
git clone https://github.com/nazmus-ashrafi/LensGuard && cd LensGuard
uv sync && (cd web && pnpm install && pnpm build)
uv run lensguard demo                        # derives live from shipped scores, opens the Studio
```

<p align="center">
  <!-- <img src="assets/demo-studio.png" alt="The LensGuard demo report" width="760"> -->
  <em>📸 <strong>Demo screenshot placeholder</strong> — add during the final image pass.</em>
</p>

## Quick start

LensGuard takes one local project through six stages:

1. **Raw images and metadata** — organize generated images, their prompts, and source images.
2. **`lensguard init`** — add `lensguard.yaml` to the project folder.
3. **`lensguard prepare`** — create `lensguard.db` and freeze the split.
4. **`lensguard label`** — add blind human verdicts to the ledger.
5. **`lensguard bake-off`** — score, validate once, and freeze `lensguard.json`.
6. **`lensguard studio`** — read the stored report.

### 1. Organize raw images and metadata

LensGuard evaluates image-to-image pairs: each generated image, the prompt that requested it,
and the source image it started from. Use this layout:

```text
my-project/
├── images/                  # generated/output images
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

Generated filenames must be unique, and reference paths are relative to the project folder.
Browse the repository's [`examples/img2img-project`](examples/img2img-project/) template for
the same structure as one complete image-to-image pair. Copy its structure, then replace the
example pair with your own data.

Start with about **150 pairs** across varied prompts and source images to learn whether a
candidate works at all. Use about **250 pairs** when comparing closely performing candidates.
Each CSV row connects one generated image to the one prompt and reference image used to create
it. You can reuse the same reference image in several rows when you generate different outputs
from it—for example, with different prompts. Across the full dataset, varied prompts and
references provide stronger evidence than many near-identical examples. Use realistic outputs,
but make sure they include both successes and failures: LensGuard cannot learn a useful boundary
when nearly every human verdict is the same.

### 2. Initialize the project

Add LensGuard's project configuration to the folder:

```sh
uv run lensguard init --example my-project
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
| `clip` | Whether the generated image matches the prompt | Prompt |
| `siglip` | Prompt matching with a stronger image–text model | Prompt |
| `dino` | Whether the generated image still contains the same subject | Reference image |
| `lpips` | How perceptually different the generated image is | Reference image |
| `ollama:<model>` | Prompt matching judged by a local vision model | Prompt + local Ollama |

For a source checkout, install these local metrics once with `uv sync --extra metrics`.
To use the free local judge, start Ollama, pull a vision model such as `llava`, and add
`ollama:llava` to the list. It needs no additional Python package.

Review `sample`, `split`, and `candidates` before continuing. Running `init` again will not
replace this file or erase your changes.

### 3. Prepare and freeze the project

Check the inputs and create the project ledger:

```sh
uv run lensguard prepare my-project
```

Before asking you to label anything, `prepare` checks that the images, metadata, references,
and candidates are usable. On the first run it may download the selected candidates' model
weights so scoring will not be interrupted later.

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
uv run lensguard label my-project
```

<p align="center">
  <!-- <img src="assets/label-studio.png" alt="Blind labelling in LensGuard Studio" width="760"> -->
  <em>📸 <strong>Label screenshot placeholder</strong> — add during the final image pass.</em>
</p>

For each pair, the Studio shows the generated image, its prompt, and its reference image. It
does not receive or display candidate scores. Judge each output using the same standard you
would use in your real workflow:

- **Accept** if you would allow the generated image through.
- **Reject** if you would not. You can add a failure reason and an optional note.

Do not try to balance the verdicts—judge each image independently and consistently. The goal is
to measure how candidates agree with your real decisions, not to manufacture an even dataset.

Use the buttons or press `A` to accept and `R` to reject. Every verdict is saved immediately in
`lensguard.db`, so you can stop the server with `Ctrl-C` and resume later with the same command.
When every image has a verdict, the screen points you to `lensguard bake-off`.

### 5. Run the candidate bake-off

Once you have labelled every image, run the bake-off:

```sh
uv run lensguard bake-off \
  --db my-project/lensguard.db \
  --out my-project/lensguard.json
```

This is the first time LensGuard computes candidate scores. It performs the experiment in a
fixed order:

1. Score every image with each candidate from `lensguard.yaml` and store the results in
   `lensguard.db`.
2. Use only the calibration split to find the candidate's best threshold.
3. Apply that fixed threshold once to the held-out split.
4. Print the leaderboard and freeze the complete result in `lensguard.json`.

The leaderboard reports held-out Youden's J and its uncertainty. A candidate that lacks enough
evidence is shown with its reason, and LensGuard reports when none beat chance—that is a valid
finding, not a failed run.

<p align="center">
  <img src="assets/bakeoff-outcomes.png" alt="Decision diagram for interpreting skipped, no-better-than-chance, indistinguishable, and clear-candidate bake-off results" width="760">
</p>

Scores and completed results are cached. Running the same command again without changing the
inputs returns the stored result without reading the held-out split again. Do not change labels
or force another run to rescue an unfavourable result; evaluate new evidence in a new project.

### 6. Read the report in Studio

Open the completed report:

```sh
uv run lensguard studio my-project
```

Studio shows the leaderboard, the final decision, and the evidence behind each candidate. A
clear candidate includes the threshold LensGuard validated. If no candidate works—or several
cannot be separated—the report says so instead of forcing a winner.

<p align="center">
  <!-- <img src="assets/report-studio.png" alt="A completed LensGuard report in Studio" width="760"> -->
  <em>📸 <strong>Report screenshot placeholder</strong> — add during the final image pass.</em>
</p>

Studio only reads the last bake-off stored in `lensguard.db`. Opening or refreshing it does not
score images, fit another threshold, or read the held-out split again. Stop the local server with
`Ctrl-C`; `lensguard.json` remains the frozen result for your pipeline.

## The problem

Image-quality metrics always produce confident-looking scores, but those scores may not agree
with what people consider acceptable. A threshold copied from another project can quietly pass
bad images or reject good ones. LensGuard tests each candidate against human decisions made on
your own data and tells you when none of them are reliable enough.

## Why trust LensGuard

- People label images without seeing candidate scores.
- The calibration and held-out groups are fixed before labelling.
- Thresholds are learned only from calibration data and checked once on held-out data.
- Candidates that cannot be separated are treated as equal, not given a false ranking.
- If no candidate works, LensGuard reports that result instead of forcing a winner.

Everything runs locally. Your images stay on your machine, and opening the report never reruns
the experiment.

## License

[MIT](LICENSE).
