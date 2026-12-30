# Example project: compressed photographs

This project asks which metrics recognise that a compressed photograph can still be used in place of
the original. It contains 80 photographs, each with a JPEG copy of lower quality, and covers every
step from the image files to a gate. It needs LensGuard 0.1.1 or later.

| File | Content |
| --- | --- |
| `images/` | 80 compressed copies, the images to be judged |
| `references/` | The 80 originals |
| `metadata.csv` | Links each copy to its original |
| `lensguard.yaml` | The settings, including the acceptance criterion |
| `verdicts.csv` | Verdicts of one person, given blind in the Label screen |
| `new/` | Four further pairs, for the gate |
| `sources.csv` | Author, licence and address of every photograph |

## Running the example

```sh
git clone --depth 1 https://github.com/nazmus-ashrafi/LensGuard.git
cd LensGuard/examples/compressed-photographs

pip install "lensguard[metrics]"
lensguard prepare       # checks the files and freezes the split
lensguard label         # opens the 80 pairs in the browser
lensguard bake-off      # computes the scores and evaluates each metric once
lensguard studio        # opens the report
```

The first `prepare` downloads about 330 MB of model weights for DINO and LPIPS. A GPU is not needed.

**With the supplied verdicts.** The labelling can be skipped. Before `prepare`, the `#` in front of
`verdicts: ./verdicts.csv` in `lensguard.yaml` is removed, and `lensguard label` is left out.

**With new verdicts.** The Label screen shows the acceptance criterion above each pair: *Accept the
compressed copy if it could still be used in place of the original.* `A` accepts and `R` rejects. All
80 pairs need a verdict. The person who gave the supplied verdicts took six minutes.

LensGuard writes its files into the project folder and evaluates the held-out images only once. A
second run therefore starts from a fresh copy of the folder.

## Result with the supplied verdicts

```text
  Compressed photographs  ·  80 labelled  ·  56 calibration / 24 held-out

  Scores · Computed by LensGuard

  candidate       held-out J   95% CI            verdict
  ──────────────────────────────────────────────────────────────
  dino                 +0.62   (+0.18 – +0.85)   CI above 0
  lpips                +0.45   (+0.01 – +0.72)   CI above 0

  Held-out CI above 0: dino and lpips.
```

Both metrics agree with the verdicts better than chance. The intervals are wide, because only 24 images
are held out, and they overlap, so the result does not show that one metric is better than the other.
It applies to these photographs, this criterion and the verdicts of one person. New verdicts give
another result.

## Using a gate on new photographs

**Select a gate** in the report saves the chosen metric and its threshold as `lensguard-gate.json`. The
following script applies the gate to the four pairs in `new/`:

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

With `lpips`, the same three photographs pass. `new-3.jpg` is the most strongly compressed of the four.

## Photographs and licence

All photographs come from Wikimedia Commons and are released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). They were reduced to 768 pixels on the
longer side. The copies were saved as JPEG at a quality between 3 and 40, drawn at random.
