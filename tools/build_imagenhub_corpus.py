"""Assemble the ImagenHub text-guided-editing corpus into data/imagenhub-edit/.

Run from the repo root. Idempotent — files already downloaded are left alone, so an
interrupted run resumes. Afterwards, `tools/synthesise_prompts.py` corrects the six
negated captions; see that file and data/imagenhub-edit/PROVENANCE.md for why.


source images + instructions  ← HF ImagenHub/Text_Guided_Image_Editing (CC-BY-4.0)
generated images              ← ChromAIca museum, per model (no licence — local use only)

One generation per source, models round-robin, so every row is an independent unit.
"""
from __future__ import annotations

import csv
import json
import pathlib
import urllib.request
from collections import Counter

import argparse

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--out", default="data/imagenhub-edit")
_ap.add_argument("--models", default="MagicBrush,InstructPix2Pix,UltraEdit")
_ap.add_argument("--limit", type=int, default=0, help="0 = all 179")
_args = _ap.parse_args()

ROOT = pathlib.Path(_args.out)
MODELS = [m.strip() for m in _args.models.split(",")]
MUSEUM = "https://raw.githubusercontent.com/ChromAIca/ChromAIca.github.io/main/Museum/ImagenHub_Text-Guided_IE"

def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "lensguard-corpus-build"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dest.write_bytes(r.read())

# 1. every row of the filtered split (179), in order
rows = []
for offset in range(0, 179, 100):
    u = ("https://datasets-server.huggingface.co/rows?dataset=ImagenHub%2FText_Guided_Image_Editing"
         f"&config=default&split=filtered&offset={offset}&length=100")
    rows += [r["row"] for r in json.load(urllib.request.urlopen(u))["rows"]]
if _args.limit:
    rows = rows[: _args.limit]
print(f"{len(rows)} rows from the filtered split", flush=True)

for sub in ("images", "refs"):
    (ROOT / sub).mkdir(parents=True, exist_ok=True)

out = []
for i, row in enumerate(rows):
    uid = f"sample_{row['img_id']}_{row['turn_index']}"
    model = MODELS[i % len(MODELS)]
    gen = ROOT / "images" / f"{uid}.jpg"
    ref = ROOT / "refs" / f"{uid}.jpg"
    try:
        if not gen.exists():
            fetch(f"{MUSEUM}/{model}/{uid}.jpg", gen)
        if not ref.exists():
            fetch(row["source_img"]["src"], ref)
    except Exception as exc:
        print(f"  skip {uid} ({model}): {exc}", flush=True)
        gen.unlink(missing_ok=True)
        ref.unlink(missing_ok=True)
        continue
    out.append({
        "filename": f"{uid}.jpg",
        # 🔴 The TARGET CAPTION, not the instruction. clip/siglip score image-vs-text, so
        # the text has to describe the image we want; "change the frisbee into a ball" is
        # not a description of anything and would make both metrics meaningless.
        "prompt": row["target_global_caption"],
        "reference": f"refs/{uid}.jpg",
        "model": model,
        "instruction": row["instruction"],
        "source_caption": row["source_global_caption"],
    })
    if (i + 1) % 40 == 0:
        print(f"  {i+1}/{len(rows)}", flush=True)

with (ROOT / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
print(f"\nwrote {len(out)} rows -> {ROOT/'metadata.csv'}")
print("per model:", dict(Counter(r["model"] for r in out)))
