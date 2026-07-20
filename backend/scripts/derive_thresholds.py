"""Derive the gate's thresholds from blind human labels, validate once, freeze.

    uv run python scripts/derive_thresholds.py --dry-run
    uv run python scripts/derive_thresholds.py

Thresholds are the product logic. A number nobody can trace back to a judgement is just a
constant in a config file, so this script exists to make the provenance explicit and the
result frozen. The arithmetic lives in `app/evaluation/derivation.py`; this is the shell
that fetches rows, prints, and writes the artifact.

## The method

1. Read the **CALIBRATION** split: human ACCEPT/REJECT joined to machine scores.
2. Per gated metric, choose the threshold maximising **Youden's J**.
3. Only then read the **HELDOUT** split, and evaluate the combined gate on it **once**.
4. Write a versioned artifact holding everything the calibration tab needs to show its work
   — the full sweep, every per-sample score, the intervals, and the disagreements.

## The rules this file enforces in code rather than in good intentions

**HELDOUT is not read until the thresholds are fixed.** `derive()` is handed calibration
rows only, and the held-out fetch happens afterwards. The ordering *is* the guarantee.

**The artifact is written once.** A second run refuses unless `--force`. Re-deriving until
the held-out numbers look good is exactly the self-deception the split exists to prevent,
so making it inconvenient is the point. A poor validation is reported, not re-fitted.

## A limitation recorded here because it belongs in the record

Blind labelling produced 16 accepts against 81 rejects, leaving **5 accepts** in the
held-out split — far too few to estimate sensitivity precisely, as each one moves it 20
points. Every proportion carries a Wilson 95% interval so that uncertainty is visible
rather than implied. We are not re-splitting to fix it: the split was frozen before
labelling precisely so it could not be reshaped once the outcomes were known.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from app.config import settings
from app.data import calibration
from app.evaluation import derivation, gate
from app.storage.gcs import GCSClient

ARTIFACT_VERSION = "v1"
ARTIFACT_BLOB = f"calibration/{ARTIFACT_VERSION}/thresholds.json"


def _fmt(rate: dict) -> str:
    if rate["estimate"] is None:
        return "n/a (no samples)"
    return (
        f"{rate['estimate']:.1%} "
        f"(95% CI {rate['ci_low']:.0%}-{rate['ci_high']:.0%}, "
        f"{rate['successes']}/{rate['n']})"
    )


def _counts(rows: list[dict]) -> tuple[int, int]:
    accepts = sum(r["verdict"] == "ACCEPT" for r in rows)
    return accepts, len(rows) - accepts


def main() -> None:
    ap = argparse.ArgumentParser(description="Derive gate thresholds from blind labels.")
    ap.add_argument("--dry-run", action="store_true",
                    help="derive, validate and print; write NOTHING to GCS")
    ap.add_argument("--force", action="store_true",
                    help="overwrite the frozen artifact (think hard first)")
    args = ap.parse_args()

    gcs = GCSClient()
    if not args.dry_run and not args.force:
        if ARTIFACT_BLOB in gcs.list_prefix(f"calibration/{ARTIFACT_VERSION}/"):
            raise SystemExit(
                f"REFUSING: {ARTIFACT_BLOB} already exists — the thresholds are frozen.\n"
                f"Re-deriving after seeing a held-out result is the exact failure the split "
                f"exists to prevent. If the CORPUS genuinely changed (not the outcome), pass "
                f"--force and say why in the commit message."
            )

    # --- 1. derive, on CALIBRATION only -------------------------------------------------
    calibration_rows = calibration.fetch_for_derivation("CALIBRATION")
    if not calibration_rows:
        raise SystemExit("no labelled CALIBRATION rows — nothing to derive from")
    thresholds, detail = derivation.derive(calibration_rows)

    acc, rej = _counts(calibration_rows)
    print(f"corpus: {len(calibration_rows)} calibration samples ({acc} accept / {rej} reject)\n")
    for metric in gate.GATED_METRICS:
        chosen = detail[metric]["chosen"]
        print(f"  {metric:5} threshold={chosen['threshold']:.4f}  J={chosen['youden_j']:.3f}  "
              f"sens={chosen['sensitivity']:.2f} spec={chosen['specificity']:.2f}")

    calibration_result = derivation.evaluate_split(calibration_rows, thresholds)
    print("\ncombined gate on CALIBRATION (the data it was fitted to — not evidence):")
    print(f"  agreement   {_fmt(calibration_result['agreement'])}")
    print(f"  sensitivity {_fmt(calibration_result['sensitivity'])}")
    print(f"  specificity {_fmt(calibration_result['specificity'])}")

    # --- 2. validate, ONCE, on HELDOUT --------------------------------------------------
    # Read only now. Nothing above this line has seen a held-out row.
    heldout_rows = calibration.fetch_for_derivation("HELDOUT")
    heldout_result = derivation.evaluate_split(heldout_rows, thresholds)
    h_acc, h_rej = _counts(heldout_rows)
    print(f"\nHELD-OUT VALIDATION (n={heldout_result['n']}: {h_acc} accept / {h_rej} reject, "
          f"evaluated once):")
    print(f"  agreement   {_fmt(heldout_result['agreement'])}")
    print(f"  sensitivity {_fmt(heldout_result['sensitivity'])}")
    print(f"  specificity {_fmt(heldout_result['specificity'])}")
    print(f"  false accepts (gate passed, human rejected): {len(heldout_result['false_accepts'])}")
    print(f"  false rejects (gate failed, human accepted): {len(heldout_result['false_rejects'])}")

    # --- 3. the promotion decision ------------------------------------------------------
    # Recorded in the artifact, not just in a chat log or a commit message: the engineering
    # call made from these numbers is as much a part of the provenance as the numbers.
    heldout_j = heldout_result["youden_j"]
    promoted = heldout_j is not None and heldout_j > 0
    print(f"\nheld-out Youden's J = {heldout_j:+.3f}  "
          f"(majority baseline agreement {heldout_result['majority_baseline_agreement']:.1%})")
    print(f"PROMOTION: {'gate promoted' if promoted else 'GATE NOT PROMOTED'}")

    artifact = {
        "version": ARTIFACT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": settings.base_model,
        "promoted": promoted,
        "promotion_rule": "The gate is enforced only if its held-out Youden's J exceeds 0. "
                          "J <= 0 means the rule does not discriminate on unseen data, and "
                          "a gate that cannot separate the classes must not decide anything.",
        "decision": (
            "NOT PROMOTED. Scores are computed and displayed on every generation, and the "
            "derived thresholds are shown for reference, but no PASS/FAIL verdict is claimed "
            "and no asset is blocked. Held-out J was <= 0, so enforcing this gate would be "
            "statistical theatre: a verdict presented with authority it has not earned. The "
            "thresholds were NOT re-tuned to rescue the result — re-fitting after seeing the "
            "held-out split is the failure the split exists to prevent."
        ) if not promoted else "PROMOTED: held-out discrimination demonstrated.",
        "criterion": "Youden's J (sensitivity + specificity - 1), maximised on the "
                     "CALIBRATION split; ties broken toward the higher threshold",
        "gated_metrics": list(gate.GATED_METRICS),
        "reported_metrics": list(gate.REPORTED_METRICS),
        "lpips_note": "Computed and displayed, never gated: LPIPS measures distance to a "
                      "source image, which does not exist in from-scratch generation.",
        "thresholds": thresholds,
        "per_metric": detail,
        "calibration": calibration_result,
        "heldout": heldout_result,
        "limitations": [
            f"Blind labelling produced {acc} accepts in CALIBRATION and {h_acc} in HELDOUT. "
            f"Sensitivity is estimated from very few positives; the Wilson intervals are "
            f"wide and are reported alongside every proportion.",
            "The split was frozen at registration, before any labelling, and was not "
            "re-balanced once the class imbalance became visible.",
            "Thresholds were derived once, and the held-out split evaluated once, after "
            "the thresholds were fixed.",
            "Held-out score distributions differed from calibration (held-out 'hard' samples "
            "averaged DINO 0.768 against calibration's 0.683), so the two splits were not "
            "as exchangeable as a stratified draw intends. At 10 samples per stratum that is "
            "within the range of chance, and it is a limitation of corpus size, not evidence "
            "the metric is unusable.",
            "The held-out interval is wide (agreement 24%-58%). The honest reading is 'not "
            "validated', not 'proven broken'.",
        ],
    }

    if args.dry_run:
        print("\nDRY RUN — nothing written.")
        return

    uri = gcs.upload_bytes(
        json.dumps(artifact, indent=2).encode(), ARTIFACT_BLOB, "application/json"
    )
    print(f"\nfrozen: {uri}")
    print("\nadd to config.py:")
    for metric in gate.GATED_METRICS:
        print(f"    {metric}_threshold: float = {thresholds[metric]:.4f}")


if __name__ == "__main__":
    main()
