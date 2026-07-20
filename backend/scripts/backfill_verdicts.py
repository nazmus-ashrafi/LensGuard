"""Copy the historical `failure_pool` rejections into `asset_verdicts`.

    uv run python scripts/backfill_verdicts.py --dry-run
    uv run python scripts/backfill_verdicts.py

Box 6 makes `asset_verdicts` the single record of what a human decided about a served
asset. The rejections recorded before it existed live in `failure_pool`, and the dataset
brief is about to start reading the new table — so without this, real rejections would
silently vanish from the specification handed to whoever produces the training images.

## Two things this gets right on purpose

**It is idempotent.** BigQuery has no unique constraint and `submit_verdict` appends
unconditionally, so a second run would duplicate every row. That is not a hypothetical: the
calibration corpus builder nearly double-inserted 27 samples for exactly this reason, and a
duplicate here would double a failure mode's weight in the brief.

**The backfilled rows are marked `scores_were_blind=False`, and that is not a detail.** These
rejections were made through the pre-Box-6 UI, which displayed CLIP and DINO *before* the
verdict. They are anchored to the machine's opinion and must never be treated as blind ground
truth for a future threshold derivation. Recording them as blind would quietly poison the one
thing a v2 corpus needs to be trustworthy.

`failure_pool` is left untouched — nothing is moved or deleted, only copied.
"""

from __future__ import annotations

import argparse

from app.data import verdicts
from app.storage import bigquery as bq


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill failure_pool -> asset_verdicts.")
    ap.add_argument("--dry-run", action="store_true", help="report what would be written")
    args = ap.parse_args()

    rows = bq.query(
        f"SELECT asset_id, owner_session_id, failure_vector, note, created_at "
        f"FROM `{bq.table_ref('failure_pool')}` ORDER BY created_at"
    )
    print(f"failure_pool holds {len(rows)} rejection(s)")

    already = verdicts.already_recorded_asset_ids()
    if already:
        print(f"asset_verdicts already covers {len(already)} asset(s) — they will be skipped")

    todo = [r for r in rows if r["asset_id"] not in already]
    if not todo:
        print("nothing to do — every historical rejection is already recorded.")
        return

    for row in todo:
        note = (row["note"] or "").strip()
        print(f"  {row['asset_id'][:8]}  {row['failure_vector']:22} "
              f"note={note[:56] + '…' if len(note) > 56 else note or '(none)'}")
        if args.dry_run:
            continue
        verdicts.submit_verdict(
            asset_id=row["asset_id"],
            verdict="REJECT",
            owner_session_id=row["owner_session_id"] or "",
            failure_vector=row["failure_vector"],
            note=row["note"],
            # See the module docstring: the old UI showed the scores before the verdict.
            scores_were_blind=False,
        )

    if args.dry_run:
        print(f"\nDRY RUN — {len(todo)} row(s) would be written. Nothing was.")
    else:
        print(f"\nbackfilled {len(todo)} rejection(s)")
        print("verdict counts:", verdicts.verdict_counts())
        print("rejection trends:", verdicts.rejection_trends())


if __name__ == "__main__":
    main()
