"""Ship a baseline: upload the adapter to GCS, record the run, promote the version.

The last mile. Until this runs, `get_active_version()` returns None and the whole
fast path is dead — `/model` cannot say what model is active, because there isn't one.

    upload  adapter.safetensors -> gs://<bucket>/baseline/<version>/  (PERMANENT prefix)
    record  a row in BigQuery `runs`           (the version history — permanent)
    promote a row in BigQuery `active_version` (append-only; latest row = active)

⚠️ Run `scripts/probe_baseline.py` FIRST. Promoting an adapter nobody evaluated is
precisely the failure this product exists to criticise.

**This script takes no metrics.** Everything it writes to the ledger comes from the
`run.json` sidecar that `train_baseline.py` wrote at training time — final loss,
duration, hyperparameters, run_id, W&B url. There is deliberately no `--final-loss`
flag, because a number a human can type is a number a human can typo, and a typo in
`runs` (permanent, and the source of the `/model` provenance page) is
indistinguishable from a lie. The process that computed the value is the process that
persisted it; this one just moves it.

The sidecar carries the adapter's SHA-256, which is verified here — so a sidecar that
has drifted out of sync with its adapter (a half-failed retrain) is caught rather than
shipped.

    uv run python scripts/promote_baseline.py --run-dir scripts/baseline_out/v1.0.0 --dry-run
    uv run python scripts/promote_baseline.py --run-dir scripts/baseline_out/v1.0.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from app.config import settings
from app.data import promote, runs
from app.data.dataset import get_provenance
from app.data.session import normalize_session_id
from app.storage.gcs import GCSClient

SCRIPTS = Path(__file__).parent
DEFAULT_RUN_DIR = SCRIPTS / "baseline_out" / "v1.0.0"

# The shipped baseline is not owned by any visitor. The nil UUID marks system-owned
# rows so they are trivially distinguishable from a real session's.
SYSTEM_SESSION = "00000000-0000-0000-0000-000000000000"

REQUIRED = ("run_id", "model_version", "base_model", "hyperparams", "final_loss",
            "duration_sec", "adapter_sha256")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sidecar(run_dir: Path) -> tuple[dict, Path]:
    """Read run.json, and prove it describes the adapter sitting next to it."""
    sidecar_path = run_dir / "run.json"
    adapter_path = run_dir / "adapter.safetensors"
    if not adapter_path.exists():
        raise SystemExit(f"no adapter at {adapter_path} — run scripts/train_baseline.py first")
    if not sidecar_path.exists():
        raise SystemExit(
            f"no run.json at {sidecar_path}.\n"
            "The ledger is written from the sidecar, never from typed-in numbers, so a run\n"
            "without one cannot be promoted. Re-train to produce it:\n"
            f"  uv run python scripts/train_baseline.py --version {run_dir.name}\n"
            "(Adapters trained before the sidecar existed have no machine-written provenance.\n"
            "Do NOT hand-write a run.json — that is the exact failure this prevents.)"
        )

    sidecar = json.loads(sidecar_path.read_text())
    missing = [k for k in REQUIRED if k not in sidecar]
    if missing:
        raise SystemExit(f"run.json is missing required fields: {missing}")

    actual = sha256(adapter_path)
    if actual != sidecar["adapter_sha256"]:
        raise SystemExit(
            "REFUSING TO PROMOTE: run.json does not describe this adapter.\n"
            f"  run.json says : {sidecar['adapter_sha256']}\n"
            f"  adapter is    : {actual}\n"
            "The sidecar and the adapter have drifted apart, so its metrics belong to a\n"
            "different run. Re-train; do not reconcile these by hand."
        )
    return sidecar, adapter_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR),
                    help="directory holding adapter.safetensors + run.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    sidecar, adapter_path = load_sidecar(run_dir)

    version = sidecar["model_version"]
    blob = f"baseline/{version}/adapter.safetensors"
    adapter_uri = f"gs://{settings.gcs_bucket}/{blob}"
    session_id = normalize_session_id(SYSTEM_SESSION)

    print(f"version      {version}                     (from run.json)")
    print(f"run_id       {sidecar['run_id']}    (minted at training time)")
    print(f"adapter      {adapter_path}  ({adapter_path.stat().st_size / 1e6:.1f} MB)")
    print(f"sha256       {sidecar['adapter_sha256'][:16]}…  ✓ matches the adapter")
    print(f"destination  {adapter_uri}")
    print(f"trained_at   {sidecar.get('trained_at')}  on {sidecar.get('device')}")
    print(f"hyperparams  {sidecar['hyperparams']}")
    print(f"final_loss   {sidecar['final_loss']}   duration {sidecar['duration_sec']}s")
    print(f"wandb        {sidecar.get('wandb_run_url')}")
    print("\nevery value above was written by the training run, not typed here.")
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    print("\n[1/3] uploading adapter to GCS…", flush=True)
    gcs = GCSClient()
    url = gcs.upload_file(adapter_path, blob, content_type="application/octet-stream")
    print(f"      {url}")

    print("[2/3] writing the `runs` row…", flush=True)
    runs.write_run(
        run_id=sidecar["run_id"],
        owner_session_id=session_id,
        model_version=version,
        base_model=sidecar["base_model"],
        hyperparams=sidecar["hyperparams"],
        final_loss=sidecar["final_loss"],
        status="COMPLETED",
        adapter_uri=adapter_uri,
        duration_sec=sidecar["duration_sec"],
        wandb_run_url=sidecar.get("wandb_run_url"),
    )

    print("[3/3] promoting…", flush=True)
    promote.promote_version(version, adapter_uri, session_id)

    # Streaming inserts land in a buffer before they are queryable, so poll rather
    # than assume. (Guide 04 — we hit this in Box 2.)
    print("\nverifying (streaming buffer can lag a few seconds)…", flush=True)
    for _ in range(12):
        active = promote.get_active_version()
        if active:
            print(f"  get_active_version() -> {active}")
            break
        time.sleep(5)
    else:
        raise SystemExit("promoted, but the row is not queryable yet — re-check shortly")

    prov = get_provenance()
    print(f"\n  get_provenance().active_version -> {prov['active_version']}")
    print(f"  baseline_subject                -> {prov['baseline_subject']}")
    print("\nThe fast path is live.")


if __name__ == "__main__":
    main()
