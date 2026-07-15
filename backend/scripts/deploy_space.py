"""Deploy files to a Hugging Face Space from an explicit manifest.

Why a manifest, and not a git mirror of the repo:

  - Our repo layout differs from the Space's. The Space wants a flat set with
    renames (scripts/app_zerogpu.py -> app.py). The manifest expresses that.
  - ONLY files listed in MANIFEST reach the Space. `docs/` and everything else
    cannot leak, because they are simply not listed. That is rule 3 (repo tracks
    code and product only) enforced by construction, not by trusting an ignore
    list.
  - It is idempotent: each run is one atomic commit to the Space, which triggers
    a rebuild. Run it as many times as you like.

The MANIFEST is the one surface you edit as the project evolves — swap the
benchmark harness for the real app here, and nothing else changes.

Auth: uses the token from `hf auth login` (~/.cache/huggingface). No secret lives
in any file, and nothing here is committable-sensitive.

Usage:
    uv run python scripts/deploy_space.py -m "why this deploy"
    uv run python scripts/deploy_space.py -m "..." --dry-run
    uv run python scripts/deploy_space.py -m "..." --space NazmusAshrafi/other
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import LocalTokenNotFoundError

SCRIPTS = Path(__file__).parent
DEFAULT_SPACE = "NazmusAshrafi/lensguard"

# local filename (relative to scripts/)  ->  path on the Space repo
# Edit THIS when the deployed file set changes. Everything else is plumbing.
MANIFEST = {
    "app_zerogpu.py": "app.py",           # the Space entrypoint
    "benchmark.py": "benchmark.py",       # imported by app.py
    "space_requirements.txt": "requirements.txt",
    "space_README.md": "README.md",       # carries the Space's YAML frontmatter
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Deploy the manifest to a HF Space.")
    ap.add_argument("-m", "--message", required=True, help="commit message for the Space")
    ap.add_argument("--space", default=DEFAULT_SPACE, help="owner/space-name")
    ap.add_argument("--dry-run", action="store_true", help="show what would push; do nothing")
    args = ap.parse_args()

    # Build the commit operations, failing fast if a source file is missing —
    # better to stop here than to half-deploy a broken file set.
    operations = []
    print(f"Manifest -> {args.space}")
    for local_name, remote_path in MANIFEST.items():
        src = SCRIPTS / local_name
        if not src.exists():
            sys.exit(f"ERROR: manifest file not found: {src}")
        operations.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=str(src)))
        print(f"  {local_name:26} -> {remote_path}")

    if args.dry_run:
        print("\n[dry-run] nothing pushed.")
        return

    api = HfApi()
    try:
        who = api.whoami()  # resolves the stored token; raises if not logged in
    except LocalTokenNotFoundError:
        sys.exit("ERROR: not logged in. Run:  uv run hf auth login  (needs a WRITE token)")
    print(f"\nauthenticated as: {who['name']}")

    # One atomic commit: all files land together, and the Space rebuilds on push.
    api.create_commit(
        repo_id=args.space,
        repo_type="space",
        operations=operations,
        commit_message=args.message,
    )

    slug = args.space.replace("/", "-").lower()
    print("\ndeployed. the Space is rebuilding now.")
    print(f"  page: https://huggingface.co/spaces/{args.space}")
    print(f"  app:  https://{slug}.hf.space")
    print(f"  logs: https://huggingface.co/spaces/{args.space}?logs=container")


if __name__ == "__main__":
    main()
