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

Targets are EXPLICIT and named. There is no default — you must pass `--target`, so
you can never bare-run this and accidentally deploy the wrong thing. Today the only
real target is `bench` (the throwaway benchmark harness). When the real product
Space app exists, fill in the `app` manifest; until then `--target app` fails
loudly rather than silently redeploying the benchmark over the product.

Auth: uses the token from `hf auth login` (~/.cache/huggingface). No secret lives
in any file, and nothing here is committable-sensitive.

Usage:
    uv run python scripts/deploy_space.py --target bench -m "why this deploy"
    uv run python scripts/deploy_space.py --target bench -m "..." --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import LocalTokenNotFoundError

BACKEND = Path(__file__).parent.parent
DEFAULT_SPACE = "NazmusAshrafi/lensguard"

# A trailing "/" means "this package": every *.py under it, recursively, keeping the
# same layout on the Space. Listing modules by hand would be drift waiting to happen —
# add a module, forget the manifest, and the Space silently runs without it. The
# leak-proofing survives because the sweep is *.py only and skips __pycache__: no key,
# no .env, no dataset, no docs can ride along even from a listed directory.
PACKAGE_SUFFIX = "/"
PACKAGE_GLOB = "*.py"
PACKAGE_SKIP = ("__pycache__",)

# Named manifests: local path (relative to backend/) -> path on the Space repo.
# Edit these when the deployed file set changes; everything else is plumbing.
MANIFESTS: dict[str, dict[str, str]] = {
    # The throwaway benchmark harness (native Gradio). Superseded by `app`.
    "bench": {
        "scripts/app_zerogpu.py": "app.py",         # the Space entrypoint
        "scripts/benchmark.py": "benchmark.py",     # imported by app.py
        "scripts/space_requirements.txt": "requirements.txt",
        "scripts/space_README.md": "README.md",     # carries the Space's YAML frontmatter
    },
    # The real product app: the fast path (provenance -> generate -> reject -> brief).
    "app": {
        "app.py": "app.py",                          # gr.Blocks entrypoint, demo.launch()
        "app/": "app/",                              # the whole package (see PACKAGE_SUFFIX)
        "scripts/space_app_requirements.txt": "requirements.txt",
        "scripts/space_app_README.md": "README.md",
    },
}


def _resolve(local_name: str, remote_path: str) -> list[tuple[Path, str]]:
    """Expand one manifest entry into (source file, path on the Space) pairs."""
    src = BACKEND / local_name

    if not local_name.endswith(PACKAGE_SUFFIX):
        if not src.is_file():
            sys.exit(f"ERROR: manifest file not found: {src}")
        return [(src, remote_path)]

    if not src.is_dir():
        sys.exit(f"ERROR: manifest package not found: {src}")
    pairs = []
    for path in sorted(src.rglob(PACKAGE_GLOB)):
        if any(part in PACKAGE_SKIP for part in path.parts):
            continue
        rel = path.relative_to(src).as_posix()
        pairs.append((path, f"{remote_path.rstrip('/')}/{rel}"))
    if not pairs:
        sys.exit(f"ERROR: package {src} has no {PACKAGE_GLOB} files — nothing to deploy")
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Deploy a named manifest to a HF Space.")
    ap.add_argument("--target", required=True, choices=sorted(MANIFESTS), help="which manifest")
    ap.add_argument("-m", "--message", required=True, help="commit message for the Space")
    ap.add_argument("--space", default=DEFAULT_SPACE, help="owner/space-name")
    ap.add_argument("--dry-run", action="store_true", help="show what would push; do nothing")
    args = ap.parse_args()

    manifest = MANIFESTS[args.target]
    if not manifest:
        sys.exit(
            f"ERROR: the '{args.target}' manifest is empty — nothing to deploy. "
            f"Fill in MANIFESTS['{args.target}'] before deploying it."
        )

    # Build the commit operations, failing fast if a source file is missing —
    # better to stop here than to half-deploy a broken file set.
    operations = []
    print(f"Deploying '{args.target}' manifest -> {args.space}")
    for local_name, remote_path in manifest.items():
        for src, dest in _resolve(local_name, remote_path):
            operations.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(src)))
            print(f"  {str(src.relative_to(BACKEND)):36} -> {dest}")
    print(f"  ({len(operations)} files)")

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
