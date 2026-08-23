"""The packaged demo project.

`lensguard demo` opens the Studio on a real, pre-scored corpus so a stranger sees a full
report in seconds — no model download, no account, no config. The candidate scores were
computed once by running the metrics on the corpus, and are shipped here; `bake-off` then
derives from them *live* (real threshold fitting, real intervals), because the maths needs no
GPU. That is the whole point of shipping scores rather than models.

The corpus is the concept-preservation slice of DreamBench++ — see ``NOTICE`` for attribution.
The scores and blind labels that make the report ship in the wheel (``corpus.csv``); the
images are ~24 MB, too heavy for the wheel, so they are fetched once on first run and cached
(see ``ensure_demo_project``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path
from urllib.error import URLError

DEMO_DIR = Path(__file__).parent

#: The pre-scored, blind-labelled corpus — what makes the demo derive with no models.
CORPUS = DEMO_DIR / "corpus.csv"

#: Where the image archive URL, checksum, and attribution live.
MANIFEST = DEMO_DIR / "manifest.json"

#: The project name the demo ledger is created under.
PROJECT_NAME = "DreamBench++ · concept preservation"

#: Identifies the packaged demo without relying on its display name or cache path.
MARKER = ".lensguard-demo"


class DemoError(Exception):
    """The demo project could not be prepared, with a reason the user can act on."""


def _cache_root() -> Path:
    """The per-user cache dir. Hand-rolled rather than a dependency: it is ten lines of
    platform lookup for a local single-user tool, which the dependency policy says to write."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "lensguard"


def demo_project_dir() -> Path:
    """Where the demo project is assembled and its images cached."""
    return _cache_root() / "demo" / "dreambench-concept"


def is_demo_project(project: Path) -> bool:
    """Whether a project was assembled by ``lensguard demo``."""
    return (project / MARKER).is_file()


def _load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _download(url: str, dest: Path, *, expected_sha256: str, expected_bytes: int) -> None:
    """Stream to a temp file, verify the digest, then move into place.

    A real percentage is shown (Content-Length is known), never a fabricated bar, and only to
    a terminal — a pipe or a test run stays quiet. A bad checksum refuses to extract: the
    archive is ours, but trusting a downloaded file's bytes without checking them is how a
    swapped asset gets executed.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tty = sys.stderr.isatty()
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url) as resp:  # noqa: S310 - our own https release asset (or file:// in tests)
            total = int(resp.headers.get("Content-Length") or expected_bytes or 0)
            done = 0
            with tmp.open("wb") as fh:
                while chunk := resp.read(1 << 16):
                    fh.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if tty and total:
                        print(f"\r    demo images … {100 * done // total:3d}%"
                              f"  ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", end="", file=sys.stderr)
    except URLError as exc:
        tmp.unlink(missing_ok=True)
        raise DemoError(
            f"could not download the demo images from {url}: {exc.reason}. "
            "Check your connection and run `lensguard demo` again."
        ) from None
    if tty:
        print(file=sys.stderr)

    actual = digest.hexdigest()
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise DemoError(
            f"the demo image archive did not match its checksum "
            f"(expected {expected_sha256[:12]}…, got {actual[:12]}…) — not extracting it."
        )
    tmp.replace(dest)


def ensure_demo_project() -> Path:
    """Return a ready demo project directory: the corpus in place, images fetched once.

    Idempotent — the images are re-fetched only if the extracted ``images/`` sentinel is
    absent, so a second call is a no-op. The report is computed from the corpus scores, so a
    caller can still open a full report even if the image fetch fails; the images only enrich
    the browsing screens.
    """
    project = demo_project_dir()
    project.mkdir(parents=True, exist_ok=True)
    marker = project / MARKER
    if not marker.exists():
        marker.write_text("LensGuard packaged demo\n", encoding="utf-8")

    # The scores + labels, copied out of the wheel so the report works offline.
    if not (project / "corpus.csv").exists():
        shutil.copyfile(CORPUS, project / "corpus.csv")

    images = _load_manifest()["images"]
    if not (project / images["sentinel"]).exists():
        if sys.stderr.isatty():
            print(f"    fetching demo images ({images['bytes'] / 1e6:.0f} MB, one time)…",
                  file=sys.stderr)
        archive = project / "images.tar.gz"
        _download(images["url"], archive,
                  expected_sha256=images["sha256"], expected_bytes=images.get("bytes", 0))
        # filter="data" (3.12+) refuses absolute paths and parent-directory traversal — the
        # archive is ours, but extracting a downloaded tarball without it is the classic footgun.
        with tarfile.open(archive) as tf:
            tf.extractall(project, filter="data")
        archive.unlink(missing_ok=True)

    return project
