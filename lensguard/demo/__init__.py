"""The packaged demo project.

``lensguard demo`` opens the Studio with a concept-preservation subset of DreamBench++.
The wheel includes the published metric scores and binary labels derived from the
benchmark's group1 human ratings in ``corpus.csv``. See ``NOTICE`` for attribution
and details of these transformations.

LensGuard's bake-off fits thresholds and evaluates held-out agreement from the
imported data without downloading models. The image archive is downloaded on
first use and cached by ``ensure_demo_project``.
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from lensguard.config import settings

DEMO_DIR = Path(__file__).parent

#: Imported metric scores and human-derived labels for model-free derivation.
CORPUS = DEMO_DIR / "corpus.csv"

#: Where the image archive URL, checksum, and attribution live.
MANIFEST = DEMO_DIR / "manifest.json"

#: Third-party terms that must travel with every redistributed copy of the demo images.
REDISTRIBUTION_FILES = ("LICENSE-DREAMBENCH-PLUS", "NOTICE")

#: The project name the demo ledger is created under.
PROJECT_NAME = "DreamBench++ · concept preservation"
SCORE_SOURCE = "DreamBench++"
# Published method names. The exact checkpoint revisions were not reported.
SCORE_METHODS = {"clipi": "CLIP-I", "dino": "DINO V1", "dinov2": "DINOv2"}

#: Identifies the packaged demo without relying on its display name or cache path.
MARKER = ".lensguard-demo"


class DemoError(Exception):
    """The demo project could not be prepared, with a reason the user can act on."""


def _cache_root() -> Path:
    """The per-user cache dir, resolved once by the internal settings layer."""
    return settings.cache_root


def demo_project_dir() -> Path:
    """Where the demo project is assembled and its images cached."""
    return _cache_root() / "demo" / "dreambench-concept"


def is_demo_project(project: Path) -> bool:
    """Whether a project was assembled by ``lensguard demo``."""
    return (project / MARKER).is_file()


def matches_packaged_scores(scores: dict[tuple[str, str], float]) -> bool:
    """Identify cached demo scores from before score attribution was recorded."""
    with CORPUS.open(newline="", encoding="utf-8") as stream:
        expected = {
            (row["sample_id"], column.removesuffix("_score")): float(value)
            for row in csv.DictReader(stream)
            for column, value in row.items()
            if column.endswith("_score") and value
        }
    return scores == expected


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
    progress_started = False
    digest = hashlib.sha256()
    try:
        # S310: the packaged manifest owns this URL; tests also use a local file:// fixture.
        with urllib.request.urlopen(  # noqa: S310
            url, timeout=settings.demo_download_timeout_seconds
        ) as resp:
            total = int(resp.headers.get("Content-Length") or expected_bytes or 0)
            done = 0
            with tmp.open("wb") as fh:
                while chunk := resp.read(1 << 16):
                    fh.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if tty and total:
                        progress_started = True
                        print(
                            f"\r    demo images … {100 * done // total:3d}%"
                            f"  ({done / 1e6:.1f}/{total / 1e6:.1f} MB)",
                            end="",
                            file=sys.stderr,
                        )
    except (OSError, http.client.HTTPException) as exc:
        tmp.unlink(missing_ok=True)
        reason = getattr(exc, "reason", exc)
        raise DemoError(
            f"could not download the demo images from {url}: {reason}. "
            "Check your connection and run `lensguard demo` again."
        ) from None
    finally:
        if tty and progress_started:
            print(file=sys.stderr)

    actual = digest.hexdigest()
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise DemoError(
            f"the demo image archive did not match its checksum "
            f"(expected {expected_sha256[:12]}…, got {actual[:12]}…) — not extracting it."
        )
    try:
        tmp.replace(dest)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise DemoError(f"could not save the downloaded demo image archive: {exc}") from None


def _extract_assets(archive: Path, project: Path) -> None:
    """Extract into staging, validate the payload, then replace the cached assets."""
    try:
        with tempfile.TemporaryDirectory(prefix=".demo-assets-", dir=project) as temp_dir:
            staging = Path(temp_dir)
            # filter="data" (3.12+) refuses absolute paths, parent traversal, and unsafe
            # special files. The checksum pins the bytes; the filter pins where they may go.
            with tarfile.open(archive) as tf:
                tf.extractall(staging, filter="data")

            asset_directories = ("images", "references")
            missing = [name for name in asset_directories if not (staging / name).is_dir()]
            if missing:
                raise DemoError(
                    "the demo image archive is missing required directory/directories: "
                    f"{', '.join(missing)}"
                )

            missing_legal = [
                name for name in REDISTRIBUTION_FILES if not (staging / name).is_file()
            ]
            if missing_legal:
                raise DemoError(
                    "the demo image archive is missing required redistribution material: "
                    f"{', '.join(missing_legal)}"
                )

            for name in asset_directories:
                destination = project / name
                if destination.is_symlink() or destination.is_file():
                    destination.unlink()
                elif destination.exists():
                    shutil.rmtree(destination)
                (staging / name).replace(destination)

            for name in REDISTRIBUTION_FILES:
                destination = project / name
                if destination.is_symlink() or destination.is_file():
                    destination.unlink()
                elif destination.exists():
                    shutil.rmtree(destination)
                (staging / name).replace(destination)
    except DemoError:
        raise
    except (OSError, tarfile.TarError) as exc:
        raise DemoError(f"could not extract the demo image archive: {exc}") from None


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

    # The packaged scores and labels allow derivation offline.
    if not (project / "corpus.csv").exists():
        shutil.copyfile(CORPUS, project / "corpus.csv")

    images = _load_manifest()["images"]
    ready = project / images["sentinel"]
    expected_sha256 = images["sha256"]
    try:
        ready_sha256 = ready.read_text(encoding="utf-8").strip() if ready.is_file() else None
    except OSError as exc:
        raise DemoError(f"could not read the demo image cache marker: {exc}") from None
    if ready_sha256 != expected_sha256:
        if sys.stderr.isatty():
            print(
                f"    fetching demo images ({images['bytes'] / 1e6:.0f} MB, one time)…",
                file=sys.stderr,
            )
        archive = project / "images.tar.gz"
        _download(
            images["url"],
            archive,
            expected_sha256=expected_sha256,
            expected_bytes=images.get("bytes", 0),
        )
        _extract_assets(archive, project)
        try:
            archive.unlink(missing_ok=True)
            ready.write_text(expected_sha256 + "\n", encoding="utf-8")
        except OSError as exc:
            raise DemoError(f"could not finalize the demo image cache: {exc}") from None

    return project
