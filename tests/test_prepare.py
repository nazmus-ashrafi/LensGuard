"""`prepare` — the gate, and the freeze.

The two behaviours worth the most here are the ones that are irreversible or silent:
refusing to re-freeze a split someone may already have labelled against, and grouping by
prompt *by default* so the common text-to-image corpus does not leak without anyone asking
for grouping.
"""

from __future__ import annotations

import csv
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from click import unstyle
from typer.testing import CliRunner

from lensguard.cli import main, prepare
from lensguard.config import settings
from lensguard.core import split as splitter
from lensguard.ledger import db, store
from lensguard.project import parse
from lensguard.server.app import create_app


@pytest.fixture
def conn(tmp_path):
    with db.open_ledger(tmp_path / "lensguard.db") as c:
        yield c


def build(tmp_path, images: dict[str, str | None], *, references: bool = True):
    """A project folder: `{filename: prompt or None}`. None means no metadata row.

    Written with `csv.writer` rather than string joins, because real prompts contain
    commas and a helper that quietly produced malformed CSV would test the wrong thing.

    `references=True` gives every sample a source image, which is what the img2img lock
    requires of a valid corpus. Pass False to build the corpus the lock exists to refuse.
    """
    (tmp_path / "images").mkdir(exist_ok=True)
    (tmp_path / "refs").mkdir(exist_ok=True)
    for i, name in enumerate(images):
        # Every output differs in content: one output image cannot be listed under two names.
        Image.new("RGB", (4, 4), (i, 0, 0)).save(tmp_path / "images" / name)
        Image.new("RGB", (4, 4)).save(tmp_path / "refs" / name)
    columns = ["filename", "prompt"] + (["reference"] if references else [])
    with (tmp_path / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for name, prompt in images.items():
            if prompt is not None:
                writer.writerow([name, prompt] + ([f"refs/{name}"] if references else []))
    return tmp_path


def test_metadata_links_a_quoted_prompt_and_reference_to_the_image(tmp_path):
    prompt = "A blue mug, beside a window"
    build(tmp_path, {"mug.png": prompt})
    rows = prepare.read_metadata(tmp_path / "metadata.csv", [])

    assert list(rows) == ["mug.png"]
    row = rows["mug.png"]
    assert row["prompt"] == prompt
    assert row["reference"] == "refs/mug.png"
    assert (tmp_path / "images" / row["filename"]).is_file()
    assert (tmp_path / row["reference"]).is_file()


def config(**overrides):
    data = {"images": "./images", "metadata": "./metadata.csv", **overrides}
    return parse(data)


def duck_corpus(tmp_path, prompts: int = 10, per_prompt: int = 3):
    images = {
        f"p{p:02d}_{i}.png": f"a rubber duck, scene {p}"
        for p in range(prompts)
        for i in range(per_prompt)
    }
    return build(tmp_path, images)


class TestTheFreeze:
    def test_it_writes_every_sample_with_a_split(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=10)
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert summary["sampled"] == 30
        assert sum(summary["counts"].values()) == 30
        assert store.counts(conn)["samples"] == 30

    def test_it_records_how_the_split_was_frozen(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=10)
        prepare.prepare(conn, config(split={"seed": 7, "heldout_fraction": 0.3}),
                        project_root=tmp_path)
        frozen = store.split_freeze(conn)
        assert frozen["seed"] == 7
        assert frozen["group_by"] == "prompt"
        assert frozen["groups"] == 10
        assert frozen["units"] == 30
        assert frozen["grouped"] is True

    def test_it_refuses_to_reshape_a_split_that_already_exists(self, tmp_path, conn):
        """The one genuinely irreversible thing this command does.

        Re-running would reassign images someone may already have labelled, and "just
        re-run with a different seed" is precisely what the frozen split exists to stop.
        """
        duck_corpus(tmp_path, prompts=10)
        prepare.prepare(conn, config(), project_root=tmp_path)
        with pytest.raises(prepare.PrepareError, match="already prepared. Its split was not changed"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_the_same_seed_reproduces_the_same_split(self, tmp_path):
        duck_corpus(tmp_path, prompts=12)
        splits = []
        for name in ("a.db", "b.db"):
            with db.open_ledger(tmp_path / name) as c:
                prepare.prepare(c, config(split={"seed": 5}), project_root=tmp_path)
                splits.append(dict(c.execute("SELECT sample_id, split FROM samples")))
        assert splits[0] == splits[1]


def paired_corpus(tmp_path, pairs: list[tuple[int, str]]):
    """Outputs with the given (reference content, prompt).

    Every reference file has its own name, so only its content shows that two are the same.
    """
    build(tmp_path, {f"s{i:02d}.png": prompt for i, (_, prompt) in enumerate(pairs)})
    for i, (content, _) in enumerate(pairs):
        Image.new("RGB", (4, 4), (content, 0, 0)).save(tmp_path / "refs" / f"s{i:02d}.png")


def on_both_sides(conn, values: list) -> int:
    sides: dict = {}
    for row in conn.execute("SELECT sample_id, split FROM samples"):
        sides.setdefault(values[int(row["sample_id"][1:])], set()).add(row["split"])
    return sum(len(s) > 1 for s in sides.values())


class TestGroupingIsOnByDefault:
    def test_outputs_of_one_reference_image_land_on_the_same_side(self, tmp_path, conn):
        """🔴 The same leak through the reference image, with nothing declared.

        Twelve photographs with the same five prompts. Grouping by prompt would put every
        photograph on both sides.
        """
        pairs = [(photo, f"edit {prompt}") for photo in range(12) for prompt in range(5)]
        paired_corpus(tmp_path, pairs)
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert (summary["group_by"], summary["groups"]) == ("reference", 12)
        assert on_both_sides(conn, [photo for photo, _ in pairs]) == 0

    def test_prompts_stay_whole_when_no_reference_image_repeats(self, tmp_path, conn):
        pairs = [(photo, f"edit {photo // 3}") for photo in range(60)]
        paired_corpus(tmp_path, pairs)
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert (summary["group_by"], summary["groups"]) == ("prompt", 20)
        assert on_both_sides(conn, [prompt for _, prompt in pairs]) == 0

    def test_images_sharing_a_prompt_land_on_the_same_side(self, tmp_path, conn):
        """🔴 The prompt leak, in the default flow.

        Nothing in the config asks for grouping. A text-to-image corpus repeats prompts,
        so defaulting to *no* grouping would make the dangerous case the quiet one.
        """
        duck_corpus(tmp_path, prompts=10, per_prompt=3)
        prepare.prepare(conn, config(), project_root=tmp_path)

        sides: dict[str, set[str]] = {}
        for row in conn.execute("SELECT group_key, split FROM samples"):
            sides.setdefault(row["group_key"], set()).add(row["split"])
        assert all(len(s) == 1 for s in sides.values()), (
            "a prompt in both halves means the threshold is validated against prompts it "
            "was fitted on, and J inflates with nothing crashing"
        )

    def test_a_corpus_of_unique_prompts_is_effectively_ungrouped(self, tmp_path, conn):
        build(tmp_path, {f"s{i}.png": f"prompt number {i}" for i in range(20)})
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert summary["groups"] == 20
        assert summary["grouped"] is False, (
            "one image per prompt is not grouping, and the report must not warn about an "
            "effective sample size that is the same as the real one"
        )

    def test_a_declared_group_by_column_wins(self, tmp_path, conn):
        (tmp_path / "images").mkdir()
        for i in range(8):
            Image.new("RGB", (4, 4), (i, 0, 0)).save(tmp_path / "images" / f"s{i}.png")
        (tmp_path / "refs").mkdir(exist_ok=True)
        rows = ["filename,prompt,reference,subject"]
        for i in range(8):
            Image.new("RGB", (4, 4)).save(tmp_path / "refs" / f"s{i}.png")
            rows.append(f"s{i}.png,prompt {i},refs/s{i}.png,duck{i % 2}")
        (tmp_path / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

        summary = prepare.prepare(
            conn, config(split={"group_by": "subject"}), project_root=tmp_path
        )
        assert summary["group_by"] == "subject"
        assert summary["groups"] == 2, "grouping by subject, not by the 8 distinct prompts"

    def test_a_single_shared_prompt_is_refused_rather_than_leaked(self, tmp_path, conn):
        from lensguard.core.split import SplitError

        build(tmp_path, {f"s{i}.png": "the same prompt every time" for i in range(10)})
        with pytest.raises(SplitError, match="one group"):
            prepare.prepare(conn, config(), project_root=tmp_path)


def blank_prompt(tmp_path, names: list[str], blank: set[str]):
    """A corpus where some rows have a reference but an empty prompt.

    Under the img2img lock this is what "partial coverage" now looks like: the image-to-
    image candidates can still score these, the text ones cannot.
    """
    build(tmp_path, dict.fromkeys(names, "a prompt"))
    with (tmp_path / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "prompt", "reference"])
        for name in names:
            writer.writerow([name, "" if name in blank else "a prompt", f"refs/{name}"])
    return tmp_path


class TestOrphans:
    def test_a_row_with_no_prompt_is_kept_and_reported(self, tmp_path, conn):
        """Kept, not dropped: it is still judgeable by the image-to-image candidates.

        Silently narrowing someone's corpus is a decision made on their behalf; the right
        move is to state the per-candidate consequence and let them decide.
        """
        blank_prompt(tmp_path, ["a.png", "b.png", "c.png"], blank={"b.png"})
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert summary["sampled"] == 3, "a promptless sample is still in the corpus"
        row = conn.execute("SELECT prompt, reference FROM samples WHERE sample_id='b'").fetchone()
        assert row["prompt"] is None
        assert row["reference"] == "refs/b.png"

    def test_an_image_with_no_metadata_row_at_all_is_refused(self, tmp_path, conn):
        """Under the lock it has no reference, so nothing could ever score it."""
        build(tmp_path, {"a.png": "a duck", "b.png": None, "c.png": "a goose"})
        with pytest.raises(prepare.PrepareError, match="no usable reference"):
            prepare.prepare(conn, config(), project_root=tmp_path)


class TestTheImg2ImgLock:
    """🔴 v1 evaluates image-to-image generation: every sample is a pair.

    Without a source image neither `dino` nor `lpips` can score a sample, leaving only the
    text metrics — which is not the product. Enforced at `prepare`, before the freeze,
    because a reference discovered missing at `bake-off` fails *after* the labelling, and
    the labelling is the part that cannot be redone.
    """

    def test_a_corpus_with_no_references_is_refused(self, tmp_path, conn):
        build(tmp_path, {f"s{i}.png": f"prompt {i}" for i in range(6)}, references=False)
        with pytest.raises(prepare.PrepareError, match="image-to-image"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_nothing_is_frozen_when_it_refuses(self, tmp_path, conn):
        build(tmp_path, {f"s{i}.png": f"prompt {i}" for i in range(6)}, references=False)
        with pytest.raises(prepare.PrepareError):
            prepare.prepare(conn, config(), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 0
        assert store.split_freeze(conn) is None

    def test_a_reference_that_is_not_on_disk_is_caught_before_the_freeze(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        (tmp_path / "refs" / "p00_0.png").unlink()
        with pytest.raises(prepare.PrepareError, match="not on disk"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_a_reference_outside_the_project_is_refused(self, tmp_path, conn):
        build(tmp_path, {"a.png": "a duck"})
        (tmp_path / "metadata.csv").write_text(
            "filename,prompt,reference\na.png,a duck,../../etc/passwd\n", encoding="utf-8"
        )
        with pytest.raises(prepare.PrepareError, match="outside the project"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_the_offending_samples_are_written_to_a_file(self, tmp_path, conn):
        build(tmp_path, {f"s{i}.png": f"prompt {i}" for i in range(3)}, references=False)
        with pytest.raises(prepare.PrepareError):
            prepare.prepare(conn, config(), project_root=tmp_path)
        listing = (tmp_path / prepare.PROBLEMS_FILENAME).read_text(encoding="utf-8")
        assert listing.count("no reference image") == 3

    def test_a_second_failed_run_replaces_the_list(self, tmp_path, conn):
        build(tmp_path, {f"s{i}.png": f"prompt {i}" for i in range(3)}, references=False)
        with pytest.raises(prepare.PrepareError):
            prepare.prepare(conn, config(), project_root=tmp_path)
        (tmp_path / "images" / "s0.png").unlink()  # the problems change between runs
        with pytest.raises(prepare.PrepareError, match=r"(?s)Nothing has been frozen.*Full list saved"):
            prepare.prepare(conn, config(), project_root=tmp_path)
        listing = (tmp_path / prepare.PROBLEMS_FILENAME).read_text(encoding="utf-8")
        assert "Output image s0.png is missing." in listing

    def test_corrected_problems_leave_no_list_behind(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        listing = tmp_path / prepare.PROBLEMS_FILENAME
        missing = tmp_path / "refs" / "p00_0.png"
        content = missing.read_bytes()

        missing.unlink()
        with pytest.raises(prepare.PrepareError, match="not on disk"):
            prepare.prepare(conn, config(), project_root=tmp_path)
        assert listing.exists()

        # Every image is usable again, and the next run stops for a reason that writes no list.
        missing.write_bytes(content)
        with pytest.raises(prepare.PrepareError, match=r"split\.group_by"):
            prepare.prepare(conn, config(split={"group_by": "scene"}), project_root=tmp_path)
        assert not listing.exists()

        listing.write_text("from an earlier run\n", encoding="utf-8")
        prepare.prepare(conn, config(), project_root=tmp_path)
        assert not listing.exists()

    def test_a_valid_img2img_corpus_stores_the_reference(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        prepare.prepare(conn, config(), project_root=tmp_path)
        sample = store.samples_to_score(conn, "clip")[0]
        assert sample["reference"].startswith("refs/")


class TestSampling:
    def test_it_samples_down_to_the_requested_size(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=30, per_prompt=4)  # 120 images
        summary = prepare.prepare(conn, config(sample=40), project_root=tmp_path)
        assert summary["sampled"] == 40
        assert summary["found"] == 120

    def test_a_sample_larger_than_the_corpus_takes_everything(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=5, per_prompt=2)
        summary = prepare.prepare(conn, config(sample=150), project_root=tmp_path)
        assert summary["sampled"] == 10

    def test_the_sample_still_does_not_leak(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=30, per_prompt=4)
        prepare.prepare(conn, config(sample=40), project_root=tmp_path)
        sides: dict[str, set[str]] = {}
        for row in conn.execute("SELECT group_key, split FROM samples"):
            sides.setdefault(row["group_key"], set()).add(row["split"])
        assert all(len(s) == 1 for s in sides.values())


class TestInputsAreValidatedBeforeAnythingIsFrozen:
    def test_all_image_problems_are_reported_together(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=6, per_prompt=1)
        (tmp_path / "images/p00_0.png").unlink()
        (tmp_path / "images/p01_0.png").write_bytes(b"broken")
        (tmp_path / "refs/p02_0.png").write_bytes(b"broken")
        (tmp_path / "refs/p03_0.png").unlink()
        with (tmp_path / "metadata.csv").open("a", encoding="utf-8") as fh:
            fh.write("renders/p04_0.png,another prompt,refs/p04_0.png\n")
        with pytest.raises(prepare.PrepareError) as exc:
            prepare.prepare(conn, config(), project_root=tmp_path)
        for name in ("p00_0.png", "images/p01_0.png", "refs/p02_0.png", "refs/p03_0.png", "p04_0.png"):
            assert name in str(exc.value)
        assert "repeated" in str(exc.value)
        assert store.input_manifest(conn) is None
        assert not store.counts(conn)["samples"]

    @pytest.mark.parametrize("problem", ["repeated", "missing", "corrupt"])
    def test_a_single_bad_image_blocks_the_freeze(self, tmp_path, conn, problem):
        duck_corpus(tmp_path, prompts=4, per_prompt=1)
        image = tmp_path / "images/p00_0.png"
        if problem == "repeated":
            with (tmp_path / "metadata.csv").open("a", encoding="utf-8") as fh:
                fh.write("p00_0.png,other,refs/p00_0.png\n")
        elif problem == "missing":
            image.unlink()
        else:
            image.write_bytes(image.read_bytes()[:40])
        with pytest.raises(prepare.PrepareError, match="p00_0.png"):
            prepare.prepare(conn, config(), project_root=tmp_path)
        assert store.split_freeze(conn) is None


    def test_a_missing_image_folder_is_reported(self, tmp_path, conn):
        (tmp_path / "metadata.csv").write_text("filename,prompt\n", encoding="utf-8")
        with pytest.raises(prepare.PrepareError, match="no image folder"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_an_empty_image_folder_is_reported(self, tmp_path, conn):
        (tmp_path / "images").mkdir()
        (tmp_path / "metadata.csv").write_text("filename,prompt\n", encoding="utf-8")
        with pytest.raises(prepare.PrepareError, match="no images"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_a_metadata_file_with_no_filename_column_is_reported(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        (tmp_path / "metadata.csv").write_text("name,prompt\nx,y\n", encoding="utf-8")
        with pytest.raises(prepare.PrepareError, match="filename"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_a_ragged_metadata_row_names_the_real_cause(self, tmp_path, conn):
        """An unquoted comma in a prompt is the likeliest malformed-CSV cause by far.

        Unhandled, csv's restkey puts the extra fields under a None key holding a list,
        and it surfaces frames later as "'list' object has no attribute 'strip'" — which
        tells a user nothing about the line they need to fix.
        """
        duck_corpus(tmp_path, prompts=4)
        (tmp_path / "metadata.csv").write_text(
            "filename,prompt\np00_0.png,a duck, on snow\n", encoding="utf-8"
        )
        with pytest.raises(prepare.PrepareError, match="must be quoted"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_two_images_with_the_same_name_are_refused(self, tmp_path, conn):
        """Both would claim the same sample id, and one would silently overwrite the other."""
        duck_corpus(tmp_path, prompts=4)
        (tmp_path / "images" / "nested").mkdir()
        (tmp_path / "images" / "nested" / "p00_0.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        with pytest.raises(prepare.PrepareError, match="share the filename"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_nothing_is_written_when_preparation_fails(self, tmp_path, conn):
        (tmp_path / "images").mkdir()
        (tmp_path / "metadata.csv").write_text("filename,prompt\n", encoding="utf-8")
        with pytest.raises(prepare.PrepareError):
            prepare.prepare(conn, config(), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 0
        assert store.split_freeze(conn) is None


class TestOneOutputImageUnderTwoNames:
    """🔴 A copy could be judged twice, or test a threshold on an image it was fitted on."""

    def test_every_copy_is_named_and_nothing_is_frozen(self, tmp_path, monkeypatch):
        build(tmp_path, {f"s{i:02d}.png": f"prompt {i}" for i in range(20)})
        folder = tmp_path / "images"
        for original, copy in (("s03", "s11"), ("s03", "s17"), ("s05", "s06")):
            (folder / f"{copy}.png").write_bytes((folder / f"{original}.png").read_bytes())
        (tmp_path / "lensguard.yaml").write_text(
            "images: images\nmetadata: metadata.csv\ncandidates: [dino]\n", encoding="utf-8"
        )
        monkeypatch.setattr(main, "_report_availability", lambda names: True)
        result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
        assert result.exit_code == 1
        assert "Nothing has been frozen" in result.output
        assert "Same output image: images/s03.png, images/s11.png, images/s17.png\n" in result.output
        assert "Same output image: images/s05.png, images/s06.png\n" in result.output
        assert result.output.count("Same output image") == 2
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert store.split_freeze(conn) is None
            assert store.counts(conn)["samples"] == 0

    def test_copies_that_would_stay_on_one_side_are_refused_too(self, tmp_path, conn):
        """They would count one image twice, whichever side it is on."""
        duck_corpus(tmp_path, prompts=10)
        folder = tmp_path / "images"
        (folder / "p04_1.png").write_bytes((folder / "p04_0.png").read_bytes())
        with pytest.raises(prepare.PrepareError, match="images/p04_0.png, images/p04_1.png"):
            prepare.prepare(conn, config(), project_root=tmp_path)
        assert store.split_freeze(conn) is None

    def test_a_copy_outside_the_sample_is_not_refused(self, tmp_path):
        build(tmp_path, {f"s{i:02d}.png": f"prompt {i}" for i in range(20)})
        with db.open_ledger(tmp_path / "first.db") as conn:
            prepare.prepare(conn, config(sample=10), project_root=tmp_path)
            used = {row["sample_id"] for row in conn.execute("SELECT sample_id FROM samples")}
        chosen, left_out = min(used), min({f"s{i:02d}" for i in range(20)} - used)
        folder = tmp_path / "images"
        (folder / f"{left_out}.png").write_bytes((folder / f"{chosen}.png").read_bytes())
        with db.open_ledger(tmp_path / "second.db") as conn:
            assert prepare.prepare(conn, config(sample=10), project_root=tmp_path)["sampled"] == 10


class TestMetadataTravels:
    def test_the_prompt_and_extra_columns_reach_the_ledger(self, tmp_path, conn):
        build(tmp_path, {"a.png": "a duck", "b.png": "a goose"})
        (tmp_path / "metadata.csv").write_text(
            "filename,prompt,reference,model_version,seed\n"
            "a.png,a duck,refs/a.png,sd15-lora-v3,42\n"
            "b.png,a goose,refs/b.png,sd15-lora-v3,43\n", encoding="utf-8"
        )
        prepare.prepare(conn, config(), project_root=tmp_path)
        sample = conn.execute(
            "SELECT prompt, metadata FROM samples WHERE sample_id='a'"
        ).fetchone()
        assert sample["prompt"] == "a duck"
        assert json.loads(sample["metadata"]) == {"model_version": "sd15-lora-v3", "seed": "42"}

    def test_the_image_path_is_stored_relative_to_the_project(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        prepare.prepare(conn, config(), project_root=tmp_path)
        assert store.samples_to_score(conn, "clip")[0]["image"].startswith("images/")


class TestItWorksFromInsideTheProject:
    """`cd myproject && lensguard prepare` — the CLI's default is `Path(".")`.

    Every earlier test passed an absolute `tmp_path`, so a relative root went unexercised
    and the commonest invocation in the tool raised a bare ValueError traceback out of
    `Path.relative_to`.
    """

    def test_a_relative_project_root_works(self, tmp_path, conn, monkeypatch):
        duck_corpus(tmp_path, prompts=4)
        monkeypatch.chdir(tmp_path)
        summary = prepare.prepare(conn, config(), project_root=Path("."))
        assert summary["sampled"] == 12

    def test_paths_are_stored_relative_to_the_resolved_root(self, tmp_path, conn, monkeypatch):
        duck_corpus(tmp_path, prompts=4)
        monkeypatch.chdir(tmp_path)
        prepare.prepare(conn, config(), project_root=Path("."))
        sample = store.samples_to_score(conn, "clip")[0]
        assert sample["image"].startswith("images/"), "an absolute path would leak the machine"
        assert sample["reference"].startswith("refs/")


@pytest.mark.parametrize(("reply", "error"), [
    (urllib.error.URLError("connection refused"), "ollama serve"),
    ({"models": [{"name": "qwen3.5:8b"}]}, "ollama pull qwen3.5:4b"),
    ({"models": None}, "invalid"),
    ({"models": [{"name": "qwen3.5:4b", "digest": "digest"}],
      "capabilities": ["vision"], "version": "test"}, None),
])
def test_prepare_checks_local_judges_before_freezing(tmp_path, monkeypatch, reply, error):
    duck_corpus(tmp_path, prompts=4, per_prompt=1)
    (tmp_path / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\ncandidates:\n"
        "  - name: ollama:qwen3.5:4b\n    images: [reference, output]\n"
        "    judge_prompt: Compare the pair.\n"
        "    ratings: {1: Different, 2: Changed, 3: Similar, 4: Close, 5: Identical}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "ollama_base_url", "http://localhost:11435/")
    request = MagicMock()
    if isinstance(reply, Exception):
        request.side_effect = reply
    else:
        request.return_value.__enter__.return_value.read.return_value = json.dumps(reply).encode()
    monkeypatch.setattr(urllib.request, "urlopen", request)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    if error:
        assert result.exit_code == 1, result.output
        assert error in result.output
        assert not (tmp_path / db.DB_FILENAME).exists()
    else:
        assert result.exit_code == 0, result.output
        assert "Candidates available: ollama:qwen3.5:4b" in result.output
        assert (tmp_path / db.DB_FILENAME).exists()
    request.assert_any_call(
        "http://localhost:11435/api/tags", timeout=settings.ollama_timeout_seconds
    )


def test_project_paths_are_stored_with_forward_slashes():
    """A project prepared on Windows must name its files as one prepared anywhere else."""
    from pathlib import PureWindowsPath

    root = PureWindowsPath(r"C:\project")
    image = PureWindowsPath(r"C:\project\images\a.png")
    assert prepare.project_relative(image, root) == "images/a.png"


class TestEveryCandidateCanScoreEveryImage:
    """A metric that could score only part of the corpus would stop `bake-off` after
    labelling; `prepare` refuses it first, so no labelling time is spent on it."""

    def test_a_prompt_metric_with_prompt_less_images_is_refused(self, tmp_path, conn):
        build(tmp_path, {"a.png": "a duck", "b.png": "", "c.png": "a mug"})
        with pytest.raises(prepare.PrepareError, match=r"clip needs a prompt .* 1 image lacks one \(b\)"):
            prepare.prepare(conn, config(candidates=["clip"]), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 0

    def test_a_corpus_with_every_prompt_prepares(self, tmp_path, conn):
        build(tmp_path, {"a.png": "a duck", "b.png": "a cup", "c.png": "a mug"})
        prepare.prepare(conn, config(candidates=["clip"]), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 3


def verdict_project(root, extra=""):
    build(root, {f"{i}.png": str(i) for i in range(40)})
    (root / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\nverdicts: verdicts.csv\n"
        "candidates: [lpips]\n" + extra
    )
    path = root / "verdicts.csv"
    path.write_text("filename,verdict\n" + "".join(
        f"{i}.png,{'accept' if i % 2 else 'reject'}\n" for i in reversed(range(40))
    ))
    return path


def test_imported_verdicts_are_frozen_without_scores(tmp_path, conn, monkeypatch):
    path = verdict_project(tmp_path)
    monkeypatch.setattr(main, "_report_availability", lambda _: True)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "lensguard bake-off" in result.output and "lensguard label" not in result.output
    assert store.workflow(conn) == "prepared"
    assert store.counts(conn)["label_provenance"] == "imported"
    assert store.label_lock_reason(conn)
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        assert client.get("/api/label/queue").json()["locked"]
        assert client.post("/api/labels/1", json={"verdict": "reject"}).status_code == 409
    assert store.coverage(conn) == {}
    assert store.holdout_queries(conn) == []
    labels = store.latest_labels(conn)
    assert len(labels) == 40 and labels["1"]["verdict"] == "accept"
    assert not labels["1"]["scores_were_blind"]
    prepare.inputs.check(conn, tmp_path)
    path.write_text(path.read_text().replace("accept", "reject"))
    with pytest.raises(prepare.inputs.InputError, match="verdicts.csv changed"):
        prepare.inputs.check(conn, tmp_path)


@pytest.mark.parametrize("change", [
    ("filename,verdict", "filename,verdict,split"),
    ("filename,verdict", "filename,verdict,dino_score"),
    ("1.png,accept\n", ""), ("39.png", "37.png"), ("39.png", "other.png"),
    ("accept", "maybe"), ("reject", "reject,extra"),
])
def test_verdict_errors_leave_no_split(tmp_path, conn, change):
    path = verdict_project(tmp_path)
    path.write_text(path.read_text().replace(*change))
    with pytest.raises(prepare.PrepareError, match="verdicts.csv"):
        prepare.prepare(conn, main.config_file.load(tmp_path / "lensguard.yaml"),
                        project_root=tmp_path)
    assert store.workflow(conn) is None


@pytest.mark.parametrize(("kept", "message"), [
    (39, "verdicts.csv lacks 1 verdict, including 0.png."),
    (38, "verdicts.csv lacks 2 verdicts, including 0.png."),
])
def test_missing_verdicts_are_counted(tmp_path, conn, kept, message):
    path = verdict_project(tmp_path)
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:kept + 1]))
    with pytest.raises(prepare.PrepareError, match=re.escape(message)):
        prepare.prepare(conn, main.config_file.load(tmp_path / "lensguard.yaml"),
                        project_root=tmp_path)


def test_one_class_import_stays_frozen_without_scoring(tmp_path, conn, monkeypatch):
    path = verdict_project(tmp_path)
    path.write_text(path.read_text().replace("accept", "reject"))
    monkeypatch.setattr(main, "_report_availability", lambda _: True)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 1 and "each split needs" in result.output
    assert store.split_freeze(conn) and store.label_lock_reason(conn)
    assert not store.coverage(conn) and not store.holdout_queries(conn)
    # Correcting the file cannot rescue the frozen project, and neither can restoring it.
    verdict_project(tmp_path)
    again = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert "Use a new project" in again.output
    assert "Next:" not in again.output and "Restore" not in again.output


@pytest.mark.integration
def test_local_lpips_with_imported_verdicts(tmp_path):
    verdict_project(tmp_path)
    for i in range(40):
        Image.new("RGB", (64, 64), (i, 50, 100)).save(tmp_path / "refs" / f"{i}.png")
        Image.new("RGB", (64, 64), (i, i * 4, 100)).save(tmp_path / "images" / f"{i}.png")
    runner = CliRunner()
    result = runner.invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 0, (result.output, result.exception)
    result = runner.invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Computed by LensGuard" in result.output
    report = json.loads((tmp_path / "lensguard.json").read_text())
    assert report["corpus"]["label_provenance"] == "imported"
    assert report["score_provenance"]["lpips"]["origin"] == "lensguard"


def test_verdict_sampling_matches_unlabelled_split(tmp_path, conn):
    verdict_project(tmp_path, "sample: 20\n")
    config = main.config_file.load(tmp_path / "lensguard.yaml")
    with db.open_ledger(tmp_path / "comparison.db") as other:
        prepare.prepare(other, config.model_copy(update={"verdicts": None}), project_root=tmp_path)
        prepare.prepare(conn, config, project_root=tmp_path)
        query = "SELECT sample_id, split FROM samples ORDER BY sample_id"
        assert conn.execute(query).fetchall() == other.execute(query).fetchall()
    assert len(store.latest_labels(conn)) == 20
    yaml = tmp_path / "lensguard.yaml"
    yaml.write_text(yaml.read_text().replace("verdicts: verdicts.csv\n", ""))
    with pytest.raises(prepare.inputs.InputError, match="settings changed"):
        prepare.inputs.check(conn, tmp_path)


def test_import_cannot_replace_an_existing_metadata_split(tmp_path, conn):
    verdict_project(tmp_path)
    metadata = tmp_path / "metadata.csv"
    metadata.write_text(metadata.read_text().replace("prompt", "split"))
    with pytest.raises(prepare.PrepareError, match="metadata supplies a split"):
        prepare.prepare(conn, main.config_file.load(tmp_path / "lensguard.yaml"),
                        project_root=tmp_path)
    assert store.workflow(conn) is None


@pytest.mark.parametrize(
    "change", ["digest", "version", "prompt", "rating", "vision", "missing", "reply", None]
)
def test_ollama_project_freezes_the_rubric_and_model(tmp_path, conn, monkeypatch, change):
    import base64

    from lensguard.candidates import judges

    verdict_project(tmp_path)
    yaml = tmp_path / "lensguard.yaml"
    yaml.write_text(yaml.read_text().replace(
        "candidates: [lpips]", "candidates:\n  - name: ollama:test:local\n"
        "    images: [reference, output]\n    judge_prompt: Compare both images.\n"
        "    ratings: {5: Identical, 4: Close, 3: Similar, 2: Changed, 1: Different}"
    ))
    for path in (tmp_path / "refs").glob("*.png"):
        Image.new("RGB", (4, 4), "green").save(path)
    (tmp_path / "metadata.csv").write_text("filename,reference\n" + "".join(
        f"{i}.png,refs/{i}.png\n" for i in range(40)
    ))
    model = {"name": "test:local", "digest": "original"}
    replies = {"tags": {"models": [model]}, "show": {"capabilities": ["vision"]},
               "version": {"version": "test"}}
    messages, rated = [], []

    def respond(endpoint, payload=None):
        if endpoint != "chat":
            return replies[endpoint]
        message = payload["messages"][0]
        messages.append(message)
        reference, output = (base64.b64decode(x) for x in message["images"])
        assert reference == (tmp_path / "refs" / "0.png").read_bytes()
        rated.append(output)
        return {"model": "test:local", "done": True, "done_reason": "stop",
                "message": {"content": "1 or 2" if change == "reply" else "3"}}

    monkeypatch.setattr(judges, "_request", respond)
    runner = CliRunner()
    prepared = runner.invoke(main.app, ["prepare", str(tmp_path)])
    assert prepared.exit_code == 0, prepared.output
    assert not messages
    if change == "digest":
        model["digest"] = "replaced"
    elif change == "version":
        replies["version"]["version"] = "changed"
    elif change == "prompt":
        yaml.write_text(yaml.read_text().replace("Compare both images.", "Rate similarity."))
    elif change == "rating":
        yaml.write_text(yaml.read_text().replace("Different", "Unrelated"))
    elif change == "vision":
        replies["show"]["capabilities"] = ["completion"]
    elif change == "missing":
        replies["tags"]["models"] = []
    args = ["bake-off", str(tmp_path), "--yes"]
    result = runner.invoke(main.app, args)
    if change:
        assert result.exit_code == 1, result.output
        assert len(messages) == (1 if change == "reply" else 0)
        assert not store.coverage(conn) and not store.holdout_queries(conn)
        return
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads((tmp_path / "lensguard.json").read_text())
    entry = report["leaderboard"][0]
    assert entry["judge"]["judge_prompt"] == "Compare both images."
    assert entry["judge"]["ratings"] == {
        "1": "Different", "2": "Changed", "3": "Similar", "4": "Close", "5": "Identical"
    }
    # The report shows this text as the question, so it has to be what the model was sent.
    assert {message["content"] for message in messages} == {entry["judge"]["full_prompt"]}
    assert entry["model_snapshot"] == "test:local@original"
    assert entry["rating_rule"] in result.output
    assert report["samples"][0]["ratings"]["ollama:test:local"] == 3
    assert len(messages) == 40
    assert sorted(rated) == sorted(p.read_bytes() for p in (tmp_path / "images").iterdir())
    monkeypatch.setattr(judges, "_request", lambda *_: pytest.fail("historical model call"))
    assert runner.invoke(main.app, args).exit_code == 0
    assert len(store.holdout_queries(conn)) == 1


class TestNothingIsFetchedForAProjectThatWouldBeRefused:
    """Packages and model weights can be gigabytes, so every check of the files comes first."""

    @staticmethod
    def _prepare(root, config):
        (root / "lensguard.yaml").write_text(
            "images: ./images\nmetadata: ./metadata.csv\n" + config, encoding="utf-8"
        )
        return CliRunner().invoke(main.app, ["prepare", str(root)])

    @pytest.mark.parametrize(("config", "file", "content", "reason"), [
        ("candidates: [dino, clip]\n", None, "", "clip needs a prompt for every image"),
        ("candidates: [dino]\n", "images/0.png", "not an image", "0.png"),
        ("candidates: [dino]\nverdicts: ./verdicts.csv\n", "verdicts.csv",
         "filename,verdict\n0.png,accept\n", "verdicts.csv lacks 19 verdicts"),
        ("candidates:\n  - dino\n  - {name: mine, scores: ./mine.csv, higher_is_better: true}\n",
         "mine.csv", "filename,score\n0.png,0.5\n", "mine.csv"),
    ], ids=["prompt", "picture", "verdicts", "scores"])
    def test_the_files_are_checked_before_the_models(
        self, tmp_path, monkeypatch, config, file, content, reason
    ):
        build(tmp_path, {f"{i}.png": "" for i in range(20)})
        if file:
            (tmp_path / file).write_text(content, encoding="utf-8")
        monkeypatch.setattr(
            main, "_report_availability",
            lambda names: pytest.fail("models were checked before the files"),
        )
        result = self._prepare(tmp_path, config)
        assert result.exit_code == 1, result.output
        assert reason in result.output

    @pytest.mark.parametrize("config", [
        "candidates: [dino]\n",
        "candidates:\n  - {name: mine, scores: ./mine.csv, higher_is_better: true}\n",
    ], ids=["metric", "supplied scores"])
    def test_the_file_check_is_reported_before_the_models(self, tmp_path, monkeypatch, config):
        build(tmp_path, {f"{i}.png": "" for i in range(20)})
        scores = "".join(f"{i}.png,{i / 20}\n" for i in range(20))
        (tmp_path / "mine.csv").write_text("filename,score\n" + scores, encoding="utf-8")
        monkeypatch.setattr(main, "_report_availability", lambda names: print("MODELS") or True)
        output = self._prepare(tmp_path, config).output
        assert output.count("Scanned 20 images  ·  20 matched metadata") == 1
        steps = ["Scanned", "MODELS", "Split frozen"] if "dino" in config else ["Scanned", "Split frozen"]
        assert sorted(steps, key=output.index) == steps

    def test_missing_models_freeze_nothing(self, tmp_path, monkeypatch):
        build(tmp_path, {f"{i}.png": "" for i in range(20)})
        answers, frozen = [False, True], []

        def samples():
            with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
                return store.label_counts(conn)["samples"]

        def models(names):
            frozen.append(samples())
            return answers.pop(0)

        monkeypatch.setattr(main, "_report_availability", models)
        assert self._prepare(tmp_path, "candidates: [dino]\n").exit_code == 1
        assert samples() == 0
        result = self._prepare(tmp_path, "candidates: [dino]\n")
        assert result.exit_code == 0, result.output
        assert frozen == [0, 0]
        assert samples() == 20


class TestMistakesFoundOnlyAfterLabellingAreRefusedFirst:
    """Declarations that would otherwise fail after every verdict is in, or never fail at all.

    Each is refused before the split is frozen, when correcting it costs nothing.
    """

    def _prepare_cli(self, tmp_path, monkeypatch, candidates_yaml):
        build(tmp_path, {f"s{i}.png": f"prompt {i}" for i in range(6)})
        (tmp_path / "lensguard.yaml").write_text(
            "images: ./images\nmetadata: ./metadata.csv\n" + candidates_yaml, encoding="utf-8"
        )
        # The declarations are checked before any model is fetched.
        monkeypatch.setattr(
            main, "_report_availability",
            lambda names: pytest.fail("models were checked before the declarations"),
        )
        return CliRunner().invoke(main.app, ["prepare", str(tmp_path)])

    def test_a_config_without_candidates_is_refused(self, tmp_path, monkeypatch):
        result = self._prepare_cli(tmp_path, monkeypatch, "")
        assert result.exit_code == 1, result.output
        assert "lists no candidates" in result.output
        assert not (tmp_path / "lensguard.db").exists()

    @pytest.mark.parametrize(("name", "declared"), [("lpips", "true"), ("dino", "false")])
    def test_a_reversed_builtin_direction_is_refused(self, tmp_path, monkeypatch, name, declared):
        result = self._prepare_cli(
            tmp_path, monkeypatch,
            f"candidates:\n  - name: {name}\n    higher_is_better: {declared}\n",
        )
        assert result.exit_code == 1, result.output
        assert f"higher_is_better: {declared}" in result.output
        assert "would reverse" in result.output
        assert not (tmp_path / "lensguard.db").exists()

    def test_a_candidate_listed_twice_is_refused(self, tmp_path, monkeypatch):
        result = self._prepare_cli(tmp_path, monkeypatch, "candidates:\n  - dino\n  - dino\n")
        assert result.exit_code == 1, result.output
        assert "dino is listed more than once" in result.output
        assert not (tmp_path / "lensguard.db").exists()

    def test_a_judge_question_on_another_scale_is_refused(self, tmp_path, monkeypatch):
        """The answers stay limited to 1 to 5, so the ratings would be wrong without any error."""
        from lensguard.candidates import judges

        monkeypatch.setattr(judges, "_request", lambda *_: pytest.fail("Ollama was asked first"))
        result = self._prepare_cli(
            tmp_path, monkeypatch,
            "candidates:\n  - name: ollama:test:local\n    images: [reference, output]\n"
            "    judge_prompt: Compare both images.\n    ratings:\n      1: Different\n"
            "      10: Identical\n",
        )
        assert result.exit_code == 1, result.output
        assert "✗ ollama:test:local: ratings accepts only 1 to 5, not 10." in result.output
        assert not (tmp_path / "lensguard.db").exists()

    def test_a_matching_builtin_direction_is_accepted(self, tmp_path, monkeypatch):
        build(tmp_path, {f"s{i}.png": f"prompt {i}" for i in range(6)})
        (tmp_path / "lensguard.yaml").write_text(
            "images: ./images\nmetadata: ./metadata.csv\n"
            "candidates:\n  - name: lpips\n    higher_is_better: false\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(main, "_report_availability", lambda names: True)
        result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert "Split frozen" in result.output

    def _subject_corpus(self, tmp_path, subjects):
        (tmp_path / "images").mkdir()
        (tmp_path / "refs").mkdir()
        rows = ["filename,prompt,reference,subject"]
        for i, subject in enumerate(subjects):
            for folder in ("images", "refs"):
                Image.new("RGB", (4, 4), (i, 0, 0)).save(tmp_path / folder / f"s{i}.png")
            rows.append(f"s{i}.png,prompt {i},refs/s{i}.png,{subject}")
        (tmp_path / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    def test_a_group_by_column_missing_from_the_metadata_is_refused(self, tmp_path, conn):
        self._subject_corpus(tmp_path, ["a", "a", "b", "b", "c", "c"])
        with pytest.raises(
            prepare.PrepareError,
            match=r"`subjects`.*no such column\. Columns: filename, prompt, reference, subject",
        ):
            prepare.prepare(conn, config(split={"group_by": "subjects"}), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 0

    def test_a_blank_group_value_is_refused(self, tmp_path, conn):
        self._subject_corpus(tmp_path, ["a", "a", "", "b", "c", "c"])
        with pytest.raises(prepare.PrepareError, match=r"`subject` is blank for 1 image \(s2\.png\)"):
            prepare.prepare(conn, config(split={"group_by": "subject"}), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 0

    def test_metadata_saved_with_a_byte_order_mark_is_read(self, tmp_path, conn):
        build(tmp_path, {f"s{i}.png": f"prompt {i}" for i in range(6)})
        path = tmp_path / "metadata.csv"
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())  # Excel's "CSV UTF-8"
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert summary["sampled"] == 6


def test_prepare_reports_grouping_without_the_interval_caveat(tmp_path, monkeypatch):
    """No interval exists at prepare. The caveat appears beside the intervals instead."""
    paired_corpus(tmp_path, [(i, f"edit {i // 3}") for i in range(12)])
    (tmp_path / "lensguard.yaml").write_text(
        "images: ./images\nmetadata: ./metadata.csv\ncandidates:\n  - dino\n", encoding="utf-8"
    )
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Grouped by prompt: 12 images in 4 groups." in result.output
    assert "Each group stays on one side of the split." in result.output
    assert "too narrow" not in result.output
    assert "both sides" not in result.output


# One reference image is used twice. Every sixth image has a prompt that no other image has.
ONE_REPEATED_REFERENCE = [(max(i, 1), f"edit {i % 5}" if i % 6 else f"own {i}") for i in range(40)]
# Each reference image has three outputs, but `sample: 20` draws one output from each.
EVERY_EDIT_OF_EVERY_REFERENCE = [(photo, f"edit {edit}") for photo in range(20) for edit in range(3)]


@pytest.mark.parametrize(("pairs", "sample"), [
    (ONE_REPEATED_REFERENCE, ""), (EVERY_EDIT_OF_EVERY_REFERENCE, "sample: 20\n"),
])
def test_prepare_counts_repeated_prompts_on_both_sides(tmp_path, monkeypatch, pairs, sample):
    """🔴 Reference images decide the groups here, so the split can separate equal prompts."""
    paired_corpus(tmp_path, pairs)
    (tmp_path / "lensguard.yaml").write_text(
        f"images: ./images\nmetadata: ./metadata.csv\n{sample}candidates: [dino]\n", encoding="utf-8"
    )
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 0, result.output

    sides: dict[str, list[str]] = {}
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        for row in conn.execute("SELECT prompt, split FROM samples"):
            sides.setdefault(row["prompt"], []).append(row["split"])
    repeated = [set(found) for found in sides.values() if len(found) > 1]
    both = sum(len(found) == 2 for found in repeated)
    assert both > 0
    assert f"Repeated prompts on both sides of the split: {both} of {len(repeated)}\n" in result.output


# Ten reference images with three outputs each. The declared column groups by something else.
SUBJECTS_ACROSS_REFERENCES = [(i % 10, f"prompt {i}") for i in range(30)]


@pytest.mark.parametrize("group_by", ["subject", "reference"])
def test_prepare_counts_reference_images_on_both_sides(tmp_path, monkeypatch, group_by):
    """🔴 A declared grouping column is obeyed, so what it separates has to be stated."""
    paired_corpus(tmp_path, SUBJECTS_ACROSS_REFERENCES)
    photo = [content for content, _ in SUBJECTS_ACROSS_REFERENCES]
    values = [i // 3 for i in range(30)] if group_by == "subject" else photo
    with (tmp_path / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([
            ("filename", "prompt", "reference", "group"),
            *((f"s{i:02d}.png", f"prompt {i}", f"refs/s{i:02d}.png", f"g{values[i]}") for i in range(30)),
        ])
    (tmp_path / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\nsplit: {group_by: group}\ncandidates: [dino]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 0, result.output
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        both = on_both_sides(conn, photo)
    if group_by == "reference":
        assert both == 0
        assert "both sides" not in result.output
    else:
        assert 0 < both < 10
        # The same line as `import`, with every reference image in use as the total.
        assert f"Reference images on both sides of the split: {both} of 10\n" in result.output


@pytest.mark.parametrize(("name", "words"), [
    ("reference", "reference image"), ("prompt", "prompt"), ("scene", "the column `scene`"),
])
def test_the_grouping_is_named_so_that_a_column_is_recognised(name, words):
    assert unstyle(main._grouping("Grouped", name, ": 90 images.")) == f"Grouped by {words}: 90 images."


def test_prepare_colours_a_message_by_its_kind(tmp_path, monkeypatch):
    """Green for what LensGuard does by itself, yellow for what the researcher has to weigh."""
    paired_corpus(tmp_path, SUBJECTS_ACROSS_REFERENCES)
    with (tmp_path / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([
            ("filename", "prompt", "reference", "group"),
            *((f"s{i:02d}.png", f"prompt {i % 10}", f"refs/s{i:02d}.png", f"g{i // 3}") for i in range(30)),
        ])
    (tmp_path / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\nsplit: {group_by: group}\ncandidates: [dino]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    output = CliRunner().invoke(main.app, ["prepare", str(tmp_path)], color=True).output
    for colour, text in ((32, "Split frozen"), (32, "Grouped by "),
                         (33, "Reference images on both sides"), (33, "Repeated prompts on both sides")):
        assert re.search(rf"\x1b\[{colour}m[^\x1b]*{text}", output), text
    # The grouping itself stands out in the same colour.
    assert "\x1b[32m\x1b[1mthe column `group`\x1b[0m" in output


class TestTooSmallToBeatChance:
    """Prepare warns, before anyone labels, when no metric could beat chance on held-out."""

    WARNING = "no metric can beat chance"

    def prepare_cli(self, root, monkeypatch, extra=""):
        (root / "lensguard.yaml").write_text(
            "images: images\nmetadata: metadata.csv\n" + extra + "candidates:\n  - clip\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(main, "_report_availability", lambda names: True)
        return CliRunner().invoke(main.app, ["prepare", str(root)])

    def heldout(self, root):
        with db.open_ledger(root / db.DB_FILENAME) as conn:
            return {r["sample_id"] for r in conn.execute(
                "SELECT sample_id FROM samples WHERE split = 'heldout'"
            )}

    def test_five_held_out_images_warn_and_still_freeze(self, tmp_path, monkeypatch):
        build(tmp_path, {f"{i}.png": f"prompt {i}" for i in range(17)})
        result = self.prepare_cli(tmp_path, monkeypatch)
        assert result.exit_code == 0, result.output
        assert len(self.heldout(tmp_path)) == 5
        assert "With 5 held-out images, no metric can beat chance" in result.output
        assert "whatever the mix of accepts and rejects" in result.output

    def test_six_held_out_images_do_not_warn(self, tmp_path, monkeypatch):
        build(tmp_path, {f"{i}.png": f"prompt {i}" for i in range(20)})
        result = self.prepare_cli(tmp_path, monkeypatch)
        assert result.exit_code == 0, result.output
        assert len(self.heldout(tmp_path)) == 6
        assert self.WARNING not in result.output

    def test_a_grouped_split_counts_images_not_groups(self, tmp_path, monkeypatch):
        duck_corpus(tmp_path, prompts=10, per_prompt=3)
        result = self.prepare_cli(tmp_path, monkeypatch)
        assert result.exit_code == 0, result.output
        # Three held-out groups would warn; their nine images do not.
        assert len(self.heldout(tmp_path)) == 9
        assert self.WARNING not in result.output

    def test_uneven_imported_verdicts_warn(self, tmp_path, monkeypatch):
        images = {f"{i}.png": f"prompt {i}" for i in range(20)}
        probe, root = tmp_path / "probe", tmp_path / "project"
        for folder in (probe, root):
            folder.mkdir()
            build(folder, images)
        # The same images and seed give the same split, so the probe shows which are held out.
        assert self.prepare_cli(probe, monkeypatch).exit_code == 0
        held_out = self.heldout(probe)
        calibration = sorted({Path(name).stem for name in images} - held_out)
        verdicts = {sid: "reject" for sid in held_out}
        verdicts[min(held_out)] = "accept"
        verdicts.update({sid: "accept" if i % 2 else "reject" for i, sid in enumerate(calibration)})
        (root / "verdicts.csv").write_text(
            "filename,verdict\n" + "".join(f"{sid}.png,{v}\n" for sid, v in verdicts.items()),
            encoding="utf-8",
        )
        result = self.prepare_cli(root, monkeypatch, "verdicts: verdicts.csv\n")
        assert result.exit_code == 0, result.output
        # Six held-out images would pass as a total; one accepted among them cannot.
        assert "With 1 accepted and 5 rejected held-out images, no metric can beat chance" in result.output


class TestAPreparedProject:
    """A second prepare names the next command. Neither it nor `label` leads towards a refusal."""

    CONFIG = "images: images\nmetadata: metadata.csv\ncandidates:\n  - clip\n"
    CHANGES = pytest.mark.parametrize(("name", "reason"), [
        ("lensguard.yaml", "lensguard.yaml candidates or directions changed"),
        ("metadata.csv", "metadata.csv changed"),
        ("images/0.png", "images/0.png changed"),
    ])

    @pytest.fixture
    def root(self, tmp_path, monkeypatch):
        build(tmp_path, {f"{i}.png": f"prompt {i}" for i in range(20)})
        (tmp_path / "lensguard.yaml").write_text(self.CONFIG, encoding="utf-8")
        monkeypatch.setattr(main, "_report_availability", lambda names: True)
        assert self.prepare_cli(tmp_path).exit_code == 0
        # Checking the models takes seconds, or a download, and cannot change the answer.
        monkeypatch.setattr(main, "_report_availability",
                            lambda names: pytest.fail("models were checked for a prepared project"))
        return tmp_path

    @pytest.fixture
    def opened(self, monkeypatch):
        """Every project whose Label screen was opened."""
        from lensguard.server import run

        projects = []
        monkeypatch.setattr(run, "serve", lambda project, **_: projects.append(project))
        return projects

    def prepare_cli(self, root):
        return CliRunner().invoke(main.app, ["prepare", str(root)])

    def label_cli(self, root):
        return CliRunner().invoke(main.app, ["label", str(root)])

    def again(self, root):
        """What a second prepare prints, after checking that it changed no row."""
        with db.open_ledger(root / db.DB_FILENAME) as conn:
            before = list(conn.iterdump())
        result = self.prepare_cli(root)
        with db.open_ledger(root / db.DB_FILENAME) as conn:
            assert list(conn.iterdump()) == before
        assert result.exit_code == 1, result.output
        assert "This project is already prepared." in result.output
        return result.output

    def following(self, root):
        return self.again(root).partition("Next: ")[2].splitlines()[0]

    def label(self, root, count, verdicts=("accept", "reject")):
        """Taking the splits in turn gives each of them every verdict in `verdicts`."""
        with db.open_ledger(root / db.DB_FILENAME) as conn, conn:
            rows = conn.execute("SELECT sample_id FROM samples ORDER BY split LIMIT ?", (count,))
            for i, row in enumerate(rows.fetchall()):
                store.add_label(conn, row["sample_id"], verdicts[i % len(verdicts)],
                                provenance=store.STUDIO, scores_were_blind=True)

    def evaluate(self, root):
        with db.open_ledger(root / db.DB_FILENAME) as conn, conn:
            store.start_run(conn, "r", "bake-off", "hash", ["clip"], 20)
            store.record_holdout_query(conn, "r", "hash", 1, 6)

    def test_labelling_comes_next_until_every_image_has_a_verdict(self, root):
        assert self.following(root) == "lensguard label"
        self.label(root, 19)
        assert self.following(root) == "lensguard label"

    def test_the_bake_off_comes_next_once_every_image_has_a_verdict(self, root):
        self.label(root, 20)
        assert self.following(root) == "lensguard bake-off"

    def test_the_report_comes_next_once_held_out_has_been_evaluated(self, root):
        self.label(root, 20)
        self.evaluate(root)
        assert self.following(root) == "lensguard studio"
        # The stored report stays available whatever happens to the files afterwards.
        (root / "metadata.csv").unlink()
        assert self.following(root) == "lensguard studio"

    @pytest.mark.parametrize(("labelled", "following"), [(5, "label"), (20, "bake-off")])
    @CHANGES
    def test_a_change_that_bake_off_would_refuse_is_named_instead(
            self, root, name, reason, labelled, following):
        """It named `label`, and only `bake-off` reported the change, after all the labelling."""
        self.label(root, labelled)
        path = root / name
        original = path.read_bytes()
        path.write_bytes(original + b"  - dino\n")
        output = self.again(root)
        assert reason in output and "Restore the original" in output
        assert "Next:" not in output
        path.write_bytes(original)
        assert self.following(root) == f"lensguard {following}"

    @CHANGES
    def test_the_label_screen_opens_only_for_the_project_that_was_prepared(
            self, root, opened, name, reason):
        """Every image could be labelled before `bake-off` reported the change."""
        self.label(root, 5)
        path = root / name
        original = path.read_bytes()
        path.write_bytes(original + b"  - dino\n")
        result = self.label_cli(root)
        assert result.exit_code == 1 and not opened
        assert reason in result.output and "Restore the original" in result.output
        path.write_bytes(original)
        result = self.label_cli(root)
        assert result.exit_code == 0 and opened == [root]
        assert "15 of 20 samples still need a verdict." in result.output

    @pytest.mark.parametrize("locked_by", ["scoring", "evaluation"])
    def test_locked_verdicts_can_be_viewed_whatever_changed(self, root, opened, locked_by):
        self.label(root, 20)
        if locked_by == "evaluation":
            self.evaluate(root)
        else:
            with db.open_ledger(root / db.DB_FILENAME) as conn, conn:
                store.add_score(conn, "0", "clip", 0.5)
        (root / "metadata.csv").unlink()
        assert self.label_cli(root).exit_code == 0 and opened == [root]

    def test_a_config_edited_afterwards_does_not_claim_that_nothing_is_frozen(self, root, monkeypatch):
        """An unknown candidate was reported with "Nothing has been frozen" on a frozen project."""
        monkeypatch.undo()
        (root / "lensguard.yaml").write_text(
            self.CONFIG + "  - name: metric_x\n    higher_is_better: true\n", encoding="utf-8"
        )
        output = self.again(root)
        assert "Nothing has been frozen" not in output
        assert "['clip'] to ['clip', 'metric_x']" in output

    def test_a_split_without_both_verdicts_is_not_sent_to_the_bake_off(self, root):
        self.label(root, 20, verdicts=["reject"])
        output = self.again(root)
        assert "each split needs at least one of each" in output
        assert "Next:" not in output

    def test_a_ledger_without_recorded_files_cannot_be_restored(self, root, opened):
        with db.open_ledger(root / db.DB_FILENAME) as conn, conn:
            conn.execute("UPDATE project SET input_manifest = NULL")
        output = self.again(root)
        assert "The ledger predates file verification." in output
        assert "Restore" not in output and "Next:" not in output
        assert self.label_cli(root).exit_code == 1 and not opened

    @pytest.fixture
    def judged(self, tmp_path, monkeypatch):
        """A project prepared with a local judge. Ollama has stopped since."""
        from lensguard.candidates import judges

        build(tmp_path, {f"{i}.png": f"prompt {i}" for i in range(20)})
        (tmp_path / "lensguard.yaml").write_text(
            "images: images\nmetadata: metadata.csv\ncandidates:\n  - name: ollama:test:local\n"
            "    images: [reference, output]\n    judge_prompt: Compare both images.\n"
            "    ratings:\n      1: Different\n      2: Changed\n      3: Similar\n"
            "      4: Close\n      5: Identical\n",
            encoding="utf-8",
        )
        replies = {"tags": {"models": [{"name": "test:local", "digest": "original"}]},
                   "show": {"capabilities": ["vision"]}, "version": {"version": "test"}}
        monkeypatch.setattr(judges, "_request", lambda endpoint, payload=None: replies[endpoint])
        prepared = self.prepare_cli(tmp_path)
        assert prepared.exit_code == 0, prepared.output
        monkeypatch.setattr(judges, "_request",
                            lambda *_: pytest.fail("Ollama was asked about a prepared project"))
        return tmp_path

    def test_labelling_continues_while_ollama_is_stopped(self, judged, opened):
        assert self.following(judged) == "lensguard label"
        assert self.label_cli(judged).exit_code == 0 and opened == [judged]

    def test_a_changed_rating_is_reported_before_labelling(self, judged, opened):
        """Labelling does not ask Ollama, so only the settings file can show this change."""
        path = judged / "lensguard.yaml"
        original = path.read_text(encoding="utf-8")
        path.write_text(original.replace("Different", "Unrelated"), encoding="utf-8")
        assert "lensguard.yaml candidates or directions changed" in self.again(judged)
        assert self.label_cli(judged).exit_code == 1 and not opened
        # The same scale in another order is the same question.
        path.write_text(original.replace("      1: Different\n      2: Changed\n",
                                         "      2: Changed\n      1: Different\n"), encoding="utf-8")
        assert self.label_cli(judged).exit_code == 0 and opened == [judged]


@pytest.mark.parametrize("command", ["label", "bake-off", "studio"])
def test_after_a_refused_prepare_every_command_asks_for_prepare(tmp_path, monkeypatch, command):
    """The empty ledger it leaves passed for a project: `label` advised a new project folder."""
    from lensguard.server import run

    build(tmp_path, {f"{i}.png": f"prompt {i}" for i in range(20)})
    (tmp_path / "images" / "0.png").write_bytes(b"not an image")
    (tmp_path / "lensguard.yaml").write_text(TestAPreparedProject.CONFIG, encoding="utf-8")
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    monkeypatch.setattr(run, "serve", lambda *_, **__: pytest.fail("a screen was opened"))
    runner = CliRunner()
    assert runner.invoke(main.app, ["prepare", str(tmp_path)]).exit_code == 1
    assert (tmp_path / db.DB_FILENAME).is_file()
    result = runner.invoke(main.app, [command, str(tmp_path)])
    assert result.exit_code == 1
    assert "This project is not prepared. Run `lensguard prepare`" in result.output
    Image.new("RGB", (4, 4)).save(tmp_path / "images" / "0.png")
    assert runner.invoke(main.app, ["prepare", str(tmp_path)]).exit_code == 0


class TestTheLabellingOrder:
    """Drawn once, beside the split, for a project whose verdicts are still to be given."""

    def order(self, conn):
        rows = conn.execute("SELECT sample_id, label_position FROM samples").fetchall()
        assert sorted(row["label_position"] for row in rows) == list(range(len(rows)))
        return [row["sample_id"] for row in sorted(rows, key=lambda row: row["label_position"])]

    def test_a_new_project_saves_one_random_position_per_image(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=10)
        prepare.prepare(conn, config(split={"seed": 7}), project_root=tmp_path)
        order = self.order(conn)
        assert order != sorted(order)
        assert order == splitter.labelling_order(order, seed=7)
        assert store.label_order(conn) == "random"

    def test_drawing_it_leaves_the_split_alone(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=10)
        prepare.prepare(conn, config(split={"seed": 7}), project_root=tmp_path)
        rows = conn.execute("SELECT sample_id, split, group_key FROM samples").fetchall()
        expected = splitter.assign([(row["sample_id"], row["group_key"]) for row in rows],
                                   heldout_fraction=0.3, seed=7, group_by="prompt")
        assert {row["sample_id"]: row["split"] for row in rows} == expected.split_of

    def test_imported_verdicts_need_no_order(self, tmp_path, conn):
        verdict_project(tmp_path)
        prepare.prepare(conn, main.config_file.load(tmp_path / "lensguard.yaml"),
                        project_root=tmp_path)
        assert store.label_order(conn) is None
