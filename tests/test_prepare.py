"""`prepare` — the gate, and the freeze.

The two behaviours worth the most here are the ones that are irreversible or silent:
refusing to re-freeze a split someone may already have labelled against, and grouping by
prompt *by default* so the common text-to-image corpus does not leak without anyone asking
for grouping.
"""

from __future__ import annotations

import csv

import pytest

from lensguard.cli import prepare
from lensguard.ledger import db, store
from lensguard.project import parse


@pytest.fixture
def conn(tmp_path):
    with db.open_ledger(tmp_path / "lensguard.db") as c:
        yield c


def build(tmp_path, images: dict[str, str | None]):
    """A project folder: `{filename: prompt or None}`. None means no metadata row.

    Written with `csv.writer` rather than string joins, because real prompts contain
    commas and a helper that quietly produced malformed CSV would test the wrong thing.
    """
    (tmp_path / "images").mkdir(exist_ok=True)
    for name in images:
        (tmp_path / "images" / name).write_bytes(b"\x89PNG\r\n\x1a\n")
    with (tmp_path / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "prompt"])
        for name, prompt in images.items():
            if prompt is not None:
                writer.writerow([name, prompt])
    return tmp_path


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
        assert len(store.all_samples(conn)) == 30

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
        with pytest.raises(prepare.PrepareError, match="already has a frozen split"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_the_same_seed_reproduces_the_same_split(self, tmp_path):
        duck_corpus(tmp_path, prompts=12)
        splits = []
        for name in ("a.db", "b.db"):
            with db.open_ledger(tmp_path / name) as c:
                prepare.prepare(c, config(split={"seed": 5}), project_root=tmp_path)
                splits.append({s["sample_id"]: s["split"] for s in store.all_samples(c)})
        assert splits[0] == splits[1]


class TestGroupingIsOnByDefault:
    def test_images_sharing_a_prompt_land_on_the_same_side(self, tmp_path, conn):
        """🔴 The leak §9 is about, in the flow the story describes.

        Nothing in the config asks for grouping. A text-to-image corpus repeats prompts,
        so defaulting to *no* grouping would make the dangerous case the quiet one.
        """
        duck_corpus(tmp_path, prompts=10, per_prompt=3)
        prepare.prepare(conn, config(), project_root=tmp_path)

        sides: dict[str, set[str]] = {}
        for sample in store.all_samples(conn):
            row = conn.execute(
                "SELECT group_key FROM samples WHERE sample_id = ?", (sample["sample_id"],)
            ).fetchone()
            sides.setdefault(row["group_key"], set()).add(sample["split"])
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
            (tmp_path / "images" / f"s{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        rows = ["filename,prompt,subject"]
        for i in range(8):
            rows.append(f"s{i}.png,prompt {i},duck{i % 2}")
        (tmp_path / "metadata.csv").write_text("\n".join(rows) + "\n")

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


class TestOrphans:
    def test_an_image_with_no_metadata_is_kept_and_reported(self, tmp_path, conn):
        """Kept, not dropped: an image with no prompt is still judgeable by DINO.

        Silently narrowing someone's corpus is a decision made on their behalf; the right
        move is to state the per-candidate consequence and let them decide.
        """
        build(tmp_path, {"a.png": "a duck", "b.png": None, "c.png": "a goose"})
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert summary["orphans"] == ["b.png"]
        assert summary["matched"] == 2
        assert summary["sampled"] == 3, "the orphan is still in the corpus"

    def test_the_orphan_list_is_written_to_a_file(self, tmp_path, conn):
        build(tmp_path, {"a.png": "a duck", **{f"o{i}.png": None for i in range(5)}})
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert summary["orphan_file"].read_text().splitlines() == [
            "o0.png", "o1.png", "o2.png", "o3.png", "o4.png"
        ]

    def test_no_orphan_file_is_written_when_there_are_none(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        summary = prepare.prepare(conn, config(), project_root=tmp_path)
        assert summary["orphan_file"] is None
        assert not (tmp_path / prepare.ORPHANS_FILENAME).exists()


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
    def test_a_missing_image_folder_is_reported(self, tmp_path, conn):
        (tmp_path / "metadata.csv").write_text("filename,prompt\n")
        with pytest.raises(prepare.PrepareError, match="no image folder"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_an_empty_image_folder_is_reported(self, tmp_path, conn):
        (tmp_path / "images").mkdir()
        (tmp_path / "metadata.csv").write_text("filename,prompt\n")
        with pytest.raises(prepare.PrepareError, match="no images"):
            prepare.prepare(conn, config(), project_root=tmp_path)

    def test_a_metadata_file_with_no_filename_column_is_reported(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        (tmp_path / "metadata.csv").write_text("name,prompt\nx,y\n")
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
            "filename,prompt\np00_0.png,a duck, on snow\n"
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
        (tmp_path / "metadata.csv").write_text("filename,prompt\n")
        with pytest.raises(prepare.PrepareError):
            prepare.prepare(conn, config(), project_root=tmp_path)
        assert store.all_samples(conn) == []
        assert store.split_freeze(conn) is None

    def test_an_import_shaped_config_is_sent_to_the_right_command(self, tmp_path, conn):
        cfg = parse({"dataset": {"source": "import", "path": "corpus.csv"}})
        with pytest.raises(prepare.PrepareError, match="lensguard import"):
            prepare.prepare(conn, cfg, project_root=tmp_path)


class TestMetadataTravels:
    def test_the_prompt_and_extra_columns_reach_the_ledger(self, tmp_path, conn):
        (tmp_path / "images").mkdir()
        (tmp_path / "images" / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (tmp_path / "images" / "b.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (tmp_path / "metadata.csv").write_text(
            "filename,prompt,model_version,seed\n"
            "a.png,a duck,sd15-lora-v3,42\n"
            "b.png,a goose,sd15-lora-v3,43\n"
        )
        prepare.prepare(conn, config(), project_root=tmp_path)
        sample = next(s for s in store.all_samples(conn) if s["sample_id"] == "a")
        assert sample["prompt"] == "a duck"
        assert sample["metadata"] == {"model_version": "sd15-lora-v3", "seed": "42"}

    def test_the_image_path_is_stored_relative_to_the_project(self, tmp_path, conn):
        duck_corpus(tmp_path, prompts=4)
        prepare.prepare(conn, config(), project_root=tmp_path)
        assert store.all_samples(conn)[0]["image"].startswith("images/")
