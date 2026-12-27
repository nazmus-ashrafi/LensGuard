"""A prompt that a metric cannot read to its end is refused before labelling.

CLIP and SigLIP read a fixed number of tokens. A longer prompt stops the scorer with an error,
and by then the project is frozen: neither the prompt nor the list of metrics can change, so
every verdict would be lost to the evaluation.
"""

from __future__ import annotations

import pytest
from click import unstyle
from PIL import Image
from typer.testing import CliRunner

from lensguard.candidates import registry
from lensguard.cli import main, prepare
from lensguard.ledger import db, store
from tests.test_prepare import build, config, verdict_project


@pytest.fixture
def conn(tmp_path):
    with db.open_ledger(tmp_path / "lensguard.db") as c:
        yield c


def words(count: int, number: int = 0) -> str:
    """A prompt of `count` words that no other `number` repeats."""
    return " ".join([f"scene{number}", *["duck"] * (count - 1)])


class TestPrepareRefusesALongPrompt:
    def test_a_prompt_at_the_limit_is_accepted(self, tmp_path, conn):
        build(tmp_path, {f"{i}.png": words(10, i) for i in range(4)})
        prepare.prepare(conn, config(candidates=["clip"]), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 4
        assert not (tmp_path / prepare.PROBLEMS_FILENAME).exists()

    def test_one_token_more_is_refused_and_nothing_is_frozen(self, tmp_path, conn):
        build(tmp_path, {"a.png": words(10), "b.png": words(11), "c.png": "a mug"})
        with pytest.raises(prepare.PrepareError) as refusal:
            prepare.prepare(conn, config(candidates=["clip"]), project_root=tmp_path)
        assert str(refusal.value) == (
            "Cannot prepare this project. Nothing has been frozen.\n"
            "clip reads up to 10 tokens of a prompt; 1 image has a longer one (b: 11).\n"
            "A token is a word or a part of a word. Shorten this prompt in metadata.csv, or "
            "remove clip from lensguard.yaml.\n"
            f"Full list saved to {tmp_path / prepare.PROBLEMS_FILENAME}"
        )
        assert store.counts(conn)["samples"] == 0

    def test_the_file_lists_every_long_prompt_of_every_metric(self, tmp_path, conn):
        build(tmp_path, {f"{i}.png": words(11 + i, i) for i in range(5)})
        with pytest.raises(prepare.PrepareError) as refusal:
            prepare.prepare(conn, config(candidates=["clip", "siglip"]), project_root=tmp_path)
        for name in ("clip", "siglip"):
            assert f"{name} reads up to 10 tokens of a prompt; 5 images have a longer one " in str(refusal.value)
        assert "(0: 11, 1: 12, 2: 13, …)" in str(refusal.value)
        assert "Shorten these prompts in metadata.csv, or remove clip and siglip" in str(refusal.value)
        assert (tmp_path / prepare.PROBLEMS_FILENAME).read_text(encoding="utf-8").splitlines() == [
            f"{i}: the prompt has {11 + i} tokens, {name} reads up to 10"
            for name in ("clip", "siglip") for i in range(5)
        ]

    def test_one_prompt_too_long_for_two_metrics_is_still_one_prompt(self, tmp_path, conn):
        build(tmp_path, {"a.png": words(11), "b.png": "a mug", "c.png": "a cup"})
        with pytest.raises(prepare.PrepareError, match="Shorten this prompt in metadata.csv, or remove clip and siglip"):
            prepare.prepare(conn, config(candidates=["clip", "siglip"]), project_root=tmp_path)

    def test_an_image_left_out_by_sample_may_have_a_long_prompt(self, tmp_path, conn):
        short = {f"{i}.png": words(5, i) for i in range(10)}
        build(tmp_path, short)
        project = config(candidates=["clip"], sample=4)
        with db.open_ledger(tmp_path / "first.db") as first:
            prepare.prepare(first, project, project_root=tmp_path)
            used = {row["sample_id"] for row in first.execute("SELECT sample_id FROM samples")}
        build(tmp_path, {name: prompt if name[:-4] in used else words(30, int(name[:-4]))
                         for name, prompt in short.items()})
        prepare.prepare(conn, project, project_root=tmp_path)
        assert {row["sample_id"] for row in conn.execute("SELECT sample_id FROM samples")} == used

    def test_a_metric_that_reads_no_prompt_is_not_affected(self, tmp_path, conn):
        build(tmp_path, {f"{i}.png": words(30, i) for i in range(4)})
        prepare.prepare(conn, config(candidates=["dino"]), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 4

    def test_a_local_judge_that_reads_the_prompt_is_not_affected(self, tmp_path, conn):
        """Its `model_id` names an Ollama model, which has no tokenizer to load here."""
        build(tmp_path, {f"{i}.png": words(30, i) for i in range(4)})
        name = "ollama:test:local"
        question = {"images": ["output"], "judge_prompt": "Does the image show {{prompt}}?"}
        prepare.prepare(
            conn, config(candidates=[{"name": name, **question}]), project_root=tmp_path,
            specs={name: {"model": "test:local", "digest": "abc", **question}},
        )
        assert store.counts(conn)["samples"] == 4

    def test_the_terminal_shows_the_refusal(self, tmp_path, monkeypatch):
        monkeypatch.setattr(main, "_report_availability", lambda names: True)
        verdict_project(tmp_path)
        (tmp_path / "lensguard.yaml").write_text(
            "images: images\nmetadata: metadata.csv\nverdicts: verdicts.csv\ncandidates: [siglip]\n"
        )
        build(tmp_path, {f"{i}.png": words(11 if i == 7 else 3, i) for i in range(40)})
        result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
        assert result.exit_code == 1
        assert "✗ Cannot prepare this project. Nothing has been frozen." in unstyle(result.output)
        assert "1 image has a longer one (7: 11)" in unstyle(result.output)
        with db.open_ledger(tmp_path / "lensguard.db") as ledger:
            assert store.counts(ledger)["samples"] == 0


@pytest.mark.integration
@pytest.mark.parametrize(("name", "limit"), [("clip", 77), ("siglip", 64)])
def test_the_real_limit_is_where_the_real_scorer_stops(tmp_path, name, limit):
    """At the limit `prepare` accepts and the scorer works. One token more, neither does."""
    candidate = registry.get(name)
    prompt = "duck"
    while candidate.prompt_tokens([prompt])[1] < [limit]:
        prompt += " duck"
    longer = prompt + " duck"
    assert candidate.prompt_tokens(["a red duck", prompt, longer]) == (limit, [5, limit, limit + 1])

    image = Image.new("RGB", (64, 64), "red")
    assert isinstance(candidate.score(image, prompt=prompt), float)
    with pytest.raises(Exception):  # noqa: B017, PT011 — the library decides which error it is
        candidate.score(image, prompt=longer)

    build(tmp_path, {"a.png": prompt, "b.png": "a mug", "c.png": "a cup"})
    with db.open_ledger(tmp_path / "fits.db") as conn:
        prepare.prepare(conn, config(candidates=[name]), project_root=tmp_path)
        assert store.counts(conn)["samples"] == 3
    build(tmp_path, {"a.png": longer, "b.png": "a mug", "c.png": "a cup"})
    with (
        db.open_ledger(tmp_path / "too-long.db") as conn,
        pytest.raises(prepare.PrepareError, match=rf"{name} reads up to {limit} .*\(a: {limit + 1}\)"),
    ):
        prepare.prepare(conn, config(candidates=[name]), project_root=tmp_path)
