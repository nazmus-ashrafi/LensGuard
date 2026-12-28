"""Validate project paths, split settings and candidate declarations."""

from __future__ import annotations

from pathlib import Path

import pytest

from lensguard import project as cfg

# The minimal config, kept verbatim. Do not "tidy" it — its shape is the claim.
STORY_CONFIG = """
images:   ./demo/images
metadata: ./demo/metadata.csv

sample: 150
split:  0.7

candidates:
  - clip
  - dino
  - siglip
"""

# The config a benchmark team would write.
DREAMBENCH_CONFIG = """
project: dreambench-concept
images: ./images

split:
  group_by: reference
  heldout_fraction: 0.3
  seed: 42

candidates:
  - name: clip-i
    higher_is_better: true
    measures: "Does the output keep the reference subject's identity?"
    misses: "Blind to the prompt."
"""


def write(tmp_path, text: str):
    path = tmp_path / cfg.CONFIG_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


class TestTheNineLineFile:
    """The minimal config must stay minimal — that compactness is a product claim."""

    def test_it_parses_with_nothing_added(self, tmp_path):
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        assert p.images.name == "images"
        assert p.sample == 150
        assert [c.name for c in p.candidate_list] == ["clip", "dino", "siglip"]

    def test_split_as_a_bare_number_is_the_calibration_share(self, tmp_path):
        # The minimal config writes `split: 0.7` meaning 70% calibration. Reading it as a held-out
        # fraction would silently invert the split and nothing would crash.
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        assert p.split_config.heldout_fraction == pytest.approx(0.3)

    def test_the_unwritten_blocks_take_the_story_defaults(self, tmp_path):
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        assert p.split_config.seed == 42
        assert p.split_config.group_by is None

    def test_a_bare_candidate_name_defaults_to_higher_is_better(self, tmp_path):
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        clip = p.candidate_list[0]
        assert clip.higher_is_better is True


def test_a_candidate_can_read_its_scores_from_a_file():
    config = cfg.parse({"images": "./images", "candidates": [
        {"name": "mymetric", "scores": "./scores/m.csv", "higher_is_better": False},
    ]})
    [candidate] = config.candidate_list
    assert candidate.scores == Path("scores/m.csv")
    assert candidate.higher_is_better is False


def test_image_project_paths_are_relative_to_the_project(tmp_path):
    path = write(tmp_path, """
images: ./images
metadata: ./metadata.csv
candidates: [clip, dino, siglip]
""")
    config = cfg.load(path)

    assert config.images == Path("images")
    assert config.metadata == Path("metadata.csv")
    assert [candidate.name for candidate in config.candidate_list] == ["clip", "dino", "siglip"]


class TestTheDreamBenchFile:
    """The richest experiment the schema must express, in the same schema."""

    def test_it_parses(self, tmp_path):
        p = cfg.load(write(tmp_path, DREAMBENCH_CONFIG))
        assert p.project == "dreambench-concept"

    def test_the_grouping_column_survives(self, tmp_path):
        p = cfg.load(write(tmp_path, DREAMBENCH_CONFIG))
        assert p.split_config.group_by == "reference"

    def test_a_candidate_carries_its_direction_and_its_blind_spot(self, tmp_path):
        c = cfg.load(write(tmp_path, DREAMBENCH_CONFIG)).candidate_list[0]
        assert c.higher_is_better is True
        assert "Blind to the prompt" in c.misses


class TestValidationSaysWhatToFix:
    def test_a_missing_file_names_the_command_that_writes_one(self, tmp_path):
        with pytest.raises(cfg.ConfigError, match="lensguard init"):
            cfg.load(tmp_path / cfg.CONFIG_FILENAME)

    def test_broken_yaml_is_reported_as_yaml_not_as_a_schema_error(self, tmp_path):
        with pytest.raises(cfg.ConfigError, match="not valid YAML"):
            cfg.load(write(tmp_path, "images: ./x\n  bad: [indent\n"))

    def test_an_empty_file_is_not_an_empty_project(self, tmp_path):
        with pytest.raises(cfg.ConfigError, match="empty"):
            cfg.load(write(tmp_path, "\n"))

    def test_a_project_with_nowhere_to_read_images_is_refused(self, tmp_path):
        with pytest.raises(cfg.ConfigError, match="images"):
            cfg.load(write(tmp_path, "sample: 150\n"))

    def test_every_problem_is_reported_at_once(self, tmp_path):
        """Someone fixing a config should not run the command five times to find five typos."""
        with pytest.raises(cfg.ConfigError) as exc:
            cfg.load(write(tmp_path, "images: ./x\nsample: -4\nsplit: 3.0\n"))
        message = str(exc.value)
        assert "sample" in message and "split" in message

    def test_an_unknown_key_is_refused_rather_than_ignored(self, tmp_path):
        # A silently ignored `canditates:` is a config that does nothing and says nothing.
        with pytest.raises(cfg.ConfigError, match="canditates"):
            cfg.load(write(tmp_path, "images: ./x\ncanditates: [clip]\n"))

    @pytest.mark.parametrize(("key", "setting"), [
        ("labels", "labels: {type: verdict}"),
        ("dataset", "dataset: {source: import, path: corpus.csv}"),
        ("description", "description: sample"),
        ("column", "candidates: [{name: clip, column: clip_score}]"),
    ])
    def test_unused_settings_are_refused_by_name(self, tmp_path, key, setting):
        with pytest.raises(cfg.ConfigError, match=key) as exc:
            cfg.load(write(tmp_path, f"images: ./images\n{setting}\n"))
        if key == "column":
            assert "candidates.0.column:" in str(exc.value)
            assert "valid string" not in str(exc.value)

    def test_a_rating_that_is_not_a_number_is_named_without_internals(self, tmp_path):
        """Pydantic marks a wrong key with `[key]`, which appears nowhere in the file."""
        judge = "candidates: [{name: 'ollama:a:b', ratings: {good: Fine.}}]"
        with pytest.raises(cfg.ConfigError) as exc:
            cfg.load(write(tmp_path, f"images: ./x\n{judge}\n"))
        assert "candidates.0.ratings.good: Input should be a valid integer" in str(exc.value)

    def test_a_held_out_fraction_outside_the_open_unit_interval_is_refused(self, tmp_path):
        for bad in ("0.0", "1.0", "1.5"):
            with pytest.raises(cfg.ConfigError, match="heldout_fraction"):
                cfg.load(write(tmp_path, f"images: ./x\nsplit:\n  heldout_fraction: {bad}\n"))


class TestFindingTheConfig:
    def test_it_finds_the_config_in_the_project_directory(self, tmp_path):
        write(tmp_path, STORY_CONFIG)
        assert cfg.find(tmp_path).name == cfg.CONFIG_FILENAME

    def test_it_does_not_search_upwards(self, tmp_path):
        """A command must never silently adopt a parent directory's project."""
        write(tmp_path, STORY_CONFIG)
        nested = tmp_path / "subdir"
        nested.mkdir()
        assert cfg.find(nested) is None

    def test_a_union_field_reports_one_line_naming_the_key(self, tmp_path):
        """`split` accepts a number or a block, so pydantic reports one error per branch.

        Unfixed, a single mistake surfaces as `split.constrained-float` and `split.Split`
        — two lines of internal jargon for one typo, in the file a first-time user meets.
        """
        with pytest.raises(cfg.ConfigError) as exc:
            cfg.load(write(tmp_path, "images: ./x\nsplit: 3.0\n"))
        message = str(exc.value)
        assert message.count("split") == 1, message
        assert "constrained-float" not in message
        assert "Split" not in message
