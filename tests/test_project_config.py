"""`lensguard.yaml` — the hand-authored project config.

Two files matter more than any single field, and both are asserted verbatim below: the
nine-line one from `docs/oss/00-the-story.md`, which is the product's whole argument for
having no setup screens, and the DreamBench++ one from `docs/oss/label-model-design.md`,
which is the richest thing the schema has to express. If either stops parsing, a document
and the code have diverged.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lensguard import project as cfg

REPO_ROOT = Path(__file__).parents[1]

# Verbatim from docs/oss/00-the-story.md, 15:53. Do not "tidy" it — its shape is the claim.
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

# Condensed from docs/oss/label-model-design.md — the config a benchmark team would write.
DREAMBENCH_CONFIG = """
project: dreambench-concept
description: >
  Which reference-identity metric best predicts human concept-preservation judgement?

dataset:
  source: import
  path: corpus.csv

labels:
  provenance: imported
  type: rating
  dimension: concept_preservation
  scale: [0, 4]
  binarise:
    accept_when: "rating >= 3"
  failure_tags: []

split:
  group_by: reference
  heldout_fraction: 0.3
  seed: 42

candidates:
  - name: clip-i
    column: clipi_score
    higher_is_better: true
    measures: "Does the output keep the reference subject's identity?"
    misses: "Blind to the prompt."
"""


def write(tmp_path, text: str):
    path = tmp_path / cfg.CONFIG_FILENAME
    path.write_text(text)
    return path


class TestTheNineLineFile:
    """The minimal config must stay minimal — that compactness is a product claim."""

    def test_it_parses_with_nothing_added(self, tmp_path):
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        assert p.images.name == "images"
        assert p.sample == 150
        assert [c.name for c in p.candidate_list] == ["clip", "dino", "siglip"]

    def test_split_as_a_bare_number_is_the_calibration_share(self, tmp_path):
        # The story writes `split: 0.7` meaning 70% calibration. Reading it as a held-out
        # fraction would silently invert the split and nothing would crash.
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        assert p.split_config.heldout_fraction == pytest.approx(0.3)

    def test_the_unwritten_blocks_take_the_story_defaults(self, tmp_path):
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        assert p.labels.type == "verdict"
        assert p.labels.provenance == "studio"
        assert p.labels.failure_tags is None, (
            "absent is not the same as declared-empty: None means offer the built-in "
            "suggestions, [] means this project's rejections carry no reason"
        )
        assert p.split_config.seed == 42
        assert p.split_config.group_by is None

    def test_a_bare_candidate_name_needs_no_column(self, tmp_path):
        p = cfg.load(write(tmp_path, STORY_CONFIG))
        clip = p.candidate_list[0]
        assert clip.column is None
        assert clip.higher_is_better is True


def test_the_public_img2img_template_parses():
    """A published template that LensGuard rejects is worse than no template."""
    config = cfg.load(REPO_ROOT / "examples" / "img2img-project" / cfg.CONFIG_FILENAME)

    assert config.images == Path("images")
    assert [candidate.name for candidate in config.candidate_list] == ["clip", "dino", "siglip"]


class TestTheDreamBenchFile:
    """The richest experiment the schema must express, in the same schema."""

    def test_it_parses(self, tmp_path):
        p = cfg.load(write(tmp_path, DREAMBENCH_CONFIG))
        assert p.project == "dreambench-concept"
        assert p.dataset.source == "import"
        assert p.labels.type == "rating"
        assert p.labels.scale == (0, 4)
        assert p.labels.binarise.accept_when == "rating >= 3"

    def test_an_empty_tag_list_is_a_declaration_not_an_omission(self, tmp_path):
        # A rating carries no reason, so the Failure pool has nothing to group. Saying so
        # in the config is what makes the empty pool principled rather than broken.
        p = cfg.load(write(tmp_path, DREAMBENCH_CONFIG))
        assert p.labels.failure_tags == []

    def test_the_grouping_column_survives(self, tmp_path):
        p = cfg.load(write(tmp_path, DREAMBENCH_CONFIG))
        assert p.split_config.group_by == "reference"

    def test_a_candidate_carries_its_direction_and_its_blind_spot(self, tmp_path):
        c = cfg.load(write(tmp_path, DREAMBENCH_CONFIG)).candidate_list[0]
        assert c.column == "clipi_score"
        assert c.higher_is_better is True
        assert "Blind to the prompt" in c.misses


class TestValidationSaysWhatToFix:
    def test_a_missing_file_names_the_command_that_writes_one(self, tmp_path):
        with pytest.raises(cfg.ConfigError, match="init --example"):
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

    def test_a_rating_project_must_declare_how_it_binarises(self, tmp_path):
        with pytest.raises(cfg.ConfigError, match="binarise"):
            cfg.load(write(tmp_path, "images: ./x\nlabels:\n  type: rating\n"))

    def test_a_verdict_project_may_not_declare_a_binarisation(self, tmp_path):
        # It would be read by nothing, and a rule that looks pre-registered but is inert
        # is worse than no rule.
        bad = "images: ./x\nlabels:\n  type: verdict\n  binarise:\n    accept_when: 'r >= 3'\n"
        with pytest.raises(cfg.ConfigError, match="binarise"):
            cfg.load(write(tmp_path, bad))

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
