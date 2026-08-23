"""The frozen artifact and the six-line public API.

`Gate` is the only part of this product that runs inside somebody else's pipeline, so its
failure modes have to be loud. The cases below are the ones where a quiet answer would be
worse than an exception: a stale artifact from another version, an artifact recording that
nothing worked, and an image the chosen candidate never scored.
"""

from __future__ import annotations

import json

import pytest

from lensguard.core.artifact import ARTIFACT_VERSION, ArtifactError, Gate, write


def payload(**overrides) -> dict:
    base = {
        "artifact_version": ARTIFACT_VERSION,
        "derived_at": "2026-07-23T12:00:00+00:00",
        "corpus": {"calibration": 69, "heldout": 28},
        "chosen": {
            "candidate": "dino",
            "model_snapshot": "facebook/dino-vits16@abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd",
            "threshold": 0.7158,
            "higher_is_better": True,
            "youden_j": 0.61,
            "j_low": 0.38,
            "j_high": 0.78,
            "enforceable": True,
            "caveat": None,
        },
    }
    base.update(overrides)
    return base


@pytest.fixture
def artifact_file(tmp_path):
    path = tmp_path / "lensguard.json"
    path.write_text(json.dumps(payload()), encoding="utf-8")
    return path


class TestCheck:
    def test_a_score_above_the_threshold_passes(self, artifact_file):
        assert Gate.load(artifact_file).check({"dino": 0.9}) == "passed"

    def test_a_score_below_fails(self, artifact_file):
        assert Gate.load(artifact_file).check({"dino": 0.1}) == "failed"

    def test_exactly_at_the_threshold_passes(self, artifact_file):
        assert Gate.load(artifact_file).check({"dino": 0.7158}) == "passed", (
            "the boundary rule must match the one the threshold was fitted under"
        )

    def test_a_missing_score_is_reported_not_failed(self, artifact_file):
        assert Gate.load(artifact_file).check({"clip": 0.9}) == "not_scored", (
            "failing an unscored image would route it to review while claiming the gate "
            "judged it — a verdict nobody computed"
        )

    def test_other_candidates_scores_are_ignored(self, artifact_file):
        assert Gate.load(artifact_file).check({"dino": 0.9, "clip": 0.0}) == "passed"


class TestLoad:
    def test_provenance_travels_with_the_threshold(self, artifact_file):
        gate = Gate.load(artifact_file)
        assert gate.candidate == "dino"
        assert gate.model_snapshot == (
            "facebook/dino-vits16@abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd"
        )
        assert (gate.n_calibration, gate.n_heldout) == (69, 28)
        assert gate.derived_at.startswith("2026-07-23")

    def test_a_missing_file_says_what_to_run(self, tmp_path):
        with pytest.raises(ArtifactError, match="bake-off"):
            Gate.load(tmp_path / "nope.json")

    def test_an_artifact_from_another_version_is_refused(self, tmp_path):
        path = tmp_path / "old.json"
        path.write_text(json.dumps(payload(artifact_version=999)), encoding="utf-8")
        with pytest.raises(ArtifactError, match="different version"):
            Gate.load(path)

    def test_malformed_json_names_the_file(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ArtifactError, match="not valid JSON"):
            Gate.load(path)

    def test_an_artifact_where_nothing_beat_chance_refuses_to_load(self, tmp_path):
        """The most important failure in this file.

        Handing back a gate built on a candidate that failed validation would let a coin
        flip into somebody's pipeline wearing this product's authority.
        """
        path = tmp_path / "nothing.json"
        path.write_text(json.dumps(payload(chosen=None)), encoding="utf-8")
        with pytest.raises(ArtifactError, match="finding, not a file to load"):
            Gate.load(path)

    def test_an_older_artifact_without_a_snapshot_still_loads(self, tmp_path):
        chosen = dict(payload()["chosen"])
        del chosen["model_snapshot"]
        path = tmp_path / "old.json"
        path.write_text(json.dumps(payload(chosen=chosen)), encoding="utf-8")
        assert Gate.load(path).model_snapshot is None


class TestWrite:
    def test_it_refuses_to_overwrite_a_frozen_result(self, tmp_path):
        path = tmp_path / "lensguard.json"
        write(path, payload())
        with pytest.raises(ArtifactError, match="frozen evidence"):
            write(path, payload())

    def test_force_overwrites_deliberately(self, tmp_path):
        path = tmp_path / "lensguard.json"
        write(path, payload())
        write(path, payload(derived_at="2026-08-01T00:00:00+00:00"), force=True)
        assert json.loads(path.read_text())["derived_at"].startswith("2026-08")

    def test_a_written_artifact_round_trips(self, tmp_path):
        path = tmp_path / "lensguard.json"
        write(path, payload())
        assert Gate.load(path).threshold == 0.7158


class TestDirection:
    """A gate evaluated in the wrong direction passes exactly what it should block.

    The artifact carries `higher_is_better` alongside the threshold so a distance metric
    like LPIPS is enforced correctly inside a user's own pipeline — the one place this
    product runs where nobody is watching.
    """

    def distance_gate(self, tmp_path):
        path = tmp_path / "lpips.json"
        chosen = {
            "candidate": "lpips",
            "threshold": 0.30,
            "higher_is_better": False,
            "youden_j": 0.7,
            "j_low": 0.5,
            "j_high": 0.85,
            "enforceable": True,
            "caveat": None,
        }
        path.write_text(json.dumps(payload(chosen=chosen)), encoding="utf-8")
        return Gate.load(path)

    def test_a_low_distance_passes(self, tmp_path):
        assert self.distance_gate(tmp_path).check({"lpips": 0.05}) == "passed"

    def test_a_high_distance_fails(self, tmp_path):
        assert self.distance_gate(tmp_path).check({"lpips": 0.90}) == "failed"

    def test_exactly_at_the_threshold_passes_either_direction(self, tmp_path):
        assert self.distance_gate(tmp_path).check({"lpips": 0.30}) == "passed"

    def test_an_older_artifact_without_the_field_defaults_to_higher_is_better(self, tmp_path):
        chosen = dict(payload()["chosen"])
        del chosen["higher_is_better"]
        path = tmp_path / "old.json"
        path.write_text(json.dumps(payload(chosen=chosen)), encoding="utf-8")
        gate = Gate.load(path)
        assert gate.higher_is_better is True
        assert gate.check({"dino": 0.9}) == "passed"
