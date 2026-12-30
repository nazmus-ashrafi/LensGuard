"""Candidate availability — the check that runs before anyone labels anything.

These tests are deliberately indifferent to whether the `[metrics]` extra is installed in
the environment running them: each one asserts on the *shape* of the answer, or drives the
detector with a module name whose presence is certain either way. A test that only passed
on a developer's fully-provisioned machine would be worthless for the case that matters —
the stranger with a bare install.
"""

from __future__ import annotations

import sys

import pytest
from typer.testing import CliRunner

from lensguard.candidates import availability, registry
from lensguard.cli import main
from lensguard.ledger import db, store
from tests.test_prepare import build


class TestKnownCandidates:
    def test_metrics_report_the_metrics_extra(self):
        (result,) = availability.check(["clip"])
        assert result.known
        assert result.extra == "metrics"

    def test_lpips_needs_its_own_package_as_well_as_torch(self):
        (result,) = availability.check(["lpips"])
        # Missing is a subset of what lpips requires — which of the two is absent depends on
        # the environment, and asserting on that would make the test environment-specific.
        assert set(result.missing) <= {"torch", "lpips"}

    def test_ollama_needs_no_extra_at_all(self):
        """The principle this pins: the default local judge installs nothing.

        Ollama must work on a bare install because that is what makes local-first
        structural rather than aspirational.
        """
        (result,) = availability.check(["ollama:llava"])
        assert result.known
        assert result.extra == ""
        assert result.missing == (), "nothing to install for a local judge"

    def test_ollama_is_known_implemented_and_runnable(self):
        """🔴 The three-way distinction, and why it is not one boolean.

        A judge passes the extras check (it needs none) and the weight pre-fetch (it has no
        weights). The implementation flag must therefore tell the truth: prepare can accept
        Ollama only once Candidate.score has a real dispatch path.
        """
        (result,) = availability.check(["ollama:llava"])
        assert result.known is True, "calling it unknown would be a lie — we know what it is"
        assert result.implemented is True
        assert result.usable is True

    def test_the_three_reasons_are_distinguishable(self, monkeypatch):
        monkeypatch.setitem(registry._JUDGE_PROVIDERS, "pending", ("", (), 0.0))
        known, unimplemented, absent = (
            availability.check(["clip"])[0],
            availability.check(["pending:model"])[0],
            availability.check(["nonsense"])[0],
        )
        assert (known.known, known.implemented) == (True, True)
        assert (unimplemented.known, unimplemented.implemented) == (True, False)
        assert (absent.known, absent.implemented) == (False, False)

    def test_prepare_lists_only_supported_judges(self, capsys):
        from lensguard.cli.main import _report_availability

        assert _report_availability(["openai:gpt-4o-mini"]) is False
        output = capsys.readouterr().out
        assert "unknown candidate(s): openai:gpt-4o-mini" in output
        assert "ollama:<model>" in output
        assert "openai:<model>" not in output

    def test_an_unknown_name_points_to_a_scores_file(self, capsys):
        from lensguard.cli.main import _report_availability

        assert _report_availability(["metric_x"]) is False
        output = capsys.readouterr().out
        assert "unknown candidate(s): metric_x. Nothing has been frozen." in output
        assert "`scores:` with a CSV of filename,score and `higher_is_better`" in output

    def test_missing_packages_are_named_with_the_python_that_lacks_them(self, capsys, monkeypatch):
        """With two environments, the active one can be the one without the packages."""
        monkeypatch.setattr(availability, "_installed", lambda module: module != "torch")

        assert main._report_availability(["dino", "lpips"]) is False
        output = capsys.readouterr().out
        assert "Missing packages for dino, lpips: torch\n" in output
        assert f"Python in use: {sys.executable}\n" in output
        assert 'pip install "lensguard[metrics]"' in output

    def test_order_is_preserved(self):
        names = ["dino", "ollama:llava", "clip"]
        assert [r.candidate for r in availability.check(names)] == names


class TestUnknownCandidates:
    def test_a_typo_is_reported_not_raised(self):
        (result,) = availability.check(["clop"])
        assert not result.known
        assert not result.usable, "an unknown candidate must never look runnable"

    def test_a_bare_provider_without_a_model_is_unknown(self):
        (result,) = availability.check(["ollama"])
        assert not result.known

    def test_an_unknown_provider_is_unknown(self):
        (result,) = availability.check(["anthropic:claude"])
        assert not result.known


class TestTheInstallHint:
    def test_nothing_missing_gives_no_hint(self):
        assert availability.install_hint(availability.check(["ollama:llava"])) is None

    def test_a_repeated_extra_is_named_once(self):
        results = [
            availability.Availability("clip", known=True, implemented=True, extra="metrics", missing=("torch",)),
            availability.Availability("dino", known=True, implemented=True, extra="metrics", missing=("torch",)),
        ]
        assert availability.install_hint(results) == 'pip install "lensguard[metrics]"'

    def test_an_unknown_candidate_contributes_no_hint(self):
        results = availability.check(["clop"])
        assert availability.install_hint(results) is None, (
            "no pip command fixes a typo; prepare must report it as unknown instead"
        )

    def test_the_hint_is_quoted_for_shells_that_glob_brackets(self):
        results = [
            availability.Availability("clip", known=True, implemented=True, extra="metrics", missing=("torch",))
        ]
        hint = availability.install_hint(results)
        assert hint is not None and hint.count('"') == 2, (
            "zsh treats unquoted brackets as a glob and fails — an unquoted hint is a hint "
            "that does not work when pasted"
        )


class TestDetectionDoesNotImport:
    def test_a_present_module_is_detected(self):
        assert availability._installed("json")

    def test_an_absent_module_is_detected(self):
        assert not availability._installed("definitely_not_a_real_module_xyz")

    def test_detection_does_not_execute_the_module(self):
        import sys

        sys.modules.pop("wave", None)  # stdlib, unimported by this suite
        assert availability._installed("wave")
        assert "wave" not in sys.modules, (
            "find_spec resolves without executing; importing torch to ask whether torch is "
            "installed would cost the seconds this check exists to save"
        )


@pytest.mark.parametrize(("declared", "messages"), [
    ("clip", ["clip", 'pip install "lensguard[metrics]"']),
    ("clp", ["unknown candidate(s): clp. Nothing has been frozen.", "Known: clip"]),
])
def test_prepare_stops_before_the_freeze(tmp_path, monkeypatch, declared, messages):
    build(tmp_path, {f"{i}.png": f"prompt {i}" for i in range(6)})
    (tmp_path / "lensguard.yaml").write_text(
        f"images: images\nmetadata: metadata.csv\ncandidates: [{declared}]\n", encoding="utf-8"
    )
    monkeypatch.setattr(availability, "_installed", lambda module: False)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 1, result.output
    for message in messages:
        assert message in result.output
    assert "Split frozen" not in result.output
    ledger = tmp_path / db.DB_FILENAME
    if ledger.exists():
        with db.open_ledger(ledger) as conn:
            assert store.workflow(conn) is None and not store.counts(conn)["samples"]
