"""The bake-off: the cached-run guard, the held-out lock, and the whole loop.

The guard's correctness is the interesting part. Identical inputs must return the frozen
result; changed inputs must be refused once held-out has been evaluated. A coarse hash could
serve a stale number as current, while a missing lock could quietly turn the final exam into
more fitting data. Both failures corrupt the one number this product exists to protect.
"""

from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import PackageNotFoundError, version

import pytest
from click import unstyle
from PIL import Image
from typer.testing import CliRunner

from lensguard import Gate
from lensguard.candidates import registry
from lensguard.cli import bakeoff, inputs, main
from lensguard.cli.main import app
from lensguard.core import artifact, deployment
from lensguard.ledger import db, store
from tests.test_prepare import build, verdict_project


@pytest.fixture
def project(tmp_path):
    yield from make_project(tmp_path, ["good", "noise"])


def make_project(tmp_path, order):
    """A tiny but genuinely separable corpus, labelled and split."""
    with db.open_ledger(tmp_path / "lensguard.db") as conn:
        store.set_project(conn, "test")
        store.record_inputs(conn, inputs.capture(
            tmp_path, [], order, workflow="imported", config=None,
        ))
        for i in range(12):
            split = "calibration" if i < 8 else "heldout"
            accept = i % 2 == 0
            sid = f"s{i}"
            store.add_sample(conn, sid, split, f"images/{sid}.png", prompt="p")
            store.add_score(conn, sid, "good", 0.9 if accept else 0.1)
            store.add_score(conn, sid, "noise", 0.5)
            store.add_label(conn, sid, "accept" if accept else "reject", provenance=store.STUDIO, scores_were_blind=True)
        conn.commit()
        yield conn, tmp_path


def test_one_full_calibration_curve_per_candidate_and_no_heldout_sweep(project, monkeypatch):
    from sklearn import metrics

    conn, _ = project
    original = metrics.roc_curve
    sweeps = []

    def record_curve(actual, scores, **kwargs):
        sweeps.append((len(scores), kwargs["drop_intermediate"]))
        return original(actual, scores, **kwargs)

    monkeypatch.setattr(metrics, "roc_curve", record_curve)
    report = bakeoff.build_report(conn)
    assert sweeps == [(8, False), (8, False)]
    for entry in report["leaderboard"]:
        roc = entry["roc"]
        assert roc["fitted"]["threshold"] in [p["threshold"] for p in roc["curve"]]
        assert roc["heldout"]["tpr"] == entry["heldout"]["sensitivity"]


def test_the_frozen_file_names_its_interval_method(project):
    conn, root = project
    assert bakeoff.build_report(conn)["interval_method"] == (
        "Wilson score square-and-add with continuity correction (Newcombe 1998, method 11)"
    )


def test_researcher_facing_warnings_are_not_printed(project, capsys):
    # Verdict provenance and calibration behaviour are facts for Methods, not warnings
    # that second-guess the researcher. Printing must not change the frozen report either.
    conn, root = project
    report = bakeoff.build_report(conn)
    report["corpus"].update(label_provenance="imported", all_labels_blind=False)
    original = json.dumps(report)
    main._print_report(report, status="frozen", out=root / "lensguard.json")
    out = " ".join(capsys.readouterr().out.split())
    for retired in ("verify", "score visible", "calibration image", "J = 0"):
        assert retired not in out
    assert json.dumps(report) == original


def test_report_groups_only_identical_score_sources(project, capsys):
    conn, root = project
    conn.execute("UPDATE scores SET origin='imported', source='Lab A'")
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json")
    assert capsys.readouterr().out.count("Imported · Lab A") == 1

    conn.execute("UPDATE scores SET source='Lab B' WHERE candidate='noise'")
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json")
    lines = capsys.readouterr().out.splitlines()
    for candidate, source in (("good", "Lab A"), ("noise", "Lab B")):
        index = next(i for i, line in enumerate(lines) if line.startswith(f"  {candidate} "))
        assert lines[index + 1].strip() == f"Imported · {source}"


def test_a_grouped_split_is_stated_as_a_fact_without_the_interval_caveat(project, capsys):
    conn, root = project
    report = bakeoff.build_report(conn)
    report["corpus"]["split_freeze"] = {
        "group_by": "photo", "units": 179, "groups": 116, "grouped": True, "seed": 42,
    }
    main._print_report(report, status="frozen", out=root / "lensguard.json")
    out = capsys.readouterr().out
    assert "  Split grouped by the column `photo`: 179 images in 116 groups." in out
    assert "too narrow" not in out


def test_long_candidate_names_keep_the_report_aligned(project, capsys):
    conn, root = project
    name = "ollama:qwen3.5:4b"
    conn.execute("UPDATE scores SET candidate=? WHERE candidate='good'", (name,))
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json")
    lines = capsys.readouterr().out.splitlines()
    header = next(line for line in lines if "held-out J" in line)
    for metric in (name, "noise"):
        row = next(line for line in lines if line.startswith(f"  {metric} "))
        assert row.index("(") == header.index("95% CI")


def add_heldout_samples(conn, stop):
    for i in range(12, stop):
        accept = i % 2 == 0
        store.add_sample(conn, f"s{i}", "heldout", f"images/s{i}.png", prompt="p")
        store.add_score(conn, f"s{i}", "good", 0.9 if accept else 0.1)
        store.add_score(conn, f"s{i}", "noise", 0.5)
        store.add_label(conn, f"s{i}", "accept" if accept else "reject",
                        provenance=store.STUDIO, scores_were_blind=True)


@pytest.mark.parametrize("stop", [20, 80])
def test_the_report_lists_intervals_above_zero_and_chooses_nothing(project, capsys, stop):
    # 🔴 One candidate clearly beats chance and the other does not. The report still
    # chooses nothing: a gate is the researcher's explicit choice, made in Studio.
    conn, root = project
    add_heldout_samples(conn, stop)
    report = bakeoff.build_report(conn)
    assert "chosen" not in report
    assert report["honesty"] == {"no_candidate_beat_chance": False}
    assert all("ties_with" not in row for row in report["leaderboard"])
    assert "overstate" in report["methods"]["selection"]
    for status in ("frozen", "unchanged"):
        main._print_report(report, status=status, out=root / "lensguard.json")
        out = " ".join(capsys.readouterr().out.split())
        assert "CI above 0" in out and "CI includes 0" in out
        assert "Held-out CI above 0: good. Create a gate in Studio" in out
        for retired in ("✓", "overlap", "automatic", "highest J"):
            assert retired not in out


def test_no_gate_describes_observed_intervals(project, capsys):
    conn, root = project
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json")
    text = " ".join(capsys.readouterr().out.split())
    assert "No held-out CI lies above 0. Further evaluation requires a new project" in text
    assert "no better than chance" not in text
    assert "Create a gate" not in text


def rows_of(conn):
    return (
        store.rows_for_split(conn, "calibration"),
        store.rows_for_split(conn, "heldout"),
    )


def test_conflicting_sources_stop_before_the_holdout_is_spent(project):
    conn, root = project
    conn.execute("UPDATE scores SET origin='imported', source='Lab A'")
    conn.execute("UPDATE scores SET source='Lab B' WHERE sample_id='s0'")
    with pytest.raises(RuntimeError, match="source"):
        bakeoff.run(conn, root)
    assert not store.holdout_queries(conn)
    assert not (root / "lensguard.json").exists()


def test_frozen_sources_are_part_of_the_cache_identity(project):
    conn, root = project
    conn.execute("UPDATE scores SET origin='imported', source='Lab A'")
    out = root / "lensguard.json"
    report, _ = bakeoff.run(conn, root)
    frozen = json.loads(out.read_text(encoding="utf-8"))
    assert frozen["score_provenance"]["good"] == {"origin": "imported", "source": "Lab A"}
    assert report == frozen
    conn.execute("UPDATE scores SET source='Lab B'")
    with pytest.raises(RuntimeError, match="already been evaluated"):
        bakeoff.run(conn, root)
    assert len(store.holdout_queries(conn)) == 1
    assert json.loads(out.read_text(encoding="utf-8")) == frozen


class TestInputsHash:
    def test_identical_inputs_hash_identically(self, project):
        conn, _ = project
        cal, ho = rows_of(conn)
        assert bakeoff.inputs_hash(cal, ho, ["good"]) == bakeoff.inputs_hash(cal, ho, ["good"])

    def test_row_order_does_not_matter(self, project):
        conn, _ = project
        cal, ho = rows_of(conn)
        assert bakeoff.inputs_hash(cal, ho, ["good"]) == bakeoff.inputs_hash(
            list(reversed(cal)), list(reversed(ho)), ["good"]
        )

    def test_changing_one_label_changes_the_hash(self, project):
        conn, _ = project
        cal, ho = rows_of(conn)
        before = bakeoff.inputs_hash(cal, ho, ["good"])
        store.add_label(conn, "s0", "reject", provenance=store.STUDIO, scores_were_blind=True)
        conn.commit()
        cal2, ho2 = rows_of(conn)
        assert bakeoff.inputs_hash(cal2, ho2, ["good"]) != before, (
            "relabelling one image genuinely changes the answer; a guard that missed it "
            "would serve a stale number as current"
        )

    def test_changing_one_score_changes_the_hash(self, project):
        conn, _ = project
        cal, ho = rows_of(conn)
        before = bakeoff.inputs_hash(cal, ho, ["good"])
        store.add_score(conn, "s0", "good", 0.42)
        conn.commit()
        cal2, ho2 = rows_of(conn)
        assert bakeoff.inputs_hash(cal2, ho2, ["good"]) != before

    def test_adding_a_candidate_changes_the_hash(self, project):
        conn, _ = project
        cal, ho = rows_of(conn)
        assert bakeoff.inputs_hash(cal, ho, ["good"]) != bakeoff.inputs_hash(
            cal, ho, ["good", "noise"]
        )

    def test_changing_a_model_revision_changes_the_hash(self, project):
        conn, _ = project
        cal, ho = rows_of(conn)
        before = bakeoff.inputs_hash(
            cal,
            ho,
            ["clip"],
            model_snapshots={"clip": "model@first-revision"},
        )
        assert bakeoff.inputs_hash(
            cal,
            ho,
            ["clip"],
            model_snapshots={"clip": "model@different-revision"},
        ) != before


class TestConfirmation:
    def test_missing_verdicts_stop_before_scoring(self, tmp_path, monkeypatch):
        from lensguard.cli import prepare
        from tests.test_prepare import config, duck_corpus

        duck_corpus(tmp_path, prompts=4, per_prompt=1)
        (tmp_path / "lensguard.yaml").write_text("images: images\nmetadata: metadata.csv\n", encoding="utf-8")
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            prepare.prepare(conn, config(), project_root=tmp_path)
            store.add_label(conn, "p00_0", "accept", provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
        calls = []
        monkeypatch.setattr(main, "_score_corpus", lambda *_: calls.append(True))
        result = CliRunner().invoke(app, ["bake-off", str(tmp_path)])
        assert not calls
        assert result.exit_code == 1
        assert "3 images" in result.output and "lensguard label" in result.output
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert store.label_lock_reason(conn) is None

    @pytest.mark.parametrize("answer", ["n\n", "\n"])
    def test_no_or_default_aborts_without_writing(self, project, monkeypatch, answer):
        conn, root = project
        monkeypatch.setattr(main, "_interactive", lambda: True)
        result = CliRunner().invoke(app, ["bake-off", str(root)], input=answer)
        assert "Proceed? [y/N]" in result.output
        assert result.exit_code != 0
        assert "Studio" not in result.output
        assert not store.holdout_queries(conn)
        assert not (root / "lensguard.json").exists()

    def test_noninteractive_input_requires_explicit_consent(self, project):
        conn, root = project
        result = CliRunner().invoke(app, ["bake-off", str(root)], input="y\n")
        assert result.exit_code == 1 and "--yes" in result.output
        assert not store.holdout_queries(conn)

    def test_yes_skips_prompt_but_explains_the_lock(self, project):
        conn, root = project
        result = CliRunner().invoke(app, ["bake-off", str(root), "--yes"])
        assert result.exit_code == 0
        assert "Proceed?" not in result.output
        assert "Open Studio" not in result.output
        assert "lensguard studio" in result.output
        assert "once" in result.output and "lock" in result.output
        assert len(store.holdout_queries(conn)) == 1


class TestScoringStops:
    def test_a_pass_that_cannot_finish_adds_no_message_of_its_own(self, tmp_path, monkeypatch):
        from lensguard.cli import prepare
        from tests.test_prepare import config, duck_corpus

        duck_corpus(tmp_path, prompts=12, per_prompt=1)
        (tmp_path / "lensguard.yaml").write_text("images: images\nmetadata: metadata.csv\n", encoding="utf-8")
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            prepare.prepare(conn, config(), project_root=tmp_path)
            for split in store.SPLITS:
                rows = conn.execute("SELECT sample_id FROM samples WHERE split = ?", (split,))
                for i, row in enumerate(rows.fetchall()):
                    store.add_label(conn, row["sample_id"], "accept" if i % 2 else "reject",
                                    provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
        # `_score_corpus` has already printed its reason when it returns False.
        monkeypatch.setattr(main, "_score_corpus", lambda *_: False)
        result = CliRunner().invoke(app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 1
        assert "✗" not in result.output
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert not store.holdout_queries(conn)
        assert not (tmp_path / "lensguard.json").exists()


class TestStudioOffer:
    @pytest.mark.parametrize("answer", ["y", ""])
    def test_open_saved_report_after_confirmation(self, project, monkeypatch, answer):
        conn, root = project
        opened = []
        monkeypatch.setattr(main, "_interactive", lambda: True)
        monkeypatch.setattr("lensguard.server.run.serve", lambda path, **kw: opened.append(path))
        result = CliRunner().invoke(app, ["bake-off", str(root)], input=f"y\n{answer}\n")
        assert result.exit_code == 0, result.output
        assert result.output.index("Frozen →") < result.output.index("Open Studio now? [Y/n]")
        assert opened == [root]
        assert len(store.holdout_queries(conn)) == 1

    @pytest.mark.parametrize("restore", [False, True])
    def test_decline_on_cached_report(self, project, monkeypatch, restore):
        conn, root = project
        bakeoff.run(conn, root)
        if restore:
            (root / "lensguard.json").unlink()
        monkeypatch.setattr(main, "_interactive", lambda: True)
        monkeypatch.setattr("lensguard.server.run.serve", lambda *a, **kw: pytest.fail("opened"))
        monkeypatch.chdir(root)
        result = CliRunner().invoke(app, ["bake-off"], input="n\n")
        assert result.exit_code == 0, result.output
        assert "Open Studio now?" in result.output
        assert "lensguard studio" in result.output
        assert len(store.holdout_queries(conn)) == 1

    @pytest.mark.parametrize("interactive", [True, False])
    def test_unattended_run_only_prints_command(self, project, monkeypatch, interactive):
        conn, root = project
        bakeoff.run(conn, root)
        monkeypatch.setattr(main, "_interactive", lambda: interactive)
        monkeypatch.chdir(root.parent)
        args = ["bake-off", root.name] + (["--yes"] if interactive else [])
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        assert "Open Studio" not in result.output
        assert f"lensguard studio {root.name}" in result.output

    def test_command_quotes_project_paths_with_spaces(self, project, monkeypatch):
        conn, root = project
        monkeypatch.chdir(root)
        folder = root / "my experiment"
        folder.mkdir()
        with db.open_ledger(folder / db.DB_FILENAME) as target:
            conn.backup(target)
        result = CliRunner().invoke(app, ["bake-off", folder.name, "--yes"])
        assert result.exit_code == 0, result.output
        assert "lensguard studio 'my experiment'" in result.output


class TestFrozenFile:
    def test_missing_file_is_restored_without_a_second_evaluation(self, project, monkeypatch):
        conn, root = project
        out = root / "lensguard.json"
        report, _ = bakeoff.run(conn, root)
        original = out.read_bytes()
        out.unlink()
        monkeypatch.setattr(bakeoff, "build_report", lambda *_a, **_k: pytest.fail("re-evaluated"))
        result = CliRunner().invoke(app, ["bake-off", str(root)])
        assert result.exit_code == 0
        assert out.exists(), result.output
        assert out.read_bytes() == original
        assert "restored" in result.output.lower() and "Frozen →" not in result.output
        assert store.latest_run(conn)["run_id"] == report["run_id"]
        assert len(store.holdout_queries(conn)) == 1

    def test_unchanged_file_is_never_rewritten(self, project):
        conn, root = project
        out = root / "lensguard.json"
        bakeoff.run(conn, root)
        timestamp = out.stat().st_mtime_ns
        result = CliRunner().invoke(app, ["bake-off", str(root)])
        assert result.exit_code == 0
        assert "already frozen" in result.output.lower() and "Frozen →" not in result.output
        assert out.stat().st_mtime_ns == timestamp

    @pytest.mark.parametrize("evaluated", [False, True])
    def test_existing_unrelated_file_is_preserved(self, project, evaluated):
        conn, root = project
        if evaluated:
            bakeoff.run(conn, root)
        out = root / "lensguard.json"
        out.write_text("unrelated", encoding="utf-8")
        result = CliRunner().invoke(app, ["bake-off", str(root), "--yes"])
        assert result.exit_code == 1, result.output
        assert "lensguard.json" in result.output and "refus" in result.output.lower()
        assert out.read_text(encoding="utf-8") == "unrelated"
        assert len(store.holdout_queries(conn)) == int(evaluated)


class TestTheCachedRunGuard:
    def test_project_folder_controls_input_checks_and_freezing(self, project, monkeypatch):
        _, root = project
        monkeypatch.chdir(root.parent)
        seen = []
        original = inputs.check

        def check_folder(conn, path):
            seen.append(path)
            original(conn, path)

        monkeypatch.setattr(inputs, "check", check_folder)
        result = CliRunner().invoke(app, ["bake-off", str(root), "--yes"])
        assert result.exit_code == 0, result.output
        assert seen and set(seen) == {root}
        assert (root / "lensguard.json").is_file()

    def test_a_saved_result_from_another_version_is_refused_not_served(self, project, monkeypatch):
        # Older projects are evaluated again in a new folder. Serving their stored result
        # would print an ending, and offer a Studio gate, that this version cannot honour.
        conn, root = project
        bakeoff.run(conn, root)
        run = store.latest_run(conn)
        report = json.loads(run["metrics"])
        report["artifact_version"] = 2
        conn.execute("UPDATE runs SET metrics = ? WHERE run_id = ?", (json.dumps(report), run["run_id"]))
        conn.commit()
        with pytest.raises(RuntimeError, match="new project folder"):
            bakeoff.run(conn, root)

        monkeypatch.setattr("lensguard.server.run.serve", lambda *a, **kw: pytest.fail("opened"))
        result = CliRunner().invoke(app, ["studio", str(root), "--no-browser"])
        assert result.exit_code == 1
        assert "new project folder" in " ".join(result.output.split())
        assert len(store.holdout_queries(conn)) == 1

    def test_an_unchanged_rerun_is_served_from_cache(self, project):
        conn, tmp = project
        _, cached_first = bakeoff.run(conn, tmp)
        _, cached_second = bakeoff.run(conn, tmp)
        assert cached_first == "frozen"
        assert cached_second == "unchanged"

    def test_a_cached_rerun_records_no_holdout_query(self, project):
        conn, tmp = project
        bakeoff.run(conn, tmp)
        bakeoff.run(conn, tmp)
        assert len(store.holdout_queries(conn)) == 1, (
            "a re-run that changed nothing must not count against the held-out budget — "
            "a counter that fires on innocent re-runs is noise, and noisy warnings get "
            "ignored on the day they matter"
        )

    def test_changing_a_label_after_validation_is_refused(self, project):
        conn, tmp = project
        bakeoff.run(conn, tmp)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        conn.commit()

        with pytest.raises(RuntimeError, match="held-out data has already been evaluated"):
            bakeoff.run(conn, tmp)

        assert len(store.holdout_queries(conn)) == 1

    def test_adding_a_candidate_after_validation_is_refused(self, project):
        conn, tmp = project
        bakeoff.run(conn, tmp)
        for i in range(12):
            store.add_score(conn, f"s{i}", "later", 0.9 if i % 2 == 0 else 0.1)
        conn.commit()

        with pytest.raises(RuntimeError, match="held-out data has already been evaluated"):
            bakeoff.run(conn, tmp)

        assert len(store.holdout_queries(conn)) == 1

    def test_the_public_cli_has_no_force_escape_hatch(self):
        result = CliRunner().invoke(app, ["bake-off", "--help"])

        assert result.exit_code == 0
        assert "--force" not in result.output

    def test_a_locked_cli_run_never_enters_scoring(self, project, monkeypatch):
        conn, tmp = project
        bakeoff.run(conn, tmp)

        def scoring_would_violate_the_lock(*_args, **_kwargs):
            raise AssertionError("a locked project must refuse before candidate scoring")

        monkeypatch.setattr(main, "_score_corpus", scoring_would_violate_the_lock)
        result = CliRunner().invoke(
            app,
            ["bake-off", str(tmp)],
        )

        assert result.exit_code == 0
        assert "showing the stored result" in result.output
        assert "Proceed?" not in result.output


class TestTheReport:
    def test_only_individual_candidates_are_frozen(self, project):
        conn, tmp = project
        report, _ = bakeoff.run(conn, tmp)
        rows = report["leaderboard"]
        assert [r["candidate"] for r in rows] == ["good", "noise"]
        assert all("composite" not in r and "components" not in r for r in rows)
        assert all(set(s["gate"]) == {"good", "noise"} for s in report["samples"])

    @pytest.mark.parametrize("field", ["note", "failure_tag"])
    def test_frozen_samples_omit_annotations(self, project, field):
        conn, tmp = project
        report, _ = bakeoff.run(conn, tmp)
        assert report["samples"]
        assert all(field not in row for row in report["samples"])

    def test_candidates_keep_the_configured_order_not_their_rank(self, tmp_path):
        # `noise` is configured first. Sorting by name or by held-out J would put `good` first.
        for conn, tmp in make_project(tmp_path, ["noise", "good"]):
            report, _ = bakeoff.run(conn, tmp)
        assert [r["candidate"] for r in report["leaderboard"]] == ["noise", "good"]

    def test_configured_order_comes_first_and_keeps_every_member(self):
        order = bakeoff.configured_order(["lpips", "dino", "lpips"], {"dino", "lpips", "b", "a"})
        assert order == ["lpips", "dino", "a", "b"]

    def test_a_useless_candidate_does_not_beat_chance(self, project):
        conn, tmp = project
        report, _ = bakeoff.run(conn, tmp)
        noise = next(r for r in report["leaderboard"] if r["candidate"] == "noise")
        assert not noise["heldout"]["beats_chance"]

    def test_identical_candidates_are_both_reported_and_neither_is_chosen(self, tmp_path):
        """Two identical candidates both work. The report lists both and chooses neither."""
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "tied")
            for i in range(80):
                accept = i % 2 == 0
                split = "calibration" if i < 56 else "heldout"
                sid = f"s{i}"
                store.add_sample(conn, sid, split, "i.png")
                for candidate in ("x", "y"):
                    store.add_score(conn, sid, candidate, 0.9 if accept else 0.1)
                store.add_label(
                    conn,
                    sid,
                    "accept" if accept else "reject",
                    provenance=store.STUDIO,
                    scores_were_blind=True,
                )
            conn.commit()

            report = bakeoff.build_report(conn)

        assert report["honesty"]["no_candidate_beat_chance"] is False
        assert [r["candidate"] for r in report["leaderboard"]] == ["x", "y"]
        assert all(r["heldout"]["beats_chance"] for r in report["leaderboard"])
        assert "chosen" not in report

    def test_measurement_methods_are_frozen_with_the_run(self, project, monkeypatch):
        conn, tmp = project
        bakeoff.run(conn, tmp)
        written = json.loads((tmp / "lensguard.json").read_text(encoding="utf-8"))
        methods = written["methods"]
        for package in ("numpy", "scipy", "scikit-learn"):
            assert methods["versions"][package] == version(package)
        assert "roc_curve" in methods["calibration"]
        assert "stricter" in methods["threshold"]
        assert "confusion_matrix" in methods["validation"]
        assert "wilsoncc" in methods["intervals"]
        assert methods == json.loads(store.latest_run(conn)["metrics"])["methods"]

        monkeypatch.setattr(bakeoff, "_measurement_methods", lambda: pytest.fail("reconstructed"))
        cached, status = bakeoff.run(conn, tmp)
        assert status == "unchanged"
        assert cached["methods"] == methods
        assert len(store.holdout_queries(conn)) == 1

    def test_the_artifact_is_written_and_loadable(self, project):
        conn, tmp = project
        out = tmp / "lensguard.json"
        bakeoff.run(conn, tmp)
        written = json.loads(out.read_text(encoding="utf-8"))
        assert written["artifact_version"] == 3
        assert "chosen" not in written
        assert written["lensguard_version"] == version("lensguard")
        assert written["inputs_hash"] == store.latest_run(conn)["inputs_hash"]
        assert written["inputs_hash"] == store.holdout_queries(conn)[0]["inputs_hash"]
        assert written["corpus"]["calibration"] == 8
        assert written["corpus"]["heldout"] == 4

    def test_blindness_is_carried_into_the_report(self, project):
        conn, tmp = project
        store.add_label(conn, "s0", "accept", provenance=store.STUDIO, scores_were_blind=False)
        conn.commit()
        report, _ = bakeoff.run(conn, tmp)
        assert report["corpus"]["all_labels_blind"] is False

    def test_the_labelling_order_is_carried_into_the_report(self, project):
        conn, _ = project
        assert bakeoff.build_report(conn)["corpus"]["label_order"] is None
        conn.execute("UPDATE samples SET label_position = rowid - 1")
        assert bakeoff.build_report(conn)["corpus"]["label_order"] == "random"

    @staticmethod
    def _methods(tmp_path, name="clip", origin=store.LENSGUARD, source=None):
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "environment")
            for i in range(8):
                store.add_sample(conn, f"s{i}", "calibration" if i < 4 else "heldout", "i.png")
                store.add_score(conn, f"s{i}", name, i % 2, origin=origin, source=source)
                store.add_label(conn, f"s{i}", ("reject", "accept")[i % 2],
                                provenance=store.STUDIO, scores_were_blind=True)
            return bakeoff.build_report(conn, [name], overrides={name: True})["methods"]

    def test_the_libraries_that_computed_the_scores_are_recorded(self, tmp_path, monkeypatch):
        def installed(name):
            if name in ("torch", "lpips"):
                raise PackageNotFoundError(name)
            return f"{name} 1.2"

        monkeypatch.setattr(bakeoff, "version", installed)
        assert self._methods(tmp_path)["scoring"] == {
            "torch": None, "torchvision": "torchvision 1.2", "transformers": "transformers 1.2",
            "lpips": None, "pillow": "pillow 1.2", "device": None,
        }

    @pytest.mark.parametrize("error", [ImportError, OSError])
    def test_a_torch_that_cannot_load_does_not_stop_the_report(self, tmp_path, monkeypatch, error):
        """Every score exists already, so the result does not need a working torch."""
        class Broken:
            def find_spec(self, name, path=None, target=None):
                if name == "lensguard.candidates.metrics":
                    raise error("missing native library")

        monkeypatch.setattr(bakeoff, "version", lambda name: "1.2")
        monkeypatch.delitem(sys.modules, "lensguard.candidates.metrics", raising=False)
        monkeypatch.delattr("lensguard.candidates.metrics", raising=False)
        monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
        scoring = self._methods(tmp_path)["scoring"]
        assert (scoring["torch"], scoring["device"]) == ("1.2", None)

    def test_the_processor_that_computed_the_scores_is_recorded(self, tmp_path, monkeypatch):
        pytest.importorskip("torch")
        from lensguard.config import settings

        monkeypatch.setattr(settings, "device", "cuda:1")
        scoring = self._methods(tmp_path)["scoring"]
        assert scoring["device"] == "cuda:1"
        assert scoring["torch"] == version("torch")

    @pytest.mark.parametrize("score", [
        ("clip", store.IMPORTED, "Lab"), ("ollama:vision", store.LENSGUARD),
    ])
    def test_no_libraries_are_named_for_scores_they_did_not_compute(self, tmp_path, score):
        assert "scoring" not in self._methods(tmp_path, *score)

    def test_a_builtin_model_snapshot_is_frozen_beside_its_result(self, tmp_path):
        from lensguard.candidates import registry

        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "snapshot")
            candidate = registry.get("clip")
            for i in range(80):
                accept = i % 2 == 0
                sid = f"s{i}"
                store.add_sample(
                    conn,
                    sid,
                    "calibration" if i < 56 else "heldout",
                    "i.png",
                    prompt="p",
                )
                store.add_score(
                    conn,
                    sid,
                    "clip",
                    0.9 if accept else 0.1,
                    model_snapshot=candidate.model_snapshot,
                )
                store.add_label(
                    conn,
                    sid,
                    "accept" if accept else "reject",
                    provenance=store.STUDIO,
                    scores_were_blind=True,
                )
            conn.commit()
            report = bakeoff.build_report(conn, ["clip"])

        assert report["leaderboard"][0]["model_snapshot"] == candidate.model_snapshot


class TestSplitCodes:
    """Equal codes mean the same images, whatever their names, their verdicts or the metrics."""

    def evaluate(self, root, names, *, shade=0, metric="mymetric", verdicts=("accept", "reject")):
        """Prepare, label and evaluate one different picture per name, with supplied scores."""
        root.mkdir()
        build(root, {name: f"prompt {i}" for i, name in enumerate(names)})
        for i, name in enumerate(names):
            Image.new("RGB", (4, 4), (i, shade, 0)).save(root / "images" / name)
        (root / "scores.csv").write_text(
            "filename,score\n" + "".join(f"{name},{i}\n" for i, name in enumerate(names)),
            encoding="utf-8",
        )
        (root / "lensguard.yaml").write_text(
            "images: images\nmetadata: metadata.csv\ncandidates:\n"
            f"  - name: {metric}\n    scores: scores.csv\n    higher_is_better: true\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(app, ["prepare", str(root)])
        assert result.exit_code == 0, result.output
        with db.open_ledger(root / db.DB_FILENAME) as conn, conn:
            ids = conn.execute("SELECT sample_id FROM samples ORDER BY split, sample_id").fetchall()
            for i, row in enumerate(ids):
                store.add_label(conn, row["sample_id"], verdicts[i % 2],
                                provenance=store.STUDIO, scores_were_blind=True)
        return self.bake_off(root)

    def import_and_evaluate(self, root):
        (root / "images").mkdir(parents=True)
        rows = ["sample_id,image,split,verdict,dino_score,dino_score_snapshot,dino_score_source"]
        for i in range(12):
            Image.new("RGB", (4, 4), (i, 0, 0)).save(root / "images" / f"{i}.png")
            split, verdict = "calibration" if i < 8 else "heldout", "accept" if i % 2 else "reject"
            rows.append(f"s{i},images/{i}.png,{split},{verdict},0.{i:02d},v1,Lab")
        (root / "corpus.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        result = CliRunner().invoke(app, ["import", str(root / "corpus.csv")])
        assert result.exit_code == 0, result.output
        return self.bake_off(root)

    def bake_off(self, root):
        result = CliRunner().invoke(app, ["bake-off", str(root), "--yes"])
        assert result.exit_code == 0, result.output
        return json.loads((root / artifact.DEFAULT_FILENAME).read_text(encoding="utf-8"))

    @pytest.mark.parametrize("workflow", ["prepared", "imported"])
    def test_they_can_be_recomputed_from_the_report_and_the_image_files(self, tmp_path, workflow):
        root = tmp_path / "project"
        report = (self.import_and_evaluate(root) if workflow == "imported"
                  else self.evaluate(root, [f"{i}.png" for i in range(12)]))
        expected = {}
        for split in store.SPLITS:
            digests = sorted(hashlib.sha256((root / s["image"]).read_bytes()).hexdigest()
                             for s in report["samples"] if s["split"] == split)
            text = "".join(f"{digest}\n" for digest in digests)
            expected[split] = hashlib.sha256(text.encode()).hexdigest()
        assert report["corpus"]["split_sha256"] == expected
        assert expected["calibration"] != expected["heldout"]
        assert "split_sha256" in report["methods"]["split"]

    def test_names_verdicts_and_metrics_do_not_change_them(self, tmp_path):
        one = self.evaluate(tmp_path / "one", [f"a{i:02d}.png" for i in range(12)])
        two = self.evaluate(tmp_path / "two", [f"b{i:02d}.png" for i in range(12)],
                            metric="other", verdicts=("reject", "accept"))
        assert one["corpus"]["split_sha256"] == two["corpus"]["split_sha256"]
        assert one["inputs_hash"] != two["inputs_hash"]

    def test_other_pictures_under_the_same_names_have_other_codes(self, tmp_path):
        """Numbered names and one seed give unrelated corpora the same split by name."""
        names = [f"{i:05d}.png" for i in range(12)]
        one, two = (self.evaluate(tmp_path / str(shade), names, shade=shade) for shade in (0, 1))
        assert [(s["sample_id"], s["split"]) for s in one["samples"]] == [
            (s["sample_id"], s["split"]) for s in two["samples"]]
        for split in store.SPLITS:
            assert one["corpus"]["split_sha256"][split] != two["corpus"]["split_sha256"][split]

    def test_the_order_of_the_images_does_not_count_but_their_side_does(self):
        files = {f"{i}.png": hashlib.sha256(bytes([i])).hexdigest() for i in range(12)}
        rows = [{"image": name} for name in files]
        calibration, heldout = rows[:8], rows[8:]
        code = bakeoff.split_sha256(calibration, files)
        assert bakeoff.split_sha256(calibration[::-1], files) == code
        moved = calibration.pop()
        assert bakeoff.split_sha256(calibration, files) != code
        assert bakeoff.split_sha256([*heldout, moved], files) != bakeoff.split_sha256(heldout, files)

    @pytest.mark.parametrize("manifest", [True, False])
    def test_images_that_were_never_recorded_have_none(self, project, manifest):
        """This manifest names no image. The packaged demo has no manifest at all."""
        conn, _ = project
        if not manifest:
            conn.execute("UPDATE project SET input_manifest = NULL")
        assert bakeoff.build_report(conn)["corpus"]["split_sha256"] is None

    def test_a_report_saved_without_them_is_not_rewritten(self, project):
        conn, root = project
        report, _ = bakeoff.run(conn, root)
        report["corpus"].pop("split_sha256", None)
        conn.execute("UPDATE runs SET metrics = ?", (json.dumps(report),))
        conn.commit()
        out = root / artifact.DEFAULT_FILENAME
        out.unlink()
        artifact.write(out, report)
        saved = out.read_bytes()
        again, status = bakeoff.run(conn, root)
        assert status == "unchanged" and "split_sha256" not in again["corpus"]
        assert out.read_bytes() == saved


class TestRefusals:
    def test_no_calibration_labels_is_an_error_not_an_empty_report(self, tmp_path):
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "empty")
            conn.commit()
            with pytest.raises(RuntimeError, match="calibration"):
                bakeoff.run(conn, tmp_path)

    def test_no_heldout_labels_is_an_error(self, tmp_path):
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "cal-only")
            for i in range(4):
                store.add_sample(conn, f"s{i}", "calibration", "i.png")
                store.add_score(conn, f"s{i}", "m", 0.5)
                store.add_label(conn, f"s{i}", "accept" if i % 2 else "reject",
                                provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
            with pytest.raises(RuntimeError, match="held-out"):
                bakeoff.run(conn, tmp_path)


class TestEvidenceChecksStopBeforeHeldOut:
    """A split without both verdicts, or a metric that missed an image, stops the run.

    Both would reach the Studio as a row with no result. They stop here instead, before
    held-out is read, so nothing is locked and a corrected run is still allowed.
    """

    @staticmethod
    def _ledger(
        root, *, heldout_verdicts=("accept", "reject"), missing=(), metric="other",
        prepared=False,
    ):
        with db.open_ledger(root / "lensguard.db") as conn:
            store.set_project(conn, "checks")
            if prepared:
                store.record_split_freeze(
                    conn, group_by=None, seed=0, heldout_fraction=0.2, groups=10, units=10
                )
            verdicts = ["accept", "reject"] * 4 + list(heldout_verdicts)
            for i, verdict in enumerate(verdicts):
                sid = f"s{i}"
                store.add_sample(conn, sid, "calibration" if i < 8 else "heldout", "i.png")
                store.add_score(conn, sid, "good", 0.9 if verdict == "accept" else 0.1)
                if sid not in missing:
                    store.add_score(conn, sid, metric, 0.5)
                store.add_label(conn, sid, verdict, provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
        return root / "lensguard.db"

    @pytest.mark.parametrize("verdicts", [("accept", "accept"), ("reject", "reject")])
    def test_a_held_out_split_without_both_verdicts_is_refused(self, tmp_path, verdicts):
        with db.open_ledger(self._ledger(tmp_path, heldout_verdicts=verdicts)) as conn:
            with pytest.raises(RuntimeError, match="held-out has .* each split needs"):
                bakeoff.run(conn, tmp_path)
            assert store.holdout_queries(conn) == []
            assert store.latest_run(conn) is None

    def test_a_calibration_split_without_both_verdicts_is_refused(self, tmp_path):
        with db.open_ledger(self._ledger(tmp_path)) as conn:
            for i in range(8):
                store.add_label(conn, f"s{i}", "accept", provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
            with pytest.raises(RuntimeError, match="calibration has 8 accepted and 0 rejected"):
                bakeoff.run(conn, tmp_path)

    def test_one_held_out_image_of_each_verdict_is_enough(self, tmp_path):
        with db.open_ledger(self._ledger(tmp_path)) as conn:
            report, _ = bakeoff.run(conn, tmp_path)
            assert len(store.holdout_queries(conn)) == 1
            assert all(e["applicable"] for e in report["leaderboard"])

    def test_a_metric_that_missed_an_image_is_named_and_nothing_is_read(self, tmp_path):
        with db.open_ledger(self._ledger(tmp_path, missing=("s3",))) as conn:
            with pytest.raises(RuntimeError, match=r"other failed to score 1 of 10 images \(s3\)"):
                bakeoff.run(conn, tmp_path)
            assert store.holdout_queries(conn) == []
            assert not (tmp_path / "lensguard.json").exists()

    def test_after_the_missing_score_is_added_the_run_completes(self, tmp_path):
        with db.open_ledger(self._ledger(tmp_path, missing=("s3",))) as conn:
            with pytest.raises(RuntimeError):
                bakeoff.run(conn, tmp_path)
            store.add_score(conn, "s3", "other", 0.5)
            conn.commit()
            bakeoff.run(conn, tmp_path)
            assert len(store.holdout_queries(conn)) == 1

    def test_the_cli_stops_a_one_class_split_before_confirmation_and_scoring(
        self, tmp_path, monkeypatch
    ):
        self._ledger(tmp_path, heldout_verdicts=("accept", "accept"))
        calls = []
        monkeypatch.setattr(main, "_score_corpus", lambda *_: calls.append(True))
        result = CliRunner().invoke(app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 1
        assert "each split needs" in result.output
        assert "lock" not in result.output, "it must stop before the lock is explained"
        assert not calls

    def test_a_retryable_gap_asks_for_another_run(self, tmp_path):
        with db.open_ledger(self._ledger(tmp_path, missing=("s3",), prepared=True)) as conn:
            with pytest.raises(RuntimeError, match="Run `lensguard bake-off` again"):
                bakeoff.run(conn, tmp_path)

    def test_a_gap_from_a_missing_prompt_asks_for_a_new_project(self, tmp_path):
        # These samples have no prompt, which clip needs: no rerun can fill them, and the
        # metadata and candidate list are fixed at prepare.
        with db.open_ledger(self._ledger(tmp_path, missing=("s3",), metric="clip", prepared=True)) as conn:
            with pytest.raises(RuntimeError, match="A new project with complete metadata") as exc:
                bakeoff.run(conn, tmp_path)
            assert "Run `lensguard bake-off` again" not in str(exc.value)

    def test_an_evaluated_project_is_not_blocked_by_the_checks(self, tmp_path):
        # Changed evidence after the lock meets the lock's message, not a check's claim that
        # held-out "was not read" (it was).
        with db.open_ledger(self._ledger(tmp_path)) as conn:
            bakeoff.run(conn, tmp_path)
            conn.execute("DELETE FROM scores WHERE sample_id = 's3' AND candidate = 'other'")
            conn.commit()
            with pytest.raises(RuntimeError, match="already been evaluated"):
                bakeoff.run(conn, tmp_path)

    def test_label_says_so_as_soon_as_labelling_is_complete(self, tmp_path, monkeypatch):
        from lensguard.server import run as server_run

        ledger = self._ledger(tmp_path, heldout_verdicts=("accept", "accept"))
        with db.open_ledger(ledger) as conn:
            conn.execute("DELETE FROM scores")  # while labelling, nothing is scored yet
            store.record_inputs(conn, inputs.capture(tmp_path, [], [], workflow="prepared", config=None))
            conn.commit()
        monkeypatch.setattr(server_run, "serve", lambda *a, **k: None)
        result = CliRunner().invoke(app, ["label", str(tmp_path), "--no-browser"])
        assert "held-out has 2 accepted and 0 rejected" in result.output


class TestWhatTheHeldOutVerdictsCanShow:
    """Before the one evaluation, `bake-off` states how many held-out images were accepted and rejected.

    With few accepted or few rejected images even a high J can be inconclusive. `prepare`
    cannot say so for verdicts given in the Studio, because it runs before labelling. The
    counts wait for the lock: before it, verdicts could be changed to get a more even mix.
    """

    @staticmethod
    def bake_off(root):
        return CliRunner().invoke(app, ["bake-off", str(root), "--yes"])

    def run(self, root, accepts, rejects):
        ledger = TestEvidenceChecksStopBeforeHeldOut._ledger(
            root, heldout_verdicts=["accept"] * accepts + ["reject"] * rejects
        )
        with db.open_ledger(ledger) as conn:
            store.record_inputs(conn, inputs.capture(
                root, [], ["good", "other"], workflow="imported", config=None,
            ))
            conn.commit()
        result = self.bake_off(root)
        assert result.exit_code == 0, result.output
        return result.output

    @pytest.mark.parametrize(("accepts", "rejects"), [(28, 2), (15, 15)])
    def test_both_counts_are_stated_before_the_results(self, tmp_path, accepts, rejects):
        output = self.run(tmp_path, accepts, rejects)
        assert (
            f"  Held-out verdicts: {accepts} accepted and {rejects} rejected.\n"
            "  With few accepted or few rejected images, even a high J can be inconclusive.\n"
        ) in output
        assert output.index("evaluated only once") < output.index("Held-out verdicts")
        assert output.index("Held-out verdicts") < output.index("95% CI")

    @pytest.mark.parametrize("answer", ["n\n", None])
    def test_nothing_is_said_while_verdicts_can_still_be_changed(self, project, monkeypatch, answer):
        _, root = project
        monkeypatch.setattr(main, "_interactive", lambda: answer is not None)
        output = CliRunner().invoke(app, ["bake-off", str(root)], input=answer).output
        assert "evaluated only once" in output
        assert "beat chance" not in output and "Held-out verdicts" not in output

    def test_a_prepared_project_is_scored_and_locked_first(self, project, monkeypatch):
        conn, root = project
        conn.execute("DELETE FROM scores")
        conn.commit()
        steps = []

        def score(conn, _root):
            assert store.label_lock_reason(conn) is None
            for row in conn.execute("SELECT sample_id FROM samples").fetchall():
                for name in ("good", "noise"):
                    store.add_score(conn, row["sample_id"], name, 0.5)
            conn.commit()
            steps.append("scored")
            return True

        monkeypatch.setattr(store, "workflow", lambda _conn: "prepared")
        monkeypatch.setattr(main, "_score_corpus", score)
        monkeypatch.setattr(main, "_state_heldout_verdicts",
                            lambda rows: steps.append(store.label_lock_reason(conn)))
        assert "Scoring locks verdicts." in self.bake_off(root).output
        assert steps == ["scored", "Verdicts are locked because scoring has started or results were imported."]

    def test_a_mix_no_metric_can_beat_chance_on_is_a_warning_and_not_a_stop(self, tmp_path):
        output = self.run(tmp_path, 9, 1)
        assert "With 9 accepted and 1 rejected held-out images, no metric can beat chance" in output
        assert "even a high J can be inconclusive" not in output

    def test_a_stored_result_does_not_repeat_it(self, tmp_path):
        self.run(tmp_path, 28, 2)
        again = self.bake_off(tmp_path).output
        assert "Nothing changed since the last run" in again
        assert "Held-out verdicts" not in again


class TestItWillNotReportAFindingItDidNotMeasure:
    """🔴 An unscored corpus must not produce a verdict about candidates.

    Every step downstream of an empty candidate list still "succeeds": the leaderboard is
    empty, no entry beats chance, and the report concluded "No candidate beat chance on
    held-out data — that is a finding, not a failure." That sentence is the product's most
    load-bearing claim, and there it was being made about work that never happened.

    Reachable since `prepare` landed: it creates a fully labelled project with no scores,
    where before, `import` refused a CSV without score columns.
    """

    def test_a_labelled_but_unscored_corpus_is_refused(self, tmp_path):
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "unscored")
            for i in range(8):
                store.add_sample(conn, f"s{i}", "calibration" if i < 5 else "heldout", "i.png")
                store.add_label(conn, f"s{i}", "accept" if i % 2 else "reject",
                                provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
            with pytest.raises(RuntimeError, match="no candidate has scored"):
                bakeoff.run(conn, tmp_path)

    def test_nothing_is_frozen_when_it_refuses(self, tmp_path):
        out = tmp_path / "lensguard.json"
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "unscored")
            for i in range(8):
                store.add_sample(conn, f"s{i}", "calibration" if i < 5 else "heldout", "i.png")
                store.add_label(conn, f"s{i}", "accept" if i % 2 else "reject",
                                provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
            with pytest.raises(RuntimeError):
                bakeoff.run(conn, tmp_path)
            assert not out.exists(), "an artifact asserting an unmeasured finding is worse than none"
            assert store.holdout_queries(conn) == [], (
                "refusing before reading held-out must not spend a held-out query"
            )


class TestDirectionComesFromTheRegistryAndTheConfig:
    """The direction bug, guarded end to end rather than only in the leaderboard.

    A perfectly separable LPIPS column reported J = 0.0 — "no better than chance" — for two
    months of this repo's life, because everything was compared with `>=`.
    """

    def _inverted_ledger(self, tmp_path, candidate: str, n: int = 20):
        """Accepts score LOW, rejects score HIGH — the shape of a distance metric.

        `n` is a parameter because the honesty machinery is real: at 20 samples the Wilson
        interval on a 3-of-3 held-out split still touches zero, so nothing "beats chance"
        and no gate could be created. That is correct behaviour, not a fixture problem.
        """
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "inverted")
            for i in range(n):
                accept = i % 2 == 0
                split = "calibration" if i < n * 0.7 else "heldout"
                store.add_sample(conn, f"s{i}", split, "i.png")
                store.add_score(conn, f"s{i}", candidate, 0.05 if accept else 0.80)
                store.add_label(conn, f"s{i}", "accept" if accept else "reject",
                                provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
            return bakeoff.build_report(conn)

    def test_a_builtin_distance_metric_uses_its_declared_direction(self, tmp_path):
        report = self._inverted_ledger(tmp_path, "lpips")
        entry = next(e for e in report["leaderboard"] if e["candidate"] == "lpips")
        assert entry["heldout"]["youden_j"] == 1.0, (
            "lpips declares higher_is_better=False in the registry; ignoring it reports a "
            "perfectly separable metric as chance"
        )

    def test_an_unknown_column_falls_back_to_higher_is_better(self, tmp_path):
        # Nobody can know which way somebody else's column points, so the historic
        # assumption stands — and reads this separable-but-inverted column as chance.
        report = self._inverted_ledger(tmp_path, "mysterymetric")
        entry = next(e for e in report["leaderboard"] if e["candidate"] == "mysterymetric")
        assert entry["heldout"]["youden_j"] == 0.0

    def test_the_config_can_declare_direction_for_an_imported_column(self, tmp_path):
        """Why `higher_is_better` exists in lensguard.yaml.

        dreambench-concept's `clipi_score` is not a candidate we ship, and only its author
        can say which way it points.
        """
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.set_project(conn, "imported")
            for i in range(20):
                accept = i % 2 == 0
                split = "calibration" if i < 14 else "heldout"
                store.add_sample(conn, f"s{i}", split, "i.png")
                store.add_score(conn, f"s{i}", "mysterymetric", 0.05 if accept else 0.80)
                store.add_label(conn, f"s{i}", "accept" if accept else "reject",
                                provenance=store.IMPORTED, scores_were_blind=False)
            conn.commit()
            report = bakeoff.build_report(conn, overrides={"mysterymetric": False})
        entry = next(e for e in report["leaderboard"] if e["candidate"] == "mysterymetric")
        assert entry["heldout"]["youden_j"] == 1.0

    @pytest.mark.parametrize(("metric", "declaration"), [
        ("dist", "name: dist\n    higher_is_better: false"),
        ("lpips", "lpips"),
        ("lpips", "name: lpips"),
    ])
    def test_imported_distance_gate(self, tmp_path, metric, declaration):
        (tmp_path / "lensguard.yaml").write_text(
            f"images: images\ncandidates:\n  - {declaration}\n", encoding="utf-8"
        )
        images = tmp_path / "images"
        images.mkdir()
        for i in range(80):
            Image.new("RGB", (1, 1), (i, 0, 0)).save(images / f"{i}.png")
        csv = tmp_path / "scores.csv"
        column = f"{metric}_score"
        rows = [f"sample_id,image,split,verdict,{column},{column}_snapshot,{column}_source"]
        for i in range(80):
            split = "calibration" if i < 50 else "heldout"
            verdict, distance = ("accept", 0.1) if i % 2 else ("reject", 0.9)
            rows.append(f"s{i},images/{i}.png,{split},{verdict},{distance},v1,fixture")
        csv.write_text("\n".join(rows), encoding="utf-8")
        runner = CliRunner()
        imported = runner.invoke(app, ["import", str(csv)])
        assert imported.exit_code == 0, imported.output
        result = runner.invoke(app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 0, result.output
        assert f"Held-out CI above 0: {metric}." in result.output
        assert not (tmp_path / artifact.GATE_FILENAME).exists()

        # The researcher creates the gate, as the Studio does through the API.
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            report = json.loads(store.latest_run(conn)["metrics"])
        deployment.export(tmp_path, report, metric)
        saved = json.loads((tmp_path / artifact.GATE_FILENAME).read_text(encoding="utf-8"))
        assert all(saved["corpus"]["split_sha256"].values())
        gate = Gate.load(tmp_path / artifact.GATE_FILENAME)
        assert gate.candidate == metric
        assert gate.higher_is_better is False
        assert gate.threshold == pytest.approx(0.5)
        assert gate.check({metric: 0.1}) == "passed"
        assert gate.check({metric: gate.threshold}) == "passed"
        assert gate.check({metric: 0.9}) == "failed"

    def test_the_frozen_report_carries_the_direction_it_used(self, tmp_path):
        report = self._inverted_ledger(tmp_path, "lpips", n=80)
        entry = next(e for e in report["leaderboard"] if e["candidate"] == "lpips")
        assert entry["higher_is_better"] is False, (
            "a gate exported from this report must not be enforced backwards"
        )

    def test_declared_directions_reads_the_project_config(self, tmp_path):
        (tmp_path / "lensguard.yaml").write_text(
            "images: ./images\n"
            "candidates:\n"
            "  - name: clipi\n"
            "    higher_is_better: false\n", encoding="utf-8"
        )
        assert bakeoff.declared_directions(tmp_path) == {"clipi": False}

    def test_no_config_means_no_overrides_rather_than_an_error(self, tmp_path):
        assert bakeoff.declared_directions(tmp_path) == {}


class TestTheConfigCannotDriftPastPrepare:
    def test_prepare_records_what_it_fetched(self, tmp_path):
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.record_prepared(conn, "clip", "openai/clip-vit-base-patch32@revision")
            conn.commit()
            assert store.prepared_snapshots(conn) == {
                "clip": "openai/clip-vit-base-patch32@revision"
            }

    def test_a_candidate_added_later_is_visible_as_unprepared(self, tmp_path):
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.record_prepared(conn, "clip", "openai/clip-vit-base-patch32@revision")
            conn.commit()
            config_names = ["clip", "siglip"]
            prepared = store.prepared_snapshots(conn)
            late = [n for n in config_names if n not in prepared]
        assert late == ["siglip"], (
            "without this diff, bake-off cannot tell a prepared candidate from one the "
            "user added afterwards, and the second downloads mid-run"
        )

    def test_re_preparing_updates_rather_than_duplicates(self, tmp_path):
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            store.record_prepared(conn, "clip", "old/model")
            store.record_prepared(conn, "clip", "new/model")
            conn.commit()
            row = conn.execute(
                "SELECT model_snapshot FROM prepared WHERE candidate='clip'"
            ).fetchone()
        assert row["model_snapshot"] == "new/model"

    def test_an_imported_project_has_prepared_nothing(self, tmp_path):
        # The `import` side door never runs prepare, so there is nothing to diff against —
        # and nothing to download either, since its scores arrived in the CSV.
        with db.open_ledger(tmp_path / "lensguard.db") as conn:
            assert store.prepared_snapshots(conn) == {}


def test_a_metric_that_fails_stops_bake_off_before_held_out_is_read(tmp_path, monkeypatch):
    def score(self, image, *, prompt=None, reference=None):  # noqa: ANN001, ARG001
        if prompt == "23":
            raise RuntimeError("out of memory")
        return 0.5

    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    monkeypatch.setattr(registry.Candidate, "score", score)
    verdict_project(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["prepare", str(tmp_path)]).exit_code == 0
    result = runner.invoke(app, ["bake-off", str(tmp_path), "--yes"])
    assert result.exit_code == 1
    assert "✗ lpips could not score 23: RuntimeError: out of memory" in unstyle(result.output)
    assert "Held-out verdicts" not in result.output
    assert not (tmp_path / "lensguard.json").exists()
    with db.open_ledger(tmp_path / "lensguard.db") as ledger:
        assert not store.holdout_queries(ledger)


def test_an_error_during_the_evaluation_leaves_no_result_and_can_be_repeated(
    tmp_path, monkeypatch
):
    """No result was shown, so the held-out images still count as unused."""
    verdict_project(tmp_path)
    yaml = tmp_path / "lensguard.yaml"
    yaml.write_text(yaml.read_text().replace(
        "candidates: [lpips]",
        "candidates: [{name: mymetric, scores: m.csv, higher_is_better: true}]",
    ))
    (tmp_path / "m.csv").write_text("filename,score\n" + "".join(f"{i}.png,{i}\n" for i in range(40)))
    runner = CliRunner()
    assert runner.invoke(app, ["prepare", str(tmp_path)]).exit_code == 0

    build_report = bakeoff.build_report

    def fails_at_the_end(*args, **options):
        build_report(*args, **options)
        raise RuntimeError("the disk is full")

    monkeypatch.setattr(bakeoff, "build_report", fails_at_the_end)
    result = runner.invoke(app, ["bake-off", str(tmp_path), "--yes"])
    assert result.exit_code == 1
    assert "the disk is full" in result.output
    assert "held-out J" not in result.output
    assert not (tmp_path / "lensguard.json").exists()
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        [failed] = conn.execute("SELECT status, error FROM runs").fetchall()
        assert tuple(failed) == ("failed", "the disk is full")
        assert not store.holdout_queries(conn)

    monkeypatch.setattr(bakeoff, "build_report", build_report)
    assert runner.invoke(app, ["bake-off", str(tmp_path), "--yes"]).exit_code == 0
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        assert len(store.holdout_queries(conn)) == 1


def test_scoring_without_the_metrics_extra_names_the_command(tmp_path, monkeypatch):
    """A project can move to another computer between `prepare` and `bake-off`."""
    def missing(*_, **__):
        raise ImportError("No module named 'torch'")

    verdict_project(tmp_path)
    monkeypatch.setattr(main, "_report_availability", lambda _: True)
    monkeypatch.setattr(main.scoring, "score_corpus", missing)
    runner = CliRunner()
    assert runner.invoke(app, ["prepare", str(tmp_path)]).exit_code == 0
    result = runner.invoke(app, ["bake-off", str(tmp_path), "--yes"])
    assert result.exit_code == 1
    assert 'pip install "lensguard[metrics]"' in result.output
    assert not (tmp_path / "lensguard.json").exists()
