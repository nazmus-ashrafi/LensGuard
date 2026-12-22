"""The bake-off: the cached-run guard, the held-out lock, and the whole loop.

The guard's correctness is the interesting part. Identical inputs must return the frozen
result; changed inputs must be refused once held-out has been evaluated. A coarse hash could
serve a stale number as current, while a missing lock could quietly turn the final exam into
more fitting data. Both failures corrupt the one number this product exists to protect.
"""

from __future__ import annotations

import json
from importlib.metadata import version

import pytest
from PIL import Image
from typer.testing import CliRunner

from lensguard import Gate
from lensguard.cli import bakeoff, inputs, main
from lensguard.cli.main import app
from lensguard.ledger import db, store


@pytest.fixture
def project(tmp_path):
    """A tiny but genuinely separable corpus, labelled and split."""
    with db.open_ledger(tmp_path / "lensguard.db") as conn:
        store.set_project(conn, "test")
        store.record_inputs(conn, inputs.capture(
            tmp_path, [], ["good", "noise"], workflow="imported", config=None,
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
        assert roc["chosen"]["threshold"] in [p["threshold"] for p in roc["curve"]]
        assert roc["heldout"]["tpr"] == entry["heldout"]["sensitivity"]


def test_the_frozen_file_names_its_interval_method(project):
    conn, root = project
    assert bakeoff.build_report(conn)["interval_method"] == (
        "Wilson score square-and-add with continuity correction (Newcombe 1998, method 11)"
    )


def test_stored_report_omits_old_advice_without_changing_it(project, capsys):
    conn, root = project
    report = bakeoff.build_report(conn)
    report["honesty"].update(majority_baseline=0.75, labels_to_separate="hundreds")
    original = json.dumps(report)
    main._print_report(report, status="unchanged", out=root / "lensguard.json", conn=conn)
    out = capsys.readouterr().out
    assert "majority class" not in out and "more labels" not in out
    assert report["chosen"] is None and report["honesty"]["selection_effect"]
    assert "highest J" not in out
    assert json.dumps(report) == original


def test_report_groups_only_identical_score_sources(project, capsys):
    conn, root = project
    conn.execute("UPDATE scores SET origin='imported', source='Lab A'")
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json", conn=conn)
    assert capsys.readouterr().out.count("Imported · Lab A") == 1

    conn.execute("UPDATE scores SET source='Lab B' WHERE candidate='noise'")
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json", conn=conn)
    lines = capsys.readouterr().out.splitlines()
    for candidate, source in (("good", "Lab A"), ("noise", "Lab B")):
        index = next(i for i, line in enumerate(lines) if line.startswith(f"  {candidate} "))
        assert lines[index + 1].strip() == f"Imported · {source}"


def test_long_candidate_names_keep_the_report_aligned(project, capsys):
    conn, root = project
    name = "ollama:qwen3.5:4b"
    conn.execute("UPDATE scores SET candidate=? WHERE candidate='good'", (name,))
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json", conn=conn)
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


@pytest.mark.parametrize("compare", [True, False])
def test_selection_warning_only_for_a_choice_between_candidates(project, capsys, compare):
    conn, root = project
    add_heldout_samples(conn, 80)
    candidates = ["good", "noise"] if compare else ["good"]
    report = bakeoff.build_report(conn, candidates)
    assert report["chosen"]["candidate"] == "good"
    for status in ("frozen", "unchanged"):
        main._print_report(report, status=status, out=root / "lensguard.json", conn=conn)
        out = capsys.readouterr().out
        assert out.count("Selecting the highest J can overestimate performance.") == int(compare)


def test_a_winner_that_cannot_be_separated_is_reported_not_crashed_on(project, capsys):
    # 🔴 f1: a candidate beat chance but overlapped another, so `chosen` was None and the
    # report raised a TypeError after the leaderboard had already been printed.
    conn, root = project
    # Twelve held-out images in all: four are too few for any candidate to beat chance.
    add_heldout_samples(conn, 20)
    report = bakeoff.build_report(conn)
    assert report["chosen"] is None and not report["honesty"]["no_candidate_beat_chance"]
    main._print_report(report, status="frozen", out=root / "lensguard.json", conn=conn)
    out = " ".join(capsys.readouterr().out.split())
    assert "The interval for good overlaps the interval for noise." in out
    assert "CI above 0" in out and "CI includes 0" in out
    assert "ties " not in out and "no better than chance" not in out
    assert "No automatic gate selected" in out
    assert "✓" not in out
    assert out.count("overlaps") == 1
    assert "highest J" not in out
    assert "overstate" in report["methods"]["selection"]
    assert "rough estimate" not in out and "majority class" not in out
    assert set(report["honesty"]) == {"selection_effect", "no_candidate_beat_chance"}


def test_tied_winners_are_named_together():
    def row(name, beats, ties):
        return {
            "candidate": name, "applicable": True, "ties_with": ties,
            "heldout": {"youden_j": 0.5, "beats_chance": beats},
        }

    rows = [row("clip", True, ["dino", "lpips"]), row("dino", True, ["clip"]),
            row("lpips", False, ["clip"])]
    ending = " ".join(main._tie_ending(rows).split())
    assert ending.startswith("The interval for clip overlaps the intervals for dino and lpips.")


def test_no_gate_describes_observed_intervals(project, capsys):
    conn, root = project
    report = bakeoff.build_report(conn)
    main._print_report(report, status="frozen", out=root / "lensguard.json", conn=conn)
    text = " ".join(capsys.readouterr().out.split())
    assert "No held-out J interval lies entirely above 0" in text
    assert "no better than chance" not in text
    assert "rejected every calibration image" in text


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

    def test_it_ranks_the_separating_candidate_first(self, project):
        conn, tmp = project
        report, _ = bakeoff.run(conn, tmp)
        assert report["leaderboard"][0]["candidate"] == "good"

    def test_a_useless_candidate_does_not_beat_chance(self, project):
        conn, tmp = project
        report, _ = bakeoff.run(conn, tmp)
        noise = next(r for r in report["leaderboard"] if r["candidate"] == "noise")
        assert not noise["heldout"]["beats_chance"]

    def test_indistinguishable_candidates_do_not_become_the_frozen_choice(self, tmp_path):
        """🔴 A ranked row is not necessarily a statistically supported winner.

        Two identical candidates both work, but choosing the first one would invent a
        distinction the held-out evidence does not contain and freeze it for deployment.
        """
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
        assert report["chosen"] is None, (
            "overlapping leaders must remain equally supported, not freeze the first row"
        )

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
        assert written["artifact_version"] == 2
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
        assert report["chosen"]["model_snapshot"] == candidate.model_snapshot
        assert "enforceable" not in report["chosen"]
        assert "caveat" not in report["chosen"]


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
            conn.commit()
        monkeypatch.setattr(server_run, "serve", lambda *a, **k: None)
        result = CliRunner().invoke(app, ["label", str(tmp_path), "--no-browser"])
        assert "held-out has 2 accepted and 0 rejected" in result.output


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
        and there is no `chosen` candidate to inspect. That is correct behaviour, not a
        fixture problem — the artifact test just needs a corpus big enough to have a winner.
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
        Image.new("RGB", (1, 1)).save(images / "sample.png")
        csv = tmp_path / "scores.csv"
        column = f"{metric}_score"
        rows = [f"sample_id,image,split,verdict,{column},{column}_snapshot,{column}_source"]
        for i in range(80):
            split = "calibration" if i < 50 else "heldout"
            verdict, distance = ("accept", 0.1) if i % 2 else ("reject", 0.9)
            rows.append(f"s{i},images/sample.png,{split},{verdict},{distance},v1,fixture")
        csv.write_text("\n".join(rows), encoding="utf-8")
        runner = CliRunner()
        imported = runner.invoke(app, ["import", str(csv)])
        assert imported.exit_code == 0, imported.output
        result = runner.invoke(app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 0, result.output

        gate = Gate.load(tmp_path / "lensguard.json")
        assert gate.candidate == metric
        assert gate.higher_is_better is False
        assert gate.threshold == pytest.approx(0.5)
        assert gate.check({metric: 0.1}) == "passed"
        assert gate.check({metric: gate.threshold}) == "passed"
        assert gate.check({metric: 0.9}) == "failed"

    def test_the_frozen_artifact_carries_the_direction_it_used(self, tmp_path):
        report = self._inverted_ledger(tmp_path, "lpips", n=80)
        assert report["chosen"]["higher_is_better"] is False, (
            "a consumer loading this artifact must not enforce the gate backwards"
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
