"""The first command must explain where its responsibility stops."""

import re

import pytest
from rich.console import Console
from typer.testing import CliRunner

from lensguard import project
from lensguard.candidates import judges, registry
from lensguard.cli.main import app


runner = CliRunner()


def test_help_says_init_does_not_copy_user_data():
    result = runner.invoke(app, ["init", "--help"])

    assert result.exit_code == 0
    assert "do not copy or generate any user data" in result.stdout


def test_example_config_states_the_input_contract(tmp_path):
    result = runner.invoke(app, ["init", str(tmp_path)])

    assert result.exit_code == 0
    config = (tmp_path / "lensguard.yaml").read_text(encoding="utf-8")
    assert "never copies or generates your data" in config
    assert "filename,prompt,reference" in config


@pytest.mark.parametrize("folder", ["compressed photographs", "2024", "no", "set #1", "Größe"])
def test_init_names_the_project_after_its_folder(tmp_path, folder):
    """Unquoted, YAML reads 2024 as a number, `no` as false and ` #1` as a comment."""
    result = runner.invoke(app, ["init", str(tmp_path / folder)])

    assert result.exit_code == 0, result.output
    assert project.load(tmp_path / folder / "lensguard.yaml").project == folder


def test_the_default_candidates_need_no_prompt(tmp_path):
    """Every pair has a reference image, but a prompt is optional."""
    result = runner.invoke(app, ["init", str(tmp_path)])

    names = [c.name for c in project.load(tmp_path / "lensguard.yaml").candidate_list]
    assert names == ["dino", "lpips"]
    assert not any(registry.get(name).needs_prompt for name in names)
    assert "Check the paths and choose the candidates" in result.output


def test_the_commented_examples_are_valid_settings(tmp_path):
    """Nothing reads them while they are comments, so they could go out of date unnoticed."""
    assert runner.invoke(app, ["init", str(tmp_path)]).exit_code == 0
    path = tmp_path / "lensguard.yaml"
    config = re.sub(r"(?m)^  # (?=- |  )", "  ", path.read_text(encoding="utf-8"))
    path.write_text(config, encoding="utf-8")
    *_, judge, supplied = project.load(path).candidate_list
    judges._validate(judge)
    assert supplied.scores is not None


def test_init_defaults_to_current_folder_and_preserves_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init"]).exit_code == 0
    config = tmp_path / "lensguard.yaml"
    config.write_text("images: my-images", encoding="utf-8")
    assert runner.invoke(app, ["init"]).exit_code == 1
    assert config.read_text(encoding="utf-8") == "images: my-images"
    assert runner.invoke(app, ["init", "--example"]).exit_code == 2


@pytest.mark.parametrize("encoding", ["ascii", "utf-8"])
def test_command_summaries_fit_an_80_column_terminal(monkeypatch, encoding):
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr(Console, "encoding", property(lambda self: encoding))
    result = runner.invoke(app, ["--help"], terminal_width=80)
    assert result.exit_code == 0
    names = ["demo", "init", "prepare", "import", "bake-off", "label", "studio"]
    rows = re.findall(r"\b(" + "|".join(names) + r")\s{2,}([^\n]+)", result.stdout)
    assert [name for name, _ in rows] == names
    assert all(len(line) <= 80 for line in result.stdout.splitlines())
    # A summary cut short ends in an ellipsis: "…" with a UTF-8 terminal, "..." without one.
    assert not any("…" in text or "..." in text for _, text in rows)
