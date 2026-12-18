"""The first command must explain where its responsibility stops."""

from typer.testing import CliRunner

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


def test_init_defaults_to_current_folder_and_preserves_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init"]).exit_code == 0
    config = tmp_path / "lensguard.yaml"
    config.write_text("images: my-images")
    assert runner.invoke(app, ["init"]).exit_code == 1
    assert config.read_text() == "images: my-images"
    assert runner.invoke(app, ["init", "--example"]).exit_code == 2


def test_command_summaries_fit_an_80_column_terminal():
    result = runner.invoke(app, ["--help"], terminal_width=80)
    assert result.exit_code == 0
    commands = result.stdout.rstrip().split("─ Commands ─", 1)[1].splitlines()[1:-1]
    assert [line.strip("│ ").split()[0] for line in commands] == [
        "demo", "init", "prepare", "import", "bake-off", "label", "studio",
    ]
    assert all(len(line) <= 80 and "…" not in line for line in commands)
