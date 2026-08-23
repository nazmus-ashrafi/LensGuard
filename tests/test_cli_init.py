"""The first command must explain where its responsibility stops."""

from typer.testing import CliRunner

from lensguard.cli.main import app


runner = CliRunner()


def test_help_says_init_does_not_copy_user_data():
    result = runner.invoke(app, ["init", "--help"])

    assert result.exit_code == 0
    assert "do not copy or generate any user data" in result.stdout


def test_example_config_states_the_input_contract(tmp_path):
    result = runner.invoke(app, ["init", str(tmp_path), "--example"])

    assert result.exit_code == 0
    config = (tmp_path / "lensguard.yaml").read_text(encoding="utf-8")
    assert "never copies or generates your data" in config
    assert "filename,prompt,reference" in config
