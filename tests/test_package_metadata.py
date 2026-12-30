"""The distribution metadata and PyPI README remain usable away from GitHub."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
README = ROOT / "README.md"
PYPROJECT = ROOT / "pyproject.toml"


def _project_metadata() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def test_figure_renderer_and_model_scoring_are_separate_extras():
    project = _project_metadata()
    extras = project["optional-dependencies"]
    assert set(extras) == {"metrics", "figures"}
    assert [re.split(r"[<>=]", dep)[0] for dep in extras["figures"]] == ["matplotlib"]
    assert not any(dep.startswith("matplotlib") for dep in project["dependencies"] + extras["metrics"])


def test_package_identifies_its_author_and_public_project_pages():
    project = _project_metadata()

    assert project.get("authors") == [
        {"name": "Nazmus Ashrafi", "email": "nazmus.s.ashrafi@gmail.com"}
    ]
    assert project.get("urls") == {
        "Homepage": "https://github.com/nazmus-ashrafi/LensGuard",
        "Repository": "https://github.com/nazmus-ashrafi/LensGuard",
        "Issues": "https://github.com/nazmus-ashrafi/LensGuard/issues",
    }
    assert {
        "image evaluation",
        "human evaluation",
        "image quality metrics",
        "llm judge",
    } <= set(project.get("keywords", []))
    assert {
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    } <= set(project.get("classifiers", []))


def test_readme_names_the_packaged_version():
    version = _project_metadata()["version"]
    readme = README.read_text(encoding="utf-8")

    assert f"**Status:** version {version} " in readme
    assert f"  version = {{{version}}},\n" in readme


def test_pypi_readme_has_no_repository_relative_links_or_images():
    readme = README.read_text(encoding="utf-8")
    destinations = re.findall(r"]\(([^)]+)\)", readme)
    destinations.extend(re.findall(r'(?:src|href)="([^"]+)"', readme))

    relative = [
        destination
        for destination in destinations
        if not destination.startswith(("https://", "#", "mailto:"))
    ]

    assert relative == []


def test_pypi_readme_uses_installed_commands_not_source_checkout_commands():
    readme = README.read_text(encoding="utf-8")

    assert "**Pre-release.**" not in readme
    assert "pip install lensguard" in readme
    assert "uv run lensguard" not in readme
