"""Keep model frameworks optional and scientific imports off the startup path.

Core and ledger code use the standard library except for explicitly listed
measurement functions. The CLI and server may load model extras inside functions.
The source checks cover individual modules and a fresh process checks startup.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "lensguard"

# Provided only by an extra. Importing one of these at module scope in a base-install tier
# breaks `pip install lensguard` for anyone who did not opt in.
EXTRA_ONLY = {
    "matplotlib": "figures",
    "torch": "metrics",
    "transformers": "metrics",
    "lpips": "metrics",
}

# These packages are outside the supported local scoring workflows.
RETIRED = {
    "openai",
    "gradio", "spaces", "diffusers", "peft", "wandb",
    "google", "accelerate", "safetensors", "huggingface_hub",
}

DEFERRED_SCIENCE = {
    PACKAGE / "core/derivation.py": {"scipy"},
    PACKAGE / "core/leaderboard.py": {"sklearn"},
}
CORE_DIRS = ("core", "ledger")
CORE_FILES = ("candidates/availability.py",)

# Tier 1: base-install dependencies are fine; extras must be reached from inside a function.
NO_EXTRAS_AT_MODULE_SCOPE_DIRS = ("server", "cli")


def _module_scope_imports(tree: ast.Module) -> set[str]:
    """Top-level package names imported when the module is *imported*.

    Class bodies and conditional blocks execute at import time. Function bodies
    are deferred until called.
    """
    found: set[str] = set()

    def walk(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                # level > 0 is a relative import: internal by construction.
                if node.level == 0 and node.module:
                    found.add(node.module.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue  # deferred to call time — not our concern at this tier
            else:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.stmt):
                        walk([child])
                    elif isinstance(child, list):  # pragma: no cover - defensive
                        walk([c for c in child if isinstance(c, ast.stmt)])

    walk(tree.body)
    return found


def _all_imports(tree: ast.Module) -> set[str]:
    """Every top-level package name imported anywhere, including inside functions."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def _third_party(names: set[str]) -> set[str]:
    return {
        n for n in names
        if n not in sys.stdlib_module_names and n != "lensguard" and not n.startswith("_")
    }


def _sources(*targets: str) -> list[Path]:
    """Every .py under each named directory, plus any named file."""
    out: list[Path] = []
    for target in targets:
        path = PACKAGE / target
        out.extend([path] if path.is_file() else sorted(path.rglob("*.py")))
    return out


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_scientific_libraries_load_only_for_measurement():
    code = """
import sys
from lensguard.cli import main
from lensguard.server import app
from lensguard.core.derivation import wilson_interval

assert not {"numpy", "scipy", "sklearn", "matplotlib"}.intersection(sys.modules)
wilson_interval(1, 2)
assert "scipy.stats" in sys.modules
from lensguard.core.leaderboard import measure
measure([{"verdict": "ACCEPT", "m_score": 1.0}], "m", 0.5)
assert "sklearn.metrics" in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


class TestTheLayering:
    """The guard itself, run over the real package."""

    @pytest.mark.parametrize(
        "path", _sources(*CORE_DIRS, *CORE_FILES), ids=lambda p: p.name
    )
    def test_core_dependencies(self, path: Path):
        tree = _parse(path)
        allowed = DEFERRED_SCIENCE.get(path, set())
        assert not _third_party(_all_imports(tree)) - allowed, path
        assert not _third_party(_module_scope_imports(tree)), path

    @pytest.mark.parametrize(
        "path", _sources(*NO_EXTRAS_AT_MODULE_SCOPE_DIRS), ids=lambda p: p.name
    )
    def test_extras_are_not_imported_at_module_scope(self, path: Path):
        bad = {n: EXTRA_ONLY[n] for n in _module_scope_imports(_parse(path)) if n in EXTRA_ONLY}
        assert not bad, (
            f"{path.relative_to(PACKAGE.parent)} imports {sorted(bad)} at module scope. "
            "Those come from optional extras "
            f"({', '.join(sorted(set(bad.values())))}), so a base install would fail to "
            "import this module. Move the import inside the function that uses it and "
            "raise a clear error naming the pip command when it is missing."
        )

    @pytest.mark.parametrize("path", _sources("."), ids=lambda p: p.name)
    def test_nothing_retired_comes_back(self, path: Path):
        bad = _all_imports(_parse(path)) & RETIRED
        assert not bad, (
            f"{path.relative_to(PACKAGE.parent)} imports retired dependencies {sorted(bad)}."
        )


class TestTheGuardActuallyBites:
    """Proof, not assumption.

    A verification the broken version also passes is not a verification. Each rule above is
    fed source that violates it, and must report the violation. These run against synthetic
    strings so the proof is permanent and does not depend on anyone remembering to try it.
    """

    def test_tier_zero_rule_catches_a_third_party_import(self):
        tree = ast.parse("import math\nimport torch\n")
        assert _third_party(_all_imports(tree)) == {"torch"}

    def test_tier_zero_rule_catches_it_inside_a_function_too(self):
        tree = ast.parse("def score():\n    import torch\n    return torch\n")
        assert _third_party(_all_imports(tree)) == {"torch"}, (
            "a deferred model import is still a dependency"
        )

    def test_module_scope_rule_catches_a_top_level_extra(self):
        tree = ast.parse("import torch\n")
        assert "torch" in _module_scope_imports(tree)

    def test_module_scope_rule_allows_a_deferred_extra(self):
        tree = ast.parse("def score():\n    import torch\n    return torch\n")
        assert "torch" not in _module_scope_imports(tree), (
            "a function-scope import is the correct way to reach an optional extra — "
            "flagging it would forbid the pattern the extras require"
        )

    def test_module_scope_rule_sees_through_a_try_block(self):
        # try/except at module level still executes on import, so it is module scope.
        tree = ast.parse("try:\n    import torch\nexcept ImportError:\n    torch = None\n")
        assert "torch" in _module_scope_imports(tree)

    def test_class_body_imports_run_at_startup(self):
        tree = ast.parse("class Report:\n    import scipy\n")
        assert "scipy" in _module_scope_imports(tree)

    def test_module_scope_rule_sees_through_an_if_block(self):
        tree = ast.parse("import os\nif os.environ.get('X'):\n    import torch\n")
        assert "torch" in _module_scope_imports(tree)

    def test_relative_imports_are_treated_as_internal(self):
        tree = ast.parse("from . import gate\nfrom .core import derivation\n")
        assert _third_party(_all_imports(tree)) == set(), (
            "the retired version skipped relative imports entirely, so `from .storage import "
            "gcs` would have sailed through; they are internal, not invisible"
        )

    def test_retired_rule_catches_a_revival(self):
        tree = ast.parse("import gradio as gr\nfrom openai import OpenAI\n")
        assert _all_imports(tree) & RETIRED == {"gradio", "openai"}

    def test_dotted_imports_are_matched_on_their_root(self):
        tree = ast.parse("from google.cloud import storage\nimport torch.nn.functional as F\n")
        names = _all_imports(tree)
        assert names & RETIRED == {"google"}
        assert "torch" in names
