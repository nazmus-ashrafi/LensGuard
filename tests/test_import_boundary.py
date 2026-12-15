"""The import-boundary tripwire — the dependency layering, enforced.

`pip install lensguard` is 20 MB and installs no model framework. That is a promise made
in the README and in `AGENTS.md`, and it is broken by a single careless import: one
`import torch` at the top of `server/` and the base install stops working for everyone who
did not opt into `[metrics]`. Nothing crashes here; it crashes on a stranger's machine.

So the layering is checked rather than hoped for. This parses each module's source (AST,
so nothing is executed and no dependency needs to be installed) and fails the build the
moment a module imports outside its tier.

    core/, ledger/      nothing third-party at all — stdlib only
    server/, cli/       no extra-only package AT MODULE SCOPE (inside a function is fine)
    everywhere          nothing from the retired demo-app stack

⚠️ **The middle rule inverts its ancestor, deliberately.** The retired
`test_import_boundary.py` guarded the pure training core and walked function bodies *too*,
because a lazily-imported side effect still breaks purity. Here the opposite is true: a
function-scope import is the *correct* way to reach an optional extra, so that a missing
extra surfaces as a clear error at the point of use rather than an ImportError at startup.
Porting the old rule verbatim would have flagged exactly the pattern the extras require.

**This file proves it bites.** `TestTheGuardActuallyBites` runs the checkers over synthetic
bad source and asserts each rule fires. A guard nobody has watched fail is a guess.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "lensguard"

# Provided only by an extra. Importing one of these at module scope in a base-install tier
# breaks `pip install lensguard` for anyone who did not opt in.
EXTRA_ONLY = {
    "torch": "metrics",
    "transformers": "metrics",
    "numpy": "metrics",
    "PIL": "metrics",
    "lpips": "metrics",
    "openai": "openai",
}

# Retired with the hosted demo app. None of these may come back without a deliberate decision;
# `gradio` and `spaces` in particular belong to an architecture this product replaced.
RETIRED = {
    "gradio", "spaces", "diffusers", "peft", "wandb",
    "google", "accelerate", "safetensors", "huggingface_hub",
}

# Tier 0: consumed by both cli/ and server/, owned by neither. Keeping these importable
# with zero dependencies is what lets `lensguard demo` run derivation without a model.
#
# candidates/availability.py is listed individually rather than by directory: its whole job
# is answering "is the metrics extra installed?" before anything imports it, so importing a
# heavy dependency there would defeat the module's purpose. The rest of candidates/ is
# exempt by design — metrics.py imports torch at module scope and should.
STDLIB_ONLY_DIRS = ("core", "ledger")
STDLIB_ONLY_FILES = ("candidates/availability.py",)

# Tier 1: base-install dependencies are fine; extras must be reached from inside a function.
NO_EXTRAS_AT_MODULE_SCOPE_DIRS = ("server", "cli")


def _module_scope_imports(tree: ast.Module) -> set[str]:
    """Top-level package names imported when the module is *imported*.

    Descends through `if` / `try` / `with` — those run at import time — but stops at a
    function or class body, which does not.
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
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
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
    return ast.parse(path.read_text(), filename=str(path))


class TestTheLayering:
    """The guard itself, run over the real package."""

    @pytest.mark.parametrize(
        "path", _sources(*STDLIB_ONLY_DIRS, *STDLIB_ONLY_FILES), ids=lambda p: p.name
    )
    def test_tier_zero_is_stdlib_only(self, path: Path):
        bad = _third_party(_all_imports(_parse(path)))
        assert not bad, (
            f"{path.relative_to(PACKAGE.parent)} imports {sorted(bad)}. "
            f"{', '.join(d + '/' for d in STDLIB_ONLY_DIRS)} and "
            f"{', '.join(STDLIB_ONLY_FILES)} must import nothing but the standard library "
            "and lensguard itself — that is what lets derivation, the gate and the "
            "availability check run on a base install with no model framework present."
        )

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
            f"{path.relative_to(PACKAGE.parent)} imports {sorted(bad)}, which was retired "
            "with the hosted demo app. Reviving one is a deliberate decision, not an import — "
            "gradio and spaces in particular belong to the architecture this replaced."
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
            "tier 0 is stdlib-only everywhere; a deferred import is still a dependency"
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
        tree = ast.parse("import gradio as gr\n")
        assert _all_imports(tree) & RETIRED == {"gradio"}

    def test_dotted_imports_are_matched_on_their_root(self):
        tree = ast.parse("from google.cloud import storage\nimport torch.nn.functional as F\n")
        names = _all_imports(tree)
        assert names & RETIRED == {"google"}
        assert "torch" in names
