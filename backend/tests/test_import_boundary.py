"""The import-boundary tripwire — the physical barrier around the pure core.

`pipeline/train.py` is the Functional Core: deterministic math over tensors in,
an event stream + a trained adapter out, and **zero I/O**. That purity is not a
convention we hope holds — it is enforced here. This test parses the core's source
(AST, no import side-effects) and fails the build the instant a forbidden module
appears in its import list.

Forbidden: anything that reaches the outside world — the web framework (gradio,
spaces), the cloud (google, app.storage), the ledger (app.data), or the tracker
(wandb). If the training loop ever needs one of those, that is a design smell: the
side-effect belongs in the shell (train_baseline.py / gpu/train.py), driven by the
events the core yields. Erected before the PyTorch code was written, on purpose.
"""

from __future__ import annotations

import ast
from pathlib import Path

# The modules whose purity we guard. Extend as the core grows (e.g. a second engine).
PURE_MODULES = [
    Path(__file__).resolve().parent.parent / "app" / "pipeline" / "train.py",
]

# A forbidden import is any statement whose module's top segment is one of these,
# or (for the dotted app.* internals) starts with one of these prefixes.
FORBIDDEN_ROOTS = {"gradio", "spaces", "google", "wandb"}
FORBIDDEN_PREFIXES = ("app.storage", "app.data", "app.tracking", "app.config")


def _imported_modules(source: str) -> set[str]:
    """Every module name the source imports, via `import x` or `from x import y`."""
    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _violations(modules: set[str]) -> set[str]:
    bad = set()
    for name in modules:
        root = name.split(".")[0]
        if root in FORBIDDEN_ROOTS or name.startswith(FORBIDDEN_PREFIXES):
            bad.add(name)
    return bad


def test_training_core_imports_no_io_modules():
    for path in PURE_MODULES:
        assert path.exists(), f"guarded module missing: {path}"
        bad = _violations(_imported_modules(path.read_text()))
        assert not bad, (
            f"{path.name} imports forbidden I/O module(s): {sorted(bad)}. "
            "The pure training core must not touch the web framework, the cloud, the "
            "ledger, or the tracker — move that side-effect into the shell and drive "
            "it from a yielded event."
        )
