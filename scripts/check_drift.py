#!/usr/bin/env python3
"""Drift guard: fail if the retired CPU/FastAPI architecture creeps back.

The 2026-07 pivot (ADR 0001) moved LensGuard from free-CPU + FastAPI to ZeroGPU +
native Gradio. Stale binding instructions once nearly made an agent build the wrong
app. This check scans the ACTIVE control-plane + product source for retired terms so
that pivot cannot silently reverse.

A line is a violation only if it contains a forbidden term AND no "allow marker"
(a word like 'fallback', 'not', 'no longer', 'anti-pattern', '❌') — so legitimate
negations and documented fallbacks pass.

This is a DETECTOR, not a fixer. It only reports. Per AGENTS.md rule 7, an agent
that finds drift must surface it to the driver and WAIT — never auto-rewrite the
control plane. Detect → report → wait.

Scanned: AGENTS.md x3, README.md, .env.example x2, and product source
(backend/app, frontend/src). NOT scanned: docs/ (gitignored history), benchmark/
Space-harness scripts (allowed to compare CPU/tiny-sd), this file.

    python3 scripts/check_drift.py     # exit 1 on any violation
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Files/dirs that must reflect the CURRENT architecture.
SCAN = [
    "AGENTS.md",
    "backend/AGENTS.md",
    "frontend/AGENTS.md",
    "README.md",
    "backend/.env.example",
    "frontend/.env.example",
    "backend/app",       # product source (recursed)
    "frontend/src",      # product source (recursed, when it exists)
]

# Retired terms that should not appear as live architecture.
FORBIDDEN = {
    r"\bFastAPI\b": "FastAPI (backend is native Gradio)",
    r"\buvicorn\b": "uvicorn (no self-run server)",
    r"\bEventSource\b": "EventSource / SSE (use @gradio/client streaming)",
    r"\bSSE\b": "SSE (use the Gradio generator stream)",
    r"mount_gradio_app": "gr.mount_gradio_app (breaks ZeroGPU detection)",
    r"VITE_API_BASE_URL": "VITE_API_BASE_URL (use VITE_SPACE_ID)",
    r"ALLOWED_ORIGINS": "ALLOWED_ORIGINS / CORS (no FastAPI server)",
    r"segmind/tiny-sd": "tiny-sd as primary (full SD 1.5 is primary; tiny-sd = fallback)",
    r"\bCPU only\b": "'CPU only' (target is ZeroGPU)",
    r"\bno GPU\b": "'no GPU' (ZeroGPU is the target)",
    r"60-day|60 day": "60-day retention (it is 30 days)",
}

# If a violating line contains any of these, it is a legitimate negation/history/
# assertion-of-the-current-architecture — not drift.
ALLOW = [
    # negation / history markers
    "fallback", "degraded", "not ", "no longer", "instead", "breaks", "broke",
    "❌", "anti-pattern", "rejected", "avoid", "never", "don't", "do not", "was ",
    "pre-pivot", "historical",
    # bare "no X" negations that enumerate what we DON'T use
    "there is no", "no sse", "no eventsource", "no fastapi", "no rest",
    "no lock", "no background", "no self-run", "no run state",
    # assertions of the current architecture (a line naming these is not drift)
    "native gradio", "@gradio/client", "generator stream", "the backend is gradio",
]


def iter_files():
    for entry in SCAN:
        p = ROOT / entry
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and f.suffix in {".py", ".ts", ".tsx", ".md", ".txt", ".example"}:
                    yield f


def _norm(s: str) -> str:
    # markdown wraps and backticks split phrases ("no `EventSource`"); strip them
    # so allow-markers match the plain words.
    return s.lower().replace("`", "").replace("*", "")


# --- Check 2: the module layout is a claim about the filesystem ------------------
#
# architecture.md §8 draws the backend tree and marks each entry ✅ (built) or
# ⏳ (designed, not built). That is not prose — it is a set of assertions a machine
# can check, and an unchecked mirror of a moving filesystem drifts by construction.
# We verified §8 by hand once; it was stale 40 minutes later. So: verify it every run.
#
# Parses the tree by indentation (4 chars per level) to rebuild each full path.

ARCH_DOC = ROOT / "docs" / "architecture.md"
LAYOUT_ROOT = "backend/"                       # the tree's root line
TREE_ENTRY = re.compile(r"^([│ ]*)[├└]── (\S+)")


def _module_layout_claims(text: str) -> list[tuple[str, bool]]:
    """[(path, should_exist)] for every ✅/⏳-marked file in the §8 tree."""
    claims: list[tuple[str, bool]] = []
    stack: list[str] = []
    in_tree = False
    for line in text.splitlines():
        if line.strip() == LAYOUT_ROOT:
            in_tree, stack = True, []
            continue
        if in_tree and line.startswith("```"):
            break                                # end of the code fence
        m = TREE_ENTRY.match(line)
        if not (in_tree and m):
            continue                             # comment continuation lines etc.
        depth = len(m.group(1)) // 4
        name = m.group(2)
        del stack[depth:]
        if name.endswith("/"):
            stack.append(name.rstrip("/"))
            continue                             # dirs: structure only, not asserted
        if "✅" not in line and "⏳" not in line:
            continue                             # unmarked (e.g. "clip.py · lpips.py")
        path = "/".join([LAYOUT_ROOT.rstrip("/"), *stack[:depth], name])
        claims.append((path, "✅" in line))
    return claims


# Real source files §8 is expected to account for. __init__.py is a structural
# package marker, not a module worth documenting.
LAYOUT_SCAN = ["backend/app", "backend/scripts"]
LAYOUT_SKIP = {"__init__.py"}


def _files_on_disk() -> list[str]:
    found = []
    for entry in LAYOUT_SCAN:
        for f in sorted((ROOT / entry).rglob("*.py")):
            if "__pycache__" in f.parts or f.name in LAYOUT_SKIP:
                continue
            found.append(str(f.relative_to(ROOT)))
    return found


def check_module_layout() -> list[str]:
    if not ARCH_DOC.exists():
        return []                                # docs/ is gitignored; skip if absent
    claims = _module_layout_claims(ARCH_DOC.read_text(errors="ignore"))
    if not claims:
        return ["architecture.md §8: could not parse any ✅/⏳ entries — has the tree "
                "format changed? This check is now blind; fix it or remove it."]

    problems = []

    # (a) Is every claim §8 makes true?
    for path, should_exist in claims:
        exists = (ROOT / path).exists()
        if should_exist and not exists:
            problems.append(f"§8 marks {path} as ✅ BUILT, but the file does not exist")
        elif not should_exist and exists:
            problems.append(f"§8 marks {path} as ⏳ NOT BUILT, but the file exists")

    # (b) Does §8 account for everything that exists? Without this the check is
    # half-blind: a module nobody documented is not a false claim, it is an ABSENT
    # one — and absence is exactly how §8 drifted the first time.
    claimed = {path for path, _ in claims}
    for path in _files_on_disk():
        if path not in claimed:
            problems.append(f"{path} exists but §8 does not list it (undocumented module)")

    return problems


def main() -> int:
    layout_problems = check_module_layout()

    violations = []
    for f in iter_files():
        lines = f.read_text(errors="ignore").splitlines()
        for i, line in enumerate(lines):
            # An allow-marker may sit on this line or the next (a wrapped bullet).
            context = _norm(line + " " + (lines[i + 1] if i + 1 < len(lines) else ""))
            if any(m in context for m in ALLOW):
                continue
            for pattern, reason in FORBIDDEN.items():
                if re.search(pattern, line, re.IGNORECASE):
                    violations.append((f.relative_to(ROOT), i + 1, reason, line.strip()))

    failed = False

    if violations:
        failed = True
        print(f"DRIFT: {len(violations)} stale-architecture reference(s) in active files:\n")
        for path, n, reason, line in violations:
            print(f"  {path}:{n}  [{reason}]")
            print(f"      {line[:100]}")
        print("\nFix the reference, or add a negation/fallback marker if it is deliberately historical.")

    if layout_problems:
        failed = True
        print(f"\nDRIFT: architecture.md §8 disagrees with the filesystem "
              f"({len(layout_problems)} problem(s)):\n")
        for problem in layout_problems:
            print(f"  {problem}")
        print("\nUpdate §8's tree, or the file it claims. §8 is a machine-checked "
              "inventory — do not let it become a story about the code.")

    if failed:
        return 1

    print("No architecture drift in active files. ✓")
    print("architecture.md §8 matches the filesystem. ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
