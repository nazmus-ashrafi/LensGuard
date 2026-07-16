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


def main() -> int:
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

    if violations:
        print(f"DRIFT: {len(violations)} stale-architecture reference(s) in active files:\n")
        for path, n, reason, line in violations:
            print(f"  {path}:{n}  [{reason}]")
            print(f"      {line[:100]}")
        print("\nFix the reference, or add a negation/fallback marker if it is deliberately historical.")
        return 1

    print("No architecture drift in active files. ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
