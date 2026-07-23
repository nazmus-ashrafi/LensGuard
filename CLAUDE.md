@AGENTS.md

## Claude Code

`AGENTS.md` above is the source of truth and is shared with every other coding
agent working this repo. Everything below is Claude-specific.

- **Read `NEXT.md` before planning anything.** Another agent may have worked this
  repo since your last session. Git log is the other half of that story.
- **Update `NEXT.md` before you stop.** It is the handoff baton. Your conversation
  is not visible to the next agent; that file is.
- Auto memory (`~/.claude/projects/.../memory/`) is **Claude-only and
  machine-local**. Codex and Antigravity cannot see it. Any decision that matters
  belongs in `NEXT.md` or `docs/`, not only in memory.
- Use plan mode for anything touching `lensguard/core/` or `lensguard/candidates/` —
  the derivation and the gate are where a plausible-looking bug is silent and
  expensive, and a wrong candidate score poisons every number downstream of it.
- `/code-review` before committing changes to `core/`, `candidates/`, or the ledger.
