"""Supply-chain guards for the workflow that can commit to ``main``.

The timestamp workflow has ``contents: write``. Every external program it downloads must
therefore resolve to an immutable version: GitHub Actions by full commit SHA, and the Python
client by an exact package version.
"""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "timestamp.yml"
FULL_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
EXACT_OTS_REQUIREMENT = re.compile(r"opentimestamps-client==[^\s]+")


def test_write_enabled_actions_are_pinned_to_full_commit_shas() -> None:
    lines = [
        line.split("#", 1)[0].strip()
        for line in WORKFLOW.read_text(encoding="utf-8").splitlines()
    ]
    uses = [line.removeprefix("- uses: ") for line in lines if line.startswith("- uses: ")]

    assert uses, "timestamp workflow should contain external actions"
    for dependency in uses:
        action, separator, revision = dependency.partition("@")
        assert separator and FULL_COMMIT_SHA.fullmatch(revision), (
            f"{action or dependency} is mutable; pin it to a full 40-character commit SHA"
        )


def test_opentimestamps_client_is_pinned_to_one_exact_version() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    requirements = re.findall(r"uvx\s+--from\s+(\S+)\s+ots\s+(?:stamp|upgrade)", workflow)

    assert len(requirements) == 2, "guard every OpenTimestamps install in stamp and upgrade"
    assert len(set(requirements)) == 1, "stamp and upgrade must use the same client version"
    assert EXACT_OTS_REQUIREMENT.fullmatch(requirements[0]), (
        "opentimestamps-client is mutable; pin it with == to one exact version"
    )
