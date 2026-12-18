"""Supply-chain guards for every workflow dependency.

GitHub Actions resolve tags such as ``@v7`` again on every run. Full commit SHAs make both
the read-only CI and write-enabled timestamp workflow run the code we reviewed. Downloaded
toolchains are exact too, so a future pnpm, Node, or uv release cannot silently change CI.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).parents[1]
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
TIMESTAMP_WORKFLOW = ROOT / ".github" / "workflows" / "timestamp.yml"
FULL_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
EXACT_OTS_REQUIREMENT = re.compile(r"opentimestamps-client==[^\s]+")

# The source archive on PyPI carries the package and its tests but not the repository's
# CI configuration, so these checks only apply to a checkout of the repository.
pytestmark = pytest.mark.skipif(
    not (CI_WORKFLOW.exists() and TIMESTAMP_WORKFLOW.exists()),
    reason="the GitHub workflow files are not part of the source archive",
)

REVIEWED_CI_ACTIONS = {
    "actions/checkout": "3d3c42e5aac5ba805825da76410c181273ba90b1",  # v7.0.1
    "astral-sh/setup-uv": "c771a70e6277c0a99b617c7a806ffedaca235ff9",  # v9.0.0
    "pnpm/setup": "84cb39b217b10273981911c288cd62326dc7c6d2",  # v2.0.2
    "actions/upload-artifact": "043fb46d1a93c77aae656e7c1c64a875d1fc6a0a",  # v7.0.1
}


def _action_dependencies(workflow: Path) -> list[tuple[str, str]]:
    lines = workflow.read_text(encoding="utf-8").splitlines()
    uses = [
        line.split("#", 1)[0].strip().removeprefix("- uses: ")
        for line in lines
        if line.split("#", 1)[0].strip().startswith("- uses: ")
    ]
    return [dependency.partition("@")[::2] for dependency in uses]


def test_every_external_action_is_pinned_to_a_full_commit_sha() -> None:
    for workflow in (CI_WORKFLOW, TIMESTAMP_WORKFLOW):
        dependencies = _action_dependencies(workflow)
        assert dependencies, f"{workflow.name} should contain external actions"
        for action, revision in dependencies:
            assert action and FULL_COMMIT_SHA.fullmatch(revision), (
                f"{action or workflow.name} is mutable; pin it to a full commit SHA"
            )


def test_ci_uses_the_reviewed_node_24_actions_and_exact_toolchains() -> None:
    dependencies = _action_dependencies(CI_WORKFLOW)
    for action, revision in dependencies:
        assert REVIEWED_CI_ACTIONS.get(action) == revision, (
            f"{action} is not the reviewed Node 24-compatible revision"
        )

    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    steps = [step for job in workflow["jobs"].values() for step in job["steps"]]
    pnpm_steps = [step for step in steps if step.get("uses", "").startswith("pnpm/setup@")]
    uv_steps = [
        step for step in steps if step.get("uses", "").startswith("astral-sh/setup-uv@")
    ]

    assert len(pnpm_steps) == 2, "web and wheel jobs must share the pinned JS toolchain"
    for step in pnpm_steps:
        assert step["with"] == {
            "version": "11.23.0",
            "runtime": "node@24.19.0",
            "cache": True,
            "cache-dependency-path": "web/pnpm-lock.yaml",
            "package-json-file": "web/package.json",
            "install": False,
        }

    assert len(uv_steps) == 2, "python and wheel jobs must share the pinned uv version"
    assert all(step["with"]["version"] == "0.12.1" for step in uv_steps)


def test_opentimestamps_client_is_pinned_to_one_exact_version() -> None:
    workflow = TIMESTAMP_WORKFLOW.read_text(encoding="utf-8")
    requirements = re.findall(r"uvx\s+--from\s+(\S+)\s+ots\s+(?:stamp|upgrade)", workflow)

    assert len(requirements) == 2, "guard every OpenTimestamps install in stamp and upgrade"
    assert len(set(requirements)) == 1, "stamp and upgrade must use the same client version"
    assert EXACT_OTS_REQUIREMENT.fullmatch(requirements[0]), (
        "opentimestamps-client is mutable; pin it with == to one exact version"
    )
