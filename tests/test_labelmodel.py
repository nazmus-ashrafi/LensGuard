"""The reject-reason vocabulary the Label screen offers.

Small, but the ordering is a contract: the screen numbers these 1..n and those keys are
muscle memory within a labelling session. A vocabulary that reshuffles between two loads
would silently retag rejections.
"""

from __future__ import annotations

from lensguard import labelmodel


class TestVocabulary:
    def test_an_untouched_project_gets_the_defaults_in_order(self):
        assert labelmodel.vocabulary([]) == labelmodel.DEFAULT_FAILURE_TAGS
        assert labelmodel.vocabulary(None) == labelmodel.DEFAULT_FAILURE_TAGS

    def test_a_used_tag_is_promoted_not_duplicated(self):
        tags = labelmodel.vocabulary(["PROMPT_DRIFT"])
        assert tags[0]["value"] == "PROMPT_DRIFT"
        assert [t["value"] for t in tags].count("PROMPT_DRIFT") == 1
        assert len(tags) == len(labelmodel.DEFAULT_FAILURE_TAGS)

    def test_an_unknown_tag_keeps_its_own_name(self):
        tags = labelmodel.vocabulary(["OVER_SATURATED"])
        assert tags[0] == {"value": "OVER_SATURATED", "label": "Over saturated", "hint": ""}
        assert len(tags) == len(labelmodel.DEFAULT_FAILURE_TAGS) + 1, (
            "a project's own vocabulary is added to ours, never replaced by it"
        )

    def test_the_projects_own_order_is_preserved(self):
        tags = labelmodel.vocabulary(["TEXTURE_ARTIFACT", "IDENTITY_LOSS"])
        assert [t["value"] for t in tags[:2]] == ["TEXTURE_ARTIFACT", "IDENTITY_LOSS"]
