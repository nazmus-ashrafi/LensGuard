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


class TestADeclaredVocabularyIsAuthoritative:
    """`lensguard.yaml` naming the reasons means those reasons and no others."""

    def test_a_declared_list_replaces_the_defaults(self):
        tags = labelmodel.vocabulary(declared=["BLURRY", "WRONG_COLOUR"])
        assert [t["value"] for t in tags] == ["BLURRY", "WRONG_COLOUR"], (
            "appending our suggestions to a list the author deliberately wrote would put "
            "tags in their failure pool they never sanctioned"
        )

    def test_a_declared_empty_list_means_no_vocabulary_at_all(self):
        # The honest shape for a corpus binarised from ratings: a rating carries no reason.
        assert labelmodel.vocabulary(declared=[]) == []

    def test_declaring_nothing_is_not_declaring_empty(self):
        assert labelmodel.vocabulary(declared=None) == labelmodel.DEFAULT_FAILURE_TAGS

    def test_a_declared_default_keeps_its_hint(self):
        tags = labelmodel.vocabulary(declared=["PROMPT_DRIFT"])
        assert tags[0]["hint"] == "it ignored what the prompt asked for"

    def test_a_declaration_beats_what_the_ledger_happens_to_contain(self):
        tags = labelmodel.vocabulary(used=["LEGACY_TAG"], declared=["BLURRY"])
        assert [t["value"] for t in tags] == ["BLURRY"]
