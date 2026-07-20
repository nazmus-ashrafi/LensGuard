"""The dataset brief — the plain-English request the failure loop produces.

Pure since Box 6: it renders whatever trend it is handed, so the rejection *source* can
change without this changing. That is what let the brief move from `failure_pool` to
`asset_verdicts` with byte-identical output.

The percentages are the load-bearing part. They are a share of REJECTIONS, not of assets —
an accepted asset is not a failure and must never enter the denominator, or the brief will
understate every failure mode as the product improves.
"""

from __future__ import annotations

from app.data import failures


def test_no_rejections_asks_for_nothing():
    assert failures.dataset_brief([]) == "No rejections logged yet — nothing to request."


def test_single_mode_is_all_of_it():
    brief = failures.dataset_brief([{"failure_vector": "TEXTURE_ARTIFACT", "count": 2}])
    assert "100% TEXTURE_ARTIFACT" in brief
    assert "closer detail shots" in brief


def test_percentages_are_a_share_of_rejections():
    brief = failures.dataset_brief([
        {"failure_vector": "PROMPT_DRIFT", "count": 3},
        {"failure_vector": "IDENTITY_LOSS", "count": 1},
    ])
    assert "75% PROMPT_DRIFT" in brief
    assert "25% IDENTITY_LOSS" in brief


def test_ranking_is_preserved_from_the_caller():
    """The query orders by frequency; the renderer must not reorder it."""
    brief = failures.dataset_brief([
        {"failure_vector": "PROMPT_DRIFT", "count": 5},
        {"failure_vector": "TEXTURE_ARTIFACT", "count": 1},
    ])
    assert brief.index("PROMPT_DRIFT") < brief.index("TEXTURE_ARTIFACT")


def test_every_failure_vector_has_an_instruction():
    """A tag with no request would render 'investigate.', which asks the reader for nothing."""
    for vector in failures.FAILURE_VECTORS:
        brief = failures.dataset_brief([{"failure_vector": vector, "count": 1}])
        assert "investigate." not in brief, f"{vector} has no entry in _BRIEF"


def test_model_version_is_named_when_given():
    brief = failures.dataset_brief(
        [{"failure_vector": "PROMPT_DRIFT", "count": 1}], model_version="v1.0.0"
    )
    assert "model v1.0.0" in brief
