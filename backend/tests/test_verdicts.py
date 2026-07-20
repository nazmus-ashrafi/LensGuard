"""The live-verdict writer — BigQuery mocked at the boundary.

Two assertions here are load-bearing.

**An ACCEPT cannot carry a failure tag.** An "accepted failure" is a contradiction, and one
that reached the table would put noise straight into the dataset brief — the plain-English
specification handed to whoever produces the training images.

**`scores_were_blind` defaults to True and is recorded, not assumed.** A verdict given while
the scores were on screen is anchored to the machine's opinion, and a threshold later fitted
to anchored labels is circular. The flag is what lets a future derivation filter on the fact
rather than on somebody's memory of how the UI behaved.
"""

from __future__ import annotations

import pytest

from app.data import verdicts
from app.storage import bigquery as bq


def _capture(monkeypatch) -> dict:
    captured = {}
    monkeypatch.setattr(bq, "insert", lambda table, row: captured.update(table=table, row=row))
    return captured


class TestSubmitVerdict:
    def test_accept_builds_the_row(self, monkeypatch):
        captured = _capture(monkeypatch)
        verdict_id = verdicts.submit_verdict(
            asset_id="a1", verdict="ACCEPT", owner_session_id="s1"
        )

        assert captured["table"] == "asset_verdicts"
        row = captured["row"]
        assert row["asset_id"] == "a1"
        assert row["verdict"] == "ACCEPT"
        assert row["failure_vector"] is None
        assert row["note"] is None
        assert row["verdict_id"] == verdict_id
        assert "created_at" in row

    def test_reject_carries_its_tag_and_note(self, monkeypatch):
        captured = _capture(monkeypatch)
        verdicts.submit_verdict(
            asset_id="a1",
            verdict="REJECT",
            owner_session_id="s1",
            failure_vector="TEXTURE_ARTIFACT",
            note="the surface looks like snow mixed with asphalt",
        )
        row = captured["row"]
        assert row["verdict"] == "REJECT"
        assert row["failure_vector"] == "TEXTURE_ARTIFACT"
        assert row["note"].startswith("the surface")

    def test_an_accepted_failure_is_refused(self, monkeypatch):
        _capture(monkeypatch)
        with pytest.raises(ValueError, match="ACCEPT cannot carry"):
            verdicts.submit_verdict(
                asset_id="a1",
                verdict="ACCEPT",
                owner_session_id="s1",
                failure_vector="TEXTURE_ARTIFACT",
            )

    def test_unknown_verdict_is_refused(self, monkeypatch):
        _capture(monkeypatch)
        with pytest.raises(ValueError, match="unknown verdict"):
            verdicts.submit_verdict(asset_id="a1", verdict="MAYBE", owner_session_id="s1")

    def test_unknown_failure_vector_is_refused(self, monkeypatch):
        """The taxonomy is shared with the failure pool; an invented tag would break the brief."""
        _capture(monkeypatch)
        with pytest.raises(ValueError, match="unknown failure_vector"):
            verdicts.submit_verdict(
                asset_id="a1",
                verdict="REJECT",
                owner_session_id="s1",
                failure_vector="VIBES_OFF",
            )

    def test_nothing_is_written_when_validation_fails(self, monkeypatch):
        captured = _capture(monkeypatch)
        with pytest.raises(ValueError):
            verdicts.submit_verdict(
                asset_id="a1", verdict="ACCEPT", owner_session_id="s1",
                failure_vector="TEXTURE_ARTIFACT",
            )
        assert captured == {}, "a refused verdict must not reach the table"


class TestBlindnessFlag:
    def test_defaults_to_blind(self, monkeypatch):
        """The product hides scores until the visitor decides, so blind is the default."""
        captured = _capture(monkeypatch)
        verdicts.submit_verdict(asset_id="a1", verdict="ACCEPT", owner_session_id="s1")
        assert captured["row"]["scores_were_blind"] is True

    def test_records_an_anchored_verdict_honestly(self, monkeypatch):
        """If a caller ever shows the scores first, that fact must survive to the table."""
        captured = _capture(monkeypatch)
        verdicts.submit_verdict(
            asset_id="a1", verdict="ACCEPT", owner_session_id="s1", scores_were_blind=False
        )
        assert captured["row"]["scores_were_blind"] is False


class TestDeduplication:
    def test_reads_take_the_latest_verdict_per_asset(self, monkeypatch):
        """A double-click appends twice; every read must still see one verdict.

        Asserted on the SQL rather than against a live table: the guarantee is the window
        function, and losing it would silently inflate the dataset brief.
        """
        seen: list[str] = []
        monkeypatch.setattr(bq, "query", lambda sql, params=None: seen.append(sql) or [])

        verdicts.latest_verdicts()
        verdicts.rejection_trends()
        verdicts.verdict_counts()

        for sql in seen:
            assert "ROW_NUMBER()" in sql
            assert "PARTITION BY asset_id" in sql
            assert "rn = 1" in sql

    def test_rejection_trends_counts_only_rejects(self, monkeypatch):
        seen: list[str] = []
        monkeypatch.setattr(bq, "query", lambda sql, params=None: seen.append(sql) or [])
        verdicts.rejection_trends()
        assert "verdict = 'REJECT'" in seen[0]
        assert "failure_vector IS NOT NULL" in seen[0]
