"""The CSV importer.

The load-bearing behaviour tested here is the provenance sweep: every column that is not a
first-class field and not a `<name>_score` candidate must land in `metadata`, and the
reserved fields and score columns must NOT — or the report would show a score as provenance
or lose the generation model silently.
"""

from __future__ import annotations

import pytest

from lensguard.cli import importer
from lensguard.ledger import db, store


@pytest.fixture
def ledger(tmp_path):
    with db.open_ledger(tmp_path / "lensguard.db") as conn:
        yield conn


def _write(tmp_path, header: str, *rows: str):
    csv_path = tmp_path / "corpus.csv"
    csv_path.write_text(header + "\n" + "\n".join(rows) + "\n")
    return csv_path


class TestProvenanceSweep:
    def test_unknown_columns_become_metadata(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score,method,seed,source",
            "a,calibration,images/a.png,accept,0.9,ip_adapter,42,unsplash",
        )
        importer.load(ledger, csv_path, project="p")
        meta = store.all_samples(ledger)[0]["metadata"]
        assert meta == {"method": "ip_adapter", "seed": "42", "source": "unsplash"}

    def test_reserved_and_score_columns_are_not_swept(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,reference,prompt,verdict,failure_tag,note,dino_score",
            "a,calibration,images/a.png,ref/a.png,a cat,reject,ARTIFACT,ugly,0.7",
        )
        importer.load(ledger, csv_path, project="p")
        # None of these belong in provenance: they are first-class fields or a candidate score.
        assert store.all_samples(ledger)[0]["metadata"] == {}

    def test_a_row_with_no_extra_columns_stores_no_metadata(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score",
            "a,calibration,images/a.png,accept,0.9",
        )
        importer.load(ledger, csv_path, project="p")
        assert store.all_samples(ledger)[0]["metadata"] == {}

    def test_blank_provenance_cells_are_dropped_not_stored_empty(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score,method,seed",
            "a,calibration,images/a.png,accept,0.9,ip_adapter,",
        )
        importer.load(ledger, csv_path, project="p")
        # An empty seed cell is an absence, not a stored empty string.
        assert store.all_samples(ledger)[0]["metadata"] == {"method": "ip_adapter"}
