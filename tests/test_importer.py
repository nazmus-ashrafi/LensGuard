"""The CSV importer.

The load-bearing behaviour tested here is the provenance sweep: every column that is not a
first-class field and not a `<name>_score` candidate must land in `metadata`, and the
reserved fields and score columns must NOT — or the report would show a score as provenance
or lose the generation model silently.
"""

from __future__ import annotations

import pytest
from click import unstyle
from typer.testing import CliRunner

from lensguard.cli import importer, main
from lensguard.ledger import db, store


@pytest.fixture
def ledger(tmp_path):
    with db.open_ledger(tmp_path / "lensguard.db") as conn:
        yield conn


def _write(tmp_path, header: str, *rows: str):
    csv_path = tmp_path / "corpus.csv"
    fields = header.split(",")
    data = [row.split(",") for row in rows]
    if len(data) == 1:
        other = data[0].copy()
        other[:2] = ["b", "heldout"]
        other[fields.index("image")] = "b.png"
        data.append(other)
    # Each split needs both verdicts; pad with rows the tests do not look at.
    sid, split, verdict = (fields.index(k) for k in ("sample_id", "split", "verdict"))
    for side in ("calibration", "heldout"):
        for wanted in ("accept", "reject"):
            if not any(r[split] == side and r[verdict] == wanted for r in data):
                pad = data[0].copy()
                pad[sid], pad[split], pad[verdict] = f"pad-{side}-{wanted}", side, wanted
                pad[fields.index("image")] = f"{pad[sid]}.png"
                for column in importer.candidate_columns(fields).values():
                    pad[fields.index(column)] = pad[fields.index(column)] or "0.5"
                data.append(pad)
    # Every image differs in content: one output image cannot be on both sides of the split.
    for name in {row[fields.index(k)] for k in ("image", "reference") if k in fields for row in data}:
        image = tmp_path / name
        image.parent.mkdir(exist_ok=True)
        image.write_bytes(name.encode())
    for column in importer.candidate_columns(fields).values():
        for suffix, default in (("source", "self"), ("snapshot", "v1")):
            key = f"{column}_{suffix}"
            if key not in fields:
                fields.append(key)
                for row in data:
                    row.append(default if row[fields.index(column)] else "")
    csv_path.write_text("\n".join(",".join(row) for row in [fields, *data]), encoding="utf-8")
    return csv_path


@pytest.mark.parametrize("field", ["dino_score_source", "dino_score_snapshot"])
def test_conflicting_score_declarations_are_refused_before_writing(tmp_path, ledger, field):
    csv_path = _write(
        tmp_path,
        f"sample_id,split,image,verdict,dino_score,{field}",
        "a,calibration,a.png,accept,0.8,first",
        "b,heldout,b.png,reject,0.1,second",
    )
    with pytest.raises(importer.CorpusError, match=field):
        importer.load(ledger, csv_path, project="p")
    assert store.counts(ledger)["samples"] == 0


def test_each_metric_can_have_its_own_source(tmp_path, ledger):
    csv_path = _write(
        tmp_path,
        "sample_id,split,image,verdict,dino_score,dino_score_source,clipi_score,clipi_score_source",
        "a,calibration,a.png,accept,0.8,Lab A,0.7,Lab B",
        "b,heldout,b.png,reject,0.2,Lab A,0.3,Lab B",
    )
    importer.load(ledger, csv_path, project="p")
    origins = store.score_provenance(ledger)
    assert origins["dino"] == {"origin": "imported", "source": "Lab A"}
    assert origins["clipi"] == {"origin": "imported", "source": "Lab B"}
    assert store.rows_for_split(ledger, "calibration")[0]["metadata"] == {}


class TestProvenanceSweep:
    def test_unknown_columns_become_metadata(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score,method,seed,source",
            "a,calibration,images/a.png,accept,0.9,ip_adapter,42,unsplash",
        )
        importer.load(ledger, csv_path, project="p")
        meta = store.rows_for_split(ledger, "calibration")[0]["metadata"]
        assert meta == {"method": "ip_adapter", "seed": "42", "source": "unsplash"}

    @pytest.mark.parametrize("column", ["note", "failure_tag"])
    def test_annotation_is_sample_metadata(self, tmp_path, ledger, column):
        csv_path = _write(
            tmp_path,
            f"sample_id,split,image,verdict,clip_score,{column}",
            "a,calibration,a.png,reject,0.2,Soft edges",
        )
        importer.load(ledger, csv_path, project="p")
        assert store.rows_for_split(ledger, "calibration")[0]["metadata"] == {column: "Soft edges"}

    def test_reserved_and_score_columns_are_not_swept(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,reference,prompt,verdict,dino_score",
            "a,calibration,images/a.png,ref/a.png,a cat,reject,0.7",
        )
        importer.load(ledger, csv_path, project="p")
        # None of these belong in provenance: they are first-class fields or a candidate score.
        assert store.rows_for_split(ledger, "calibration")[0]["metadata"] == {}

    def test_a_row_with_no_extra_columns_stores_no_metadata(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score",
            "a,calibration,images/a.png,accept,0.9",
        )
        importer.load(ledger, csv_path, project="p")
        assert store.rows_for_split(ledger, "calibration")[0]["metadata"] == {}

    def test_blank_provenance_cells_are_dropped_not_stored_empty(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score,method,seed",
            "a,calibration,images/a.png,accept,0.9,ip_adapter,",
        )
        importer.load(ledger, csv_path, project="p")
        # An empty seed cell is an absence, not a stored empty string.
        assert store.rows_for_split(ledger, "calibration")[0]["metadata"] == {"method": "ip_adapter"}


class TestImportedVerdictsClaimOnlyWhatIsKnown:
    """`import` used to write `scores_were_blind=True` — asserting a fact it cannot check.

    A CSV records what a human decided. It carries nothing about whether a score was on
    screen when they decided it, and the entire derivation rests on that having been false.
    """

    def test_verdicts_are_recorded_as_imported(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score",
            "a,calibration,images/a.png,accept,0.9",
        )
        importer.load(ledger, csv_path, project="p")
        label = store.latest_labels(ledger)["a"]
        assert label["provenance"] == "imported"
        assert label["scores_were_blind"] == 0, (
            "blindness is the source's claim; import must not manufacture it"
        )

    def test_the_report_says_imported_rather_than_circular(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,clip_score",
            "a,calibration,images/a.png,accept,0.9",
            "b,heldout,images/b.png,reject,0.2",
        )
        summary = importer.load(ledger, csv_path, project="p")
        assert summary["counts"]["label_provenance"] == "imported"
        assert summary["counts"]["all_labels_blind"] is True, (
            "an imported corpus is unverified, not tainted — the circularity warning is "
            "about labels this tool watched being made"
        )


def test_import_requires_scores_and_verdicts(tmp_path, ledger):
    path = _write(
        tmp_path, "sample_id,split,image,verdict",
        "a,calibration,a.png,", "b,heldout,b.png,",
    )
    with pytest.raises(importer.CorpusError, match="_score"):
        importer.load(ledger, path, project="p")
    assert store.project_name(ledger) is None


def test_import_refuses_a_second_experiment_without_altering_the_first(tmp_path, ledger):
    csv = _write(tmp_path, "sample_id,split,image,verdict,x_score", "a,calibration,a.png,accept,0.9")
    importer.load(ledger, csv, project="original")
    with pytest.raises(importer.CorpusError, match="already imported"):
        importer.load(ledger, csv, project="second")
    assert store.project_name(ledger) == "original"
    assert len(store.latest_labels(ledger)) == 4  # two rows plus the two padding rows


class TestEveryImportedRowIsComplete:
    """Refused at import, so the gap never reaches `bake-off` or the Studio."""

    def test_an_empty_score_cell_is_refused_with_its_row(self, tmp_path, ledger):
        csv_path = _write(
            tmp_path,
            "sample_id,split,image,verdict,dino_score",
            "a,calibration,a.png,accept,0.9",
            "b,heldout,b.png,reject,",
        )
        with pytest.raises(importer.CorpusError, match="Row 3 has no value in `dino_score`"):
            importer.load(ledger, csv_path, project="p")
        assert store.counts(ledger)["samples"] == 0

    def test_a_split_with_one_verdict_is_refused(self, tmp_path, ledger):
        rows = [
            "a,calibration,a.png,accept,0.9", "b,calibration,b.png,reject,0.1",
            "c,heldout,a.png,accept,0.8", "d,heldout,b.png,accept,0.7",
        ]
        csv_path = tmp_path / "corpus.csv"
        for name in ("a.png", "b.png"):
            (tmp_path / name).write_bytes(b"image")
        csv_path.write_text(
            "sample_id,split,image,verdict,dino_score,dino_score_source,dino_score_snapshot\n"
            + "".join(f"{r},self,v1\n" for r in rows), encoding="utf-8",
        )
        with pytest.raises(importer.CorpusError, match="heldout rows need both"):
            importer.load(ledger, csv_path, project="p")
        assert store.counts(ledger)["samples"] == 0


@pytest.mark.parametrize(("header", "rows", "message"), [
    ("sample_id,split,image,verdict,dino_score,dino_score", ["a,calibration,a.png,accept,1,2"],
     "Row 1 contains duplicate CSV column names."),
    ("sample_id,split,image,verdict,dino_score", ["a,calibration,a.png,accept,1,2"],
     "Row 2 has more values than CSV columns."),
    ("sample_id,split,image,verdict,dino_score", [], "has a header but no rows."),
    ("sample_id,split,image,verdict,dino_score,dino_score_snapshot,dino_score_source",
     ["a,calibration,a.png,accept,1,v1,Lab", "b,calibration,b.png,reject,0,v1,Lab"],
     "Row 3 ends the CSV without a `split` of heldout."),
])
def test_a_damaged_table_is_refused_with_its_row(tmp_path, header, rows, message):
    table = tmp_path / "corpus.csv"
    table.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    result = CliRunner().invoke(main.app, ["import", str(table)])
    assert result.exit_code == 1, result.output
    assert message in unstyle(result.output)
    assert not (tmp_path / db.DB_FILENAME).exists()
