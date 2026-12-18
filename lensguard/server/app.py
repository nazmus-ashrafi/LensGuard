"""The local server: the Studio and its JSON API, one process, one port.

Binds `127.0.0.1` only. Nothing here is exposed to the network, there is no login, and no
image ever leaves the machine — which is why the API can be this plain.

**Reading is never computing.** `GET /api/report` returns the *stored* result of the last
bake-off and cannot start a new one. Opening the report, refreshing it, or leaving a tab
open overnight must not be capable of re-reading the held-out split; running a bake-off is
an explicit act. That constraint is the reason the route is a lookup rather than a call
into `bakeoff.run`.

Images are served **by sample id**, never by path. The client cannot name a file, so there
is no traversal surface: the id is resolved against the ledger and the result is checked to
sit inside the project directory before a single byte is read.

**The labelling routes are the one place the server writes what the product measures.**
Every verdict is committed on its own request, so the browser can crash between any two
images without costing one; and the queue they read from cannot carry a score, which is
what makes "blind" a property of the API rather than a promise the UI makes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from lensguard import demo, labelmodel, project
from lensguard.core import leaderboard
from lensguard.ledger import db, store

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class NoteBody(BaseModel):
    """A human's comment on one sample.

    Bounded because it is stored verbatim and rendered in a table; a note is a sentence
    about an image, not a document. Empty clears it.
    """

    note: str = Field(default="", max_length=2000)


class LabelBody(BaseModel):
    """One blind verdict, as the Label screen submits it.

    There is no `scores_were_blind` field: the client does not get to make that claim. The
    server checks the ledger and records what it found, which is the difference between an
    auditable fact and an assertion.
    """

    verdict: Literal["accept", "reject"]
    failure_tag: str | None = Field(default=None, max_length=120)
    note: str = Field(default="", max_length=2000)


def create_app(project_root: Path) -> FastAPI:
    project_root = project_root.resolve()
    ledger_path = project_root / db.DB_FILENAME

    # Read once, at startup, and let a broken config stop the server rather than surface
    # as a 500 on whichever screen happens to read it first. Absent is fine and common —
    # a project created by `import` has no YAML — and the defaults are the minimal config's.
    config_path = project.find(project_root)
    config = project.load(config_path) if config_path else None

    app = FastAPI(
        title="LensGuard Studio",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    def ledger():
        if not ledger_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No ledger at {ledger_path}. Run `lensguard import` in this "
                "directory first.",
            )
        return db.connect(ledger_path)

    def project_sources(conn) -> dict:
        try:
            sources = store.score_provenance(conn)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if demo.is_demo_project(project_root) and any(
            p["origin"] == "unknown" for p in sources.values()
        ):
            scores = {
                (row["sample_id"], row["candidate"]): row["value"]
                for row in conn.execute("SELECT sample_id, candidate, value FROM scores")
            }
            if demo.matches_packaged_scores(scores):
                for entry in sources.values():
                    if entry["origin"] == "unknown":
                        entry.update(origin=store.IMPORTED, source=demo.SCORE_SOURCE)
        return sources

    @app.get("/api/project")
    def get_project() -> dict:
        """The project chip: name, counts, and whether every label was blind.

        `explanations` carries each candidate's `measures` / `misses` from the config, so
        the Report can say what a number is blind to *for this project's* candidates. It
        replaces a table of the three metrics the demo app happened to use, which could
        only ever explain those three.
        """
        conn = ledger()
        try:
            counts = store.counts(conn)
            return {
                "name": store.project_name(conn),
                "root": str(project_root),
                "candidates": store.candidates_present(conn),
                "score_provenance": project_sources(conn),
                "coverage": store.coverage(conn),
                "description": config.description if config else "",
                "explanations": [
                    {
                        "candidate": c.name,
                        "measures": c.measures,
                        "misses": c.misses,
                        "higher_is_better": c.higher_is_better,
                    }
                    for c in (config.candidate_list if config else [])
                    # A candidate declared but never scored explains nothing yet, and a
                    # row about a number that is not on the page is noise.
                    if c.measures or c.misses
                ],
                **counts,
            }
        finally:
            conn.close()

    @app.get("/api/report")
    def get_report() -> dict:
        """The last bake-off's frozen result. Never computes a new one."""
        conn = ledger()
        try:
            run = store.latest_run(conn)
            if run is None:
                raise HTTPException(
                    status_code=404,
                    detail="No bake-off has been run yet. Run `lensguard bake-off`.",
                )
            report = json.loads(run["metrics"])
            legacy_estimate = report["honesty"].get("labels_to_separate")
            if type(legacy_estimate) in (int, float):
                report["honesty"]["labels_to_separate"] = leaderboard.rough_label_scale(
                    legacy_estimate
                )
            # Presentation context only; it does not enter the frozen result or its maths.
            # The packaged benchmark has known provenance, so the Studio can avoid treating
            # it like an arbitrary user-imported CSV while still describing it honestly.
            report["demo"] = demo.is_demo_project(project_root)
            if report["demo"] and "score_provenance" not in report:
                scores = {
                    (row["sample_id"], key.removesuffix("_score")): value
                    for row in report["samples"]
                    for key, value in row.items()
                    if key.endswith("_score") and value is not None
                }
                if demo.matches_packaged_scores(scores):
                    report["score_provenance"] = {
                        name: {"origin": store.IMPORTED, "source": demo.SCORE_SOURCE}
                        for _, name in scores
                    }
            # The contamination counter, surfaced where the numbers it qualifies are read.
            report["holdout_queries"] = [dict(q) for q in store.holdout_queries(conn)]
            return report
        finally:
            conn.close()

    @app.get("/api/samples")
    def get_samples() -> list[dict]:
        """The whole corpus, labelled or not.

        Deliberately independent of `/api/report`: browsing what you have is a different
        job from reading a derivation, and it must work before any bake-off has been run.
        """
        conn = ledger()
        try:
            return store.all_samples(conn)
        finally:
            conn.close()

    @app.get("/api/failures")
    def get_failures() -> dict:
        """What the rejections say the dataset is missing.

        Also independent of a bake-off — the failure pool is human judgement, and it is
        readable the moment labelling starts rather than after a derivation validates.
        """
        conn = ledger()
        try:
            return store.failure_summary(conn)
        finally:
            conn.close()

    def _label_state(conn) -> dict:  # noqa: ANN001 - sqlite3.Connection, kept local
        """Counts straight from the ledger, so the screen never tallies its own progress.

        The class-balance warning is drawn from these numbers, and a warning about the
        corpus has to be computed from the corpus rather than from what this browser tab
        happens to remember doing.
        """
        counts = store.counts(conn)
        return {
            "samples": counts["samples"],
            "labelled": counts["labelled"],
            "verdicts": counts["verdicts"],
        }

    @app.get("/api/label/queue")
    def get_label_queue() -> dict:
        """Everything the Label screen needs, and deliberately nothing else.

        🔴 **No score appears in this payload and none is reachable from it.** The queue is
        built by `store.unlabelled_samples`, which never joins the scores table — see its
        docstring for why that is structural rather than a matter of care. A blind label is
        the foundation the derivation stands on, and a leak here would not crash: it would
        quietly produce a threshold fitted to anchored verdicts.

        The queue holds only unlabelled samples in a fixed order, which is all resumability
        needs — there is no cursor to store and nothing to get out of sync with the ledger.
        """
        conn = ledger()
        try:
            return {
                "queue": store.unlabelled_samples(conn),
                "failure_tags": labelmodel.vocabulary(
                    store.failure_tags_used(conn),
                    declared=config.labels.failure_tags if config else None,
                ),
                # A rating-derived corpus has no reject vocabulary because a rating
                # carries no reason. The screen says that plainly instead of offering
                # tags that would mean nothing in this project's failure pool.
                "label_type": config.labels.type if config else "verdict",
                "counts": _label_state(conn),
            }
        finally:
            conn.close()

    @app.post("/api/labels/{sample_id}")
    def post_label(sample_id: str, body: LabelBody) -> dict:
        """Commit one verdict. Returns before the client renders the next image.

        `scores_were_blind` is **measured, not accepted from the client**: the ledger is
        asked whether this sample already carries a score. Today the answer is always no
        during labelling — nothing computes scores before `bake-off`, which is why the
        pipeline is ordered that way — but a checked claim survives that changing and a
        hardcoded one does not.
        """
        conn = ledger()
        try:
            if store.image_path_for(conn, sample_id) is None:
                raise HTTPException(status_code=404, detail=f"No sample {sample_id!r}.")
            store.add_label(
                conn,
                sample_id,
                body.verdict,
                provenance=store.STUDIO,
                scores_were_blind=not store.has_score(conn, sample_id),
                # A tag on an accept would be recorded and then never read: the failure
                # pool groups rejections. Dropping it keeps the ledger honest about what a
                # verdict meant.
                failure_tag=(body.failure_tag or None) if body.verdict == "reject" else None,
                note=body.note.strip() or None,
            )
            conn.commit()
            return _label_state(conn)
        finally:
            conn.close()

    @app.post("/api/labels/{sample_id}/undo")
    def undo_label(sample_id: str) -> dict:
        """Retract the current verdict by appending one that says "no verdict".

        Nothing is deleted. The history of what was decided, and then undone, stays in the
        ledger — those decisions are the most expensive thing in the project, and an undo
        is a human changing their mind, which is itself worth keeping.
        """
        conn = ledger()
        try:
            existing = store.latest_labels(conn).get(sample_id)
            if existing is None or existing["verdict"] is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"{sample_id} carries no verdict, so there is nothing to undo.",
                )
            store.add_label(
                conn,
                sample_id,
                None,
                provenance=store.STUDIO,
                scores_were_blind=not store.has_score(conn, sample_id),
            )
            conn.commit()
            return _label_state(conn)
        finally:
            conn.close()

    @app.post("/api/samples/{sample_id}/note")
    def put_note(sample_id: str, body: NoteBody) -> dict:
        """Attach or replace a human's comment on a sample.

        Labels are append-only, so this writes a **new** row carrying the existing verdict,
        tag and blindness flag with the new note. The earlier text stays in the history.

        🔴 `provenance` and `scores_were_blind` are carried forward rather than recomputed.
        A note is usually
        written later, on the Dataset screen, with scores plainly in view — but the
        *verdict* was still made blind, and letting an annotation flip that flag would put
        a "these numbers cannot be trusted" banner on a report that is perfectly sound.

        Notes are also absent from the bake-off's `inputs_hash`, so commenting never
        invalidates a cached run: it changes what a human said *about* an image, not what
        they decided.
        """
        conn = ledger()
        try:
            existing = store.latest_labels(conn).get(sample_id)
            if existing is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"{sample_id} has no verdict yet, so there is nothing to annotate.",
                )
            store.add_label(
                conn,
                sample_id,
                existing["verdict"],
                provenance=existing["provenance"],
                scores_were_blind=bool(existing["scores_were_blind"]),
                failure_tag=existing["failure_tag"],
                note=body.note.strip() or None,
            )
            conn.commit()
            return {"sample_id": sample_id, "note": body.note.strip() or None}
        finally:
            conn.close()

    def _serve(sample_id: str, relative: str | None) -> FileResponse:
        if relative is None:
            raise HTTPException(status_code=404, detail=f"No image for {sample_id!r}.")
        path = (project_root / relative).resolve()
        # The id came from the ledger, not the client, so this should be unreachable —
        # which is exactly why it is checked. A stored path is still data, and data that
        # escapes the project directory would turn a lookup into a file-read primitive.
        if not path.is_relative_to(project_root):
            raise HTTPException(status_code=403, detail="Image lies outside the project.")
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"{relative} is recorded for {sample_id} but is not on disk.",
            )
        return FileResponse(path)

    @app.get("/api/images/{sample_id}")
    def get_image(sample_id: str) -> FileResponse:
        conn = ledger()
        try:
            return _serve(sample_id, store.image_path_for(conn, sample_id))
        finally:
            conn.close()

    @app.get("/api/images/{sample_id}/reference")
    def get_reference(sample_id: str) -> FileResponse:
        """The img2img origin image. 404s cleanly for a corpus that recorded none."""
        conn = ledger()
        try:
            return _serve(sample_id, store.reference_path_for(conn, sample_id))
        finally:
            conn.close()

    _mount_studio(app)
    return app


def _mount_studio(app: FastAPI) -> None:
    """Serve the built React bundle, or say plainly that it was never built.

    A missing bundle is a build-step problem, not a runtime one, so it gets a message
    naming the command rather than a 404 that leaves someone guessing.
    """
    if not (STATIC_DIR / "index.html").exists():

        @app.get("/")
        def no_bundle() -> dict:
            return {
                "error": "The Studio bundle is not built.",
                "fix": "cd web && pnpm install && pnpm build",
                "expected_at": str(STATIC_DIR),
                "api": ["/api/project", "/api/report", "/api/images/{sample_id}"],
            }

        return

    app.mount("/", _SPAFiles(directory=STATIC_DIR, html=True), name="studio")


class _SPAFiles(StaticFiles):
    """Static files with a single-page-app fallback.

    `StaticFiles(html=True)` maps a *directory* to its index.html but 404s on any other
    unmatched path — so a React Router deep link like `/report` would break, which is not
    obvious until someone reloads the page on a route they navigated to. Unmatched paths
    fall through to index.html and let the client-side router resolve them.

    Real missing files still 404 through the API, which is where a wrong path actually
    needs reporting; a missing *asset* returning HTML would be confusing, so only
    extensionless paths fall back.
    """

    async def get_response(self, path: str, scope):  # noqa: ANN001 - starlette's signature
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404 and not Path(path).suffix:
                return await super().get_response("index.html", scope)
            raise
