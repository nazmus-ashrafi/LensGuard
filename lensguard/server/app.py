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
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from lensguard import demo, project
from lensguard.config import settings
from lensguard.core import artifact, deployment
from lensguard.ledger import db, store
from lensguard.server import figures

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class GateSelection(BaseModel, extra="forbid", strict=True):
    run_id: str
    candidate: str
    acknowledged: bool


class LabelBody(BaseModel):
    """One blind verdict, as the Label screen submits it.

    There is no `scores_were_blind` field: the client does not get to make that claim. The
    server checks the ledger and records what it found, which is the difference between an
    auditable fact and an assertion.
    """

    verdict: Literal["accept", "reject"]


def create_app(project_root: Path, *, screen: Literal["label", "report"] = "report") -> FastAPI:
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

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def ledger():
        if not ledger_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No ledger at {ledger_path}. Run `lensguard prepare` or use "
                "`lensguard import` for a pre-scored CSV.",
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
                "screen": screen,
                "name": store.project_name(conn),
                "root": str(project_root),
                "candidates": store.candidates_present(conn),
                "score_provenance": project_sources(conn),
                "coverage": store.coverage(conn),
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
            if problem := artifact.version_problem(report):
                raise HTTPException(409, f"This project's saved report cannot be shown. {problem}")
            report["deployment"] = deployment.status(project_root, report)
            report["leaderboard"] = artifact.candidate_rows(report)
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
            return report
        finally:
            conn.close()

    @app.get("/api/figure")
    def export_figure(
        run_id: str, candidate: str, chart: figures.Chart, style: figures.Style,
        format: figures.Format, split: figures.Split = "heldout", dark: bool = False,
    ) -> Response:
        conn = ledger()
        try:
            run = store.latest_run(conn)
        finally:
            conn.close()
        if not run or run["run_id"] != run_id:
            raise HTTPException(409, "The saved run changed. Refresh the report.")
        report = json.loads(run["metrics"])
        if problem := artifact.version_problem(report):
            raise HTTPException(409, f"This project's saved report cannot be shown. {problem}")
        entry = next((e for e in artifact.candidate_rows(report)
                      if e["candidate"] == candidate and e["applicable"]), None)
        if entry is None:
            raise HTTPException(404, "This report has no result for that candidate.")
        try:
            data = figures.render(report, entry, chart, style, format, split, dark)
        except figures.MissingRenderer as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        mime = "application/pdf" if format == "pdf" else "image/svg+xml"
        filename = quote(f"lensguard-{candidate}-{chart}.{format}", safe="")
        return Response(data, media_type=mime, headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
            "Cache-Control": "no-store",
        })

    @app.post("/api/gate")
    def export_gate(body: GateSelection) -> dict:
        conn = ledger()
        try:
            run = store.latest_run(conn)
            if not run or run["run_id"] != body.run_id:
                raise HTTPException(409, "The saved run changed. Refresh the report.")
            if not body.acknowledged:
                raise HTTPException(422, "Confirm that this is your own selection.")
            return deployment.export(project_root, json.loads(run["metrics"]), body.candidate)
        except (artifact.ArtifactError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            conn.close()

    def label_queue(conn, index: int | None = None, *, after: str | None = None) -> dict:
        counts = store.label_counts(conn)
        if index is not None and index >= counts["samples"]:
            raise HTTPException(status_code=404, detail="No image at this position.")
        if index is None:
            index = store.next_label_index(conn, after)
        size = settings.label_page_size
        rows = store.label_page(conn, index - index % size, size)
        reason = store.label_lock_reason(conn)
        return {
            "locked": reason is not None,
            "lock_reason": reason,
            "label_order": store.label_order(conn),
            "counts": counts,
            "page_size": size,
            "index": index,
            "images": [
                {
                    "sample_id": row["sample_id"],
                    # A name can reveal which model made the image, so it is withheld while
                    # verdicts can change. The ID stays: verdicts and image URLs need it.
                    "filename": Path(row["image"]).name if reason else None,
                    "thumbnail_url": "/api/images/" + quote(row["sample_id"], safe=""),
                    "verdict": row["verdict"],
                }
                for row in rows
            ],
            "sample": store.label_sample(conn, rows[index % size]["sample_id"]) if rows else None,
        }

    @app.get("/api/label/queue")
    def get_label_queue(index: int | None = Query(None, ge=0)) -> dict:
        """Read one page and the selected image from the same ledger snapshot."""
        conn = ledger()
        try:
            conn.execute("BEGIN")
            return label_queue(conn, index)
        finally:
            conn.close()

    @app.post("/api/labels/{sample_id}")
    def post_label(sample_id: str, body: LabelBody) -> dict:
        """Record a blind verdict and return the next page only after commit."""
        conn = ledger()
        try:
            # No other writer can insert a score between the blindness check and the verdict.
            conn.execute("BEGIN IMMEDIATE")
            reason = store.label_lock_reason(conn)
            if reason:
                raise HTTPException(status_code=409, detail=reason)
            if store.image_path_for(conn, sample_id) is None:
                raise HTTPException(status_code=404, detail=f"No sample {sample_id!r}.")
            store.add_label(conn, sample_id, body.verdict, provenance=store.STUDIO,
                            scores_were_blind=True)
            result = label_queue(conn, after=sample_id)
            conn.commit()
            return result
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
    """Let React render unknown pages while missing API routes and assets stay 404s."""

    async def get_response(self, path: str, scope):  # noqa: ANN001 - starlette's signature
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            target = Path(path)
            if exc.status_code != 404 or target.is_relative_to("api") or target.suffix:
                raise
            return await super().get_response("index.html", scope)
