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
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from lensguard.ledger import db, store

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(project_root: Path) -> FastAPI:
    project_root = project_root.resolve()
    ledger_path = project_root / db.DB_FILENAME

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

    @app.get("/api/project")
    def get_project() -> dict:
        """The project chip: name, counts, and whether every label was blind."""
        conn = ledger()
        try:
            counts = store.counts(conn)
            return {
                "name": store.project_name(conn),
                "root": str(project_root),
                "candidates": store.candidates_present(conn),
                "coverage": store.coverage(conn),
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

    @app.get("/api/images/{sample_id}")
    def get_image(sample_id: str) -> FileResponse:
        conn = ledger()
        try:
            relative = store.image_path_for(conn, sample_id)
        finally:
            conn.close()
        if relative is None:
            raise HTTPException(status_code=404, detail=f"No sample {sample_id!r}.")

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
