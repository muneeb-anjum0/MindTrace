from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from starlette.staticfiles import StaticFiles


def install_dashboard(application: FastAPI, directory: Path | None = None) -> None:
    """Serve the built UI alongside the API, keeping writes same-origin."""
    root = directory or Path(str(files("mindtrace").joinpath("dashboard", "web")))
    if (root / "assets").is_dir():
        application.mount("/assets", StaticFiles(directory=root / "assets"), name="ui-assets")

    @application.get("/{path:path}", include_in_schema=False, response_model=None)
    def dashboard_page(path: str) -> FileResponse | HTMLResponse:
        if path == "favicon.svg" and (root / "favicon.svg").is_file():
            return FileResponse(root / "favicon.svg", media_type="image/svg+xml")
        if path not in {"", "models", "datasets", "help", "experiments"} and not path.startswith(
            "experiments/"
        ):
            raise HTTPException(status_code=404, detail="Not found")
        index = root / "index.html"
        if not index.is_file():
            return HTMLResponse(
                "<h1>Build the MindTrace dashboard first</h1>"
                "<p>From the repository, run <code>npm ci --prefix frontend</code> and "
                "<code>npm run build --prefix frontend</code>, then restart the server.</p>",
                status_code=503,
            )
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
