"""Optional FastAPI application."""
from __future__ import annotations


def create_app():
    try:
        from fastapi import FastAPI
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("FastAPI is not installed. Install requirements-web.txt to run the web API.") from exc
    from pathlib import Path

    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    from .routes import create_router

    app = FastAPI(title="Lyingman Werewolf", version="1.0.0")
    app.include_router(create_router())

    dist_dir = Path(__file__).resolve().parents[1] / "web" / "dist"
    if dist_dir.exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

        @app.get("/app", include_in_schema=False)
        @app.get("/app/{path:path}", include_in_schema=False)
        def react_app(path: str = ""):
            return FileResponse(dist_dir / "index.html")

    return app
