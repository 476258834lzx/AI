"""Optional FastAPI application."""
from __future__ import annotations


def create_app():
    try:
        from fastapi import FastAPI
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("FastAPI is not installed. Install requirements-web.txt to run the web API.") from exc
    from .routes import create_router

    app = FastAPI(title="Lyingman Werewolf", version="1.0.0")
    app.include_router(create_router())
    return app
