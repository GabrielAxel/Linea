"""FastAPI entrypoint for the AmeriSave AI demo.

Example:
    uvicorn main:app --reload
"""
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="AmeriSave AI Demo API",
        description="Doc-to-Decision + Compliance + Eval demo scaffold.",
        version="0.1.0",
    )

    origins = ["http://localhost:8501"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    def healthz() -> Dict[str, str]:
        """Return service health status."""
        logger.debug("Health check requested.")
        return {"status": "ok"}

    @app.get("/")
    def root() -> Dict[str, Any]:
        """Provide basic service metadata."""
        logger.debug("Root endpoint requested.")
        return {
            "service": "AmeriSave AI Demo API",
            "links": {
                "docs": "/docs",
                "ui": "http://localhost:8501/",
                "health": "/healthz",
            },
        }

    return app


app = create_app()
