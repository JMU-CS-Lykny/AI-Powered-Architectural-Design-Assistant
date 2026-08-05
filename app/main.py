"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import api_router
from app.core.config import get_settings
from app.core.exceptions import ArchAssistantError
from app.core.logging import get_logger, setup_logging
from app.database.session import init_db

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    setup_logging()
    settings = get_settings()
    settings.ensure_directories()
    try:
        await init_db()
        logger.info("database_initialized")
    except Exception as exc:  # noqa: BLE001
        logger.warning("database_init_skipped", error=str(exc))
    logger.info("app_started", version=__version__, env=settings.app_env)
    yield
    logger.info("app_stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "AI-Powered Architectural Design Assistant — "
            "CV + Scene Graphs + GNN + LLM Agents research prototype."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ArchAssistantError)
    async def arch_error_handler(_request: Request, exc: ArchAssistantError) -> JSONResponse:
        status = 404 if exc.code == "not_found" else 400
        return JSONResponse(
            status_code=status,
            content={"error": exc.code, "message": exc.message},
        )

    app.include_router(api_router, prefix=settings.api_prefix)

    # Root convenience aliases matching the spec paths
    app.include_router(api_router)

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "name": settings.app_name,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()


def cli() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=settings.debug)


if __name__ == "__main__":
    cli()
