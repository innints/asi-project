import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from asi_project.api.services.repository import PredictionRepositoryForSQLite

from fastapi import FastAPI

from asi_project.api.config import ApiSettings, get_settings
from asi_project.api.routes import health_router, predict_router
from asi_project.model_package import load_model_package

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the production model package once at startup using the shared loader."""
    settings: ApiSettings = app.state.settings
    model, metadata = load_model_package(settings.model_path)

    app.state.model = model
    app.state.model_metadata = metadata
    app.state.persistence_mode = settings.persistence_mode
    app.state.model_version = (
        settings.model_version
        if settings.model_version != "unknown"
        else str(metadata.get("git_sha", "unknown"))
    )

    if settings.persistence_mode =="sql":
        app.state.prediction_repository = PredictionRepositoryForSQLite(settings.database_url)
    else:
        app.state.prediction_repository = None

    try:
        yield
    finally:
        app.state.model = None
        app.state.model_metadata = {}
        app.state.prediction_repository = None


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    app = FastAPI(
        title="ASI Project API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.model = None
    app.state.model_metadata = {}
    app.state.model_version = resolved_settings.model_version
    app.state.persistence_mode = resolved_settings.persistence_mode
    app.state.prediction_repository = None
    app.include_router(health_router)
    app.include_router(predict_router)
    return app


app = create_app()
