from fastapi import FastAPI

from asi_project.api.config import ApiSettings, get_settings
from asi_project.api.routes import health_router


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    app = FastAPI(
        title="ASI Project API",
        version="0.1.0",
    )
    app.state.settings = resolved_settings
    app.state.model_version = resolved_settings.model_version
    app.include_router(health_router)
    return app


app = create_app()
