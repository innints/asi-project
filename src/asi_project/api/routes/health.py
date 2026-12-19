from fastapi import APIRouter, Request

from asi_project.api.config import ApiSettings, get_settings
from asi_project.api.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse, status_code=200)
def healthcheck(request: Request) -> HealthResponse:
    """Public healthcheck returning service status, model version, and persistence mode."""
    settings: ApiSettings = getattr(request.app.state, "settings", None) or get_settings()
    model_version = getattr(request.app.state, "model_version", None) or settings.model_version
    return HealthResponse(
        status="ok",
        model_version=model_version,
        persistence_mode=settings.persistence_mode,
    )
