import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from asi_project.api.schemas.predict import PredictRequest, PredictResponse
from asi_project.api.services.inference import run_prediction

router = APIRouter(tags=["prediction"])


def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    settings = getattr(request.app.state, "settings", None)
    configured = settings.api_key.get_secret_value() if (settings and settings.api_key) else None

    if (
        not configured
        or not x_api_key
        or not secrets.compare_digest(x_api_key.encode("utf-8"), configured.encode("utf-8"))
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "APIKey"},
        )


@router.post(
    "/predict",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def predict(request: PredictRequest, http_request: Request) -> PredictResponse:
    """Validate input, run loaded model inference, and return label + positive probability."""
    model = getattr(http_request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded",
        )

    metadata = getattr(http_request.app.state, "model_metadata", None) or {}
    settings = getattr(http_request.app.state, "settings", None)

    model_version = (
        getattr(http_request.app.state, "model_version", None)
        or (getattr(settings, "model_version", None) if settings is not None else None)
        or str(metadata.get("git_sha", "unknown"))
    )
    persistence_mode = (
        getattr(http_request.app.state, "persistence_mode", None)
        or (getattr(settings, "persistence_mode", None) if settings is not None else None)
        or "disabled"
    )
    repository = getattr(http_request.app.state, "prediction_repository", None)

    try:
        return run_prediction(
            request=request,
            model=model,
            metadata=metadata,
            model_version=model_version,
            persistence_mode=persistence_mode,
            repository=repository,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
