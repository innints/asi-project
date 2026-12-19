from fastapi import APIRouter, Depends, HTTPException, Request, status

from asi_project.api.auth import require_api_key
from asi_project.api.schemas.predict import PredictRequest, PredictResponse
from asi_project.api.services.inference import run_prediction

router = APIRouter(tags=["prediction"])


@router.post(
    "/predict",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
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
