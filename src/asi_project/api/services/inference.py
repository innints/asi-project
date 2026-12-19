import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from asi_project.api.repository import DisabledPredictionRepository, PredictionRepository
from asi_project.api.schemas.predict import PredictRequest, PredictResponse
from asi_project.data import normalize_input

logger = logging.getLogger("asi_project.api.inference")


def _log_prediction_json(
    *,
    model_version: str,
    persistence_mode: str,
    label: int | str,
    positive_probability: float,
    latency_ms: float,
    feature_count: int,
) -> None:
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": "prediction",
        "model_version": model_version,
        "persistence_mode": persistence_mode,
        "feature_count": feature_count,
        "label": label,
        "positive_probability": positive_probability,
        "latency_ms": round(latency_ms, 2),
    }
    logger.info(json.dumps(payload, ensure_ascii=False))


ALLOWED_FEATURES: list[str] = [
    "Call Failure",
    "Complains",
    "Subscription Length",
    "Charge Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Tariff Plan",
    "Status",
    "Age",
]


def _scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def extract_positive_probability(
    model: Any,
    features_df: pd.DataFrame,
    positive_class: Any,
) -> float:
    """Extract positive-class probability from model.predict_proba()."""
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Loaded model does not implement predict_proba()")

    proba = model.predict_proba(features_df)

    if isinstance(proba, pd.DataFrame):
        if positive_class in proba.columns:
            value = proba[positive_class].iloc[0]
        else:
            value = proba.iloc[0, -1]
        return float(_scalar(value))

    classes = list(getattr(model, "classes_", []))
    idx = classes.index(positive_class) if positive_class in classes else -1
    row = proba[0] if not isinstance(proba, pd.Series) else proba
    value = row[idx] if not isinstance(row, pd.DataFrame) else row.iloc[0, idx]
    return float(_scalar(value))


def run_prediction(
    *,
    request: PredictRequest,
    model: Any,
    metadata: dict[str, Any],
    model_version: str,
    persistence_mode: str,
    repository: PredictionRepository | None = None,
) -> PredictResponse:
    """Normalize input with asi_project.data.normalize_input, run predict/predict_proba, optionally save."""
    if persistence_mode == "disabled":
        repository = DisabledPredictionRepository()
    elif repository is None:
        raise RuntimeError("SQL prediction repository is not configured")

    raw = request.model_dump(by_alias=True)
    feature_order = metadata.get("features") or ALLOWED_FEATURES

    missing = [col for col in feature_order if col not in raw]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    features_df = pd.DataFrame([{col: raw[col] for col in feature_order}], columns=feature_order)
    features_df = normalize_input(features_df)

    started = time.perf_counter()  # json

    raw_pred = model.predict(features_df)
    if isinstance(raw_pred, pd.DataFrame):
        label = _scalar(raw_pred.iloc[0, 0])
    elif isinstance(raw_pred, pd.Series):
        label = _scalar(raw_pred.iloc[0])
    else:
        label = _scalar(raw_pred[0])

    positive_class = metadata.get("positive_class", 1)
    positive_probability = extract_positive_probability(model, features_df, positive_class)

    response = PredictResponse(
        label=label,
        positive_probability=positive_probability,
        model_version=model_version,
    )

    repository.save_prediction(
        {
            "features": features_df.to_dict(orient="records")[0],
            "label": response.label,
            "positive_probability": response.positive_probability,
            "model_version": response.model_version,
        }
    )
    latency_ms = (time.perf_counter() - started) * 1000
    _log_prediction_json(
        model_version=model_version,
        persistence_mode=persistence_mode,
        label=response.label,
        positive_probability=response.positive_probability,
        latency_ms=latency_ms,
        feature_count=len(feature_order),
    )  # json

    return response
