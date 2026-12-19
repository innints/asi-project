"""Repository contract for storing predictions."""

from typing import Any, Protocol


class PredictionRepository(Protocol):
    def save_prediction(self, payload: dict[str, Any]) -> None: ...


class DisabledPredictionRepository:
    def save_prediction(self, payload: dict[str, Any]) -> None:
        """Discard the record in disabled mode."""
