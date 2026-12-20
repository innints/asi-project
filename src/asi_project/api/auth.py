"""API key authentication for prediction requests."""

from secrets import compare_digest
from typing import Annotated

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    request: Request,
    supplied_key: Annotated[str | None, Security(_api_key_header)],
) -> None:
    configured_key = request.app.state.settings.api_key
    expected_key = configured_key.get_secret_value() if configured_key is not None else ""
    if (
        not expected_key
        or not supplied_key
        or not compare_digest(supplied_key.encode("utf-8"), expected_key.encode("utf-8"))
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "APIKey"},
        )
