from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_key: str | None = None
    database_url: str = "sqlite:///./data/predictions.db"
    persistence_mode: Literal["sql", "disabled"] = "disabled"
    model_path: str = "models/model"
    model_version: str = "unknown"
    port: int = 8000


@lru_cache
def get_settings() -> ApiSettings:
    """Return cached API settings instance."""
    return ApiSettings()
