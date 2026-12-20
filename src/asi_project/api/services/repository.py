import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def path_from_url_sql(databaseUrl: str) -> str:
    if databaseUrl.startswith("sqlite:////"):
        return "/" + databaseUrl[len("sqlite:////") :]

    if databaseUrl.startswith("sqlite:///"):
        return databaseUrl[len("sqlite:///") :]

    raise ValueError(
        f"The database url scheme is unsupported for sqlite repositoriy: {databaseUrl}"
    )


class PredictionRepositoryForSQLite:
    def __init__(self, databaseUrl: str) -> None:
        self.db_path = Path(path_from_url_sql(databaseUrl))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    label TEXT NOT NULL,
                    positive_probability REAL NOT NULL,
                    features_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_prediction(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    created_at,
                    model_version,
                    label,
                    positive_probability,
                    features_json
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    str(payload["model_version"]),
                    str(payload["label"]),
                    float(payload["positive_probability"]),
                    json.dumps(payload["features"], ensure_ascii=False),
                ),
            )
            conn.commit()
