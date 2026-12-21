import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    label: Mapped[str] = mapped_column(String, nullable=False)
    positive_probability: Mapped[float] = mapped_column(Float, nullable=False)
    features_json: Mapped[str] = mapped_column(Text, nullable=False)


def path_from_url_sql(databaseUrl: str) -> str:
    if databaseUrl.startswith("sqlite:////"):
        return "/" + databaseUrl[len("sqlite:////") :]

    if databaseUrl.startswith("sqlite:///"):
        return databaseUrl[len("sqlite:///") :]

    raise ValueError(f"The database url scheme is unsupported for sqlite repository: {databaseUrl}")


class PredictionRepositoryForSQLite:
    def __init__(self, databaseUrl: str) -> None:
        self.db_path = Path(path_from_url_sql(databaseUrl))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.engine = create_engine(databaseUrl)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self._init_schema()

    def _init_schema(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    def save_prediction(self, payload: dict[str, Any]) -> None:
        with self.SessionLocal() as session:
            record = Prediction(
                created_at=datetime.now(UTC).isoformat(),
                model_version=str(payload["model_version"]),
                label=str(payload["label"]),
                positive_probability=float(payload["positive_probability"]),
                features_json=json.dumps(payload["features"], ensure_ascii=False),
            )
            session.add(record)
            session.commit()
