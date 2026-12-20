"""SQLAlchemy repository for prediction records in SQLite."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Text, create_engine, func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    features: Mapped[dict[str, Any]] = mapped_column(JSON)
    label: Mapped[int | str] = mapped_column(JSON)
    positive_probability: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(Text)


class SQLitePredictionRepository:
    def __init__(self, sessions: sessionmaker) -> None:
        self._sessions = sessions

    def save_prediction(self, payload: dict[str, Any]) -> None:
        try:
            with self._sessions.begin() as session:
                session.add(PredictionRecord(**payload))
        except SQLAlchemyError as exc:
            raise RuntimeError("Could not save prediction") from exc


@contextmanager
def open_sqlite_repository(database_url: str) -> Iterator[SQLitePredictionRepository]:
    engine = create_engine(database_url, hide_parameters=True)
    try:
        Base.metadata.create_all(engine)
        yield SQLitePredictionRepository(sessionmaker(bind=engine))
    finally:
        engine.dispose()
