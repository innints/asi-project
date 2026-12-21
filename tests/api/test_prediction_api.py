"""HTTP regression tests for the Sprint 4 prediction service."""

import json
import logging
from contextlib import closing
from sqlite3 import connect
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from asi_project.api.config import ApiSettings
from asi_project.api.main import create_app

TEST_KEY = "local-test-api-key"


class StubModel:
    def predict(self, features):
        return pd.Series([1], index=features.index)

    def predict_proba(self, features):
        return pd.DataFrame({1: [0.8], 0: [0.2]}, index=features.index)


@pytest.fixture
def payload():
    return {
        "Call Failure": 2,
        "Complains": 1,
        "Subscription Length": 12,
        "Charge Amount": 1,
        "Seconds of Use": 400,
        "Frequency of use": 20,
        "Frequency of SMS": 5,
        "Distinct Called Numbers": 4,
        "Age Group": 3,
        "Tariff Plan": 1,
        "Status": 1,
        "Age": 30,
    }


@pytest.fixture
def api(tmp_path, monkeypatch, payload):
    def build(mode="disabled", api_key=TEST_KEY):
        db_path = tmp_path / "predictions.db"
        settings = ApiSettings(
            _env_file=None,
            api_key=api_key,
            model_path=str(tmp_path / "model"),
            model_version="test-v1",
            persistence_mode=mode,
            database_url=f"sqlite:///{db_path.as_posix()}",
        )
        metadata = {"features": list(payload), "positive_class": 1}
        load_model = Mock(return_value=(StubModel(), metadata))
        monkeypatch.setattr("asi_project.api.main.load_model_package", load_model)
        return TestClient(create_app(settings)), db_path, load_model

    return build


def test_healthz_is_public(api):
    client, _, _ = api()
    with client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "test-v1",
        "persistence_mode": "disabled",
    }


def test_prediction_without_persistence_reuses_model(api, payload, caplog):
    client, db_path, load_model = api()
    with client, caplog.at_level(logging.INFO, logger="asi_project.api.inference"):
        first = client.post("/predict", headers={"X-API-Key": TEST_KEY}, json=payload)
        second = client.post("/predict", headers={"X-API-Key": TEST_KEY}, json=payload)

    assert first.status_code == second.status_code == 200
    assert (
        first.json()
        == second.json()
        == {
            "label": 1,
            "positive_probability": 0.8,
            "model_version": "test-v1",
        }
    )
    assert not db_path.exists()
    load_model.assert_called_once()
    events = [
        json.loads(r.getMessage()) for r in caplog.records if r.name == "asi_project.api.inference"
    ]
    assert [event["event"] for event in events] == ["prediction", "prediction"]
    assert all("features" not in event and TEST_KEY not in json.dumps(event) for event in events)


@pytest.mark.parametrize("invalid_fields", [{"Age": -1}, {"Customer Value": 99}])
def test_invalid_prediction_returns_422(api, payload, invalid_fields):
    client, _, _ = api()
    with client:
        response = client.post(
            "/predict", headers={"X-API-Key": TEST_KEY}, json=payload | invalid_fields
        )

    assert response.status_code == 422


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key"}])
def test_missing_or_wrong_api_key_returns_401(api, payload, headers):
    client, _, _ = api()
    with client:
        response = client.post("/predict", json=payload, headers=headers)

    assert response.status_code == 401


def test_no_configured_key_keeps_prediction_closed(api, payload):
    client, _, _ = api(api_key=None)
    with client:
        response = client.post("/predict", json=payload, headers={"X-API-Key": TEST_KEY})

    assert response.status_code == 401


def test_sql_mode_persists_only_successful_predictions(api, payload):
    client, db_path, _ = api(mode="sql")
    headers = {"X-API-Key": TEST_KEY}
    with client:
        assert client.get("/healthz").json()["persistence_mode"] == "sql"
        assert client.post("/predict", json=payload).status_code == 401
        assert (
            client.post("/predict", json=payload | {"Age": -1}, headers=headers).status_code == 422
        )
        assert client.post("/predict", json=payload, headers=headers).status_code == 200

    with closing(connect(db_path)) as db:
        rows = db.execute(
            "SELECT created_at, features_json, label, positive_probability, model_version "
            "FROM predictions"
        ).fetchall()

    ((timestamp, features_json, label, probability, version),) = rows
    assert timestamp
    assert json.loads(features_json) == payload
    assert (label, probability, version) == ("1", 0.8, "test-v1")
