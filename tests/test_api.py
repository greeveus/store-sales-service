"""Контракт API, пять эталонов и поведение без артефактов модели."""
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import create_app

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(os.environ.get("TEST_ARTIFACTS_DIR", ROOT / "artifacts"))
VALID = {"store_nbr": 1, "family": "BEVERAGES", "horizon": 16}


@pytest.fixture(scope="module")
def client():
    assert (ARTIFACTS / "model.joblib").is_file(), "Сначала запустите train.py"
    with TestClient(create_app(ARTIFACTS)) as value:
        yield value


def test_health_and_metadata(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    info = client.get("/model-info")
    assert info.status_code == 200
    assert len(info.json()["features"]) == 17
    assert len(info.json()["available_stores"]) == 54
    assert len(info.json()["available_families"]) == 33
    assert health.json()["model_version"] == info.json()["model_version"]


def test_default_horizon(client):
    result = client.post("/predict", json={"store_nbr": 1, "family": " beverages "})
    assert result.status_code == 200
    body = result.json()
    assert body["family"] == "BEVERAGES"
    assert body["horizon"] == len(body["forecast"]) == 16
    assert body["promotion_source"] == "saved_plan"
    assert body["forecast"][0]["date"] == "2017-08-16"
    assert body["forecast"][-1]["date"] == "2017-08-31"
    assert all(point["sales"] >= 0 for point in body["forecast"])


@pytest.mark.parametrize("index", range(5))
def test_five_etalon_requests(client, index):
    examples = json.loads((ARTIFACTS / "etalon.json").read_text(encoding="utf-8-sig"))
    assert len(examples) == 5
    example = examples[index]
    response = client.post("/predict", json=example["request"])
    assert response.status_code == 200
    forecast = response.json()["forecast"]
    assert len(forecast) == example["request"]["horizon"]
    np.testing.assert_allclose([row["sales"] for row in forecast], example["expected_sales"],
                               rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize("change", [
    {"store_nbr": 0}, {"store_nbr": 55}, {"store_nbr": True}, {"store_nbr": "1"},
    {"family": "UNKNOWN"}, {"family": "   "}, {"horizon": 0}, {"horizon": 17},
    {"horizon": "16"}, {"horizon": True}, {"extra_field": 1},
    {"onpromotion": [0]}, {"onpromotion": [-1] * 16}, {"onpromotion": [True] * 16},
])
def test_invalid_requests(client, change):
    response = client.post("/predict", json={**VALID, **change})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert isinstance(response.json()["errors"], list)


def test_missing_required_field(client):
    assert client.post("/predict", json={"store_nbr": 1}).status_code == 422


def test_promotion_override_does_not_change_saved_plan(client):
    before = client.post("/predict", json=VALID).json()
    changed = client.post("/predict", json={**VALID, "onpromotion": [100] * 16})
    assert changed.status_code == 200
    assert changed.json()["promotion_source"] == "request"
    assert all(point["onpromotion"] == 100 for point in changed.json()["forecast"])
    assert changed.json()["forecast"] != before["forecast"]
    assert client.post("/predict", json=VALID).json() == before


def test_docs_and_openapi(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/health", "/predict", "/model-info"} <= set(schema["paths"])
    assert "422" in schema["paths"]["/predict"]["post"]["responses"]


def test_missing_artifacts():
    missing_directory = ROOT / "__artifacts_missing_for_api_test__"
    assert not missing_directory.exists()
    with TestClient(create_app(missing_directory)) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["model_loaded"] is False
        assert client.get("/model-info").status_code == 503
        result = client.post("/predict", json=VALID)
        assert result.status_code == 503
        assert isinstance(result.json()["detail"], str)
