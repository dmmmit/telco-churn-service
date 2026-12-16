import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def examples(version):
    return json.loads((ARTIFACTS / version / "etalon.json").read_text())


@pytest.mark.parametrize("version", ["1.0.0", "1.1.0"])
def test_reference_predictions_and_information(version):
    with TestClient(create_app(ARTIFACTS / version)) as client:
        assert client.get("/health").json() == {"status": "ok", "model_version": version}
        assert client.get("/model-info").json()["model_version"] == version
        for expected in examples(version):
            response = client.post("/predict", json=expected["request"])
            assert response.status_code == 200
            assert response.json()["prediction"] == expected["prediction"]
            assert response.json()["model_version"] == version
            assert response.json()["probability"] == pytest.approx(expected["probability"], abs=1e-10)


@pytest.mark.parametrize("update", [
    {"tenure": -1},
    {"MonthlyCharges": "29.5"},
    {"Contract": "Other"},
    {"Churn": "Yes"},
    {"InternetService": "No", "TechSupport": "Yes"},
])
def test_bad_request(update):
    with TestClient(create_app(ARTIFACTS / "1.1.0")) as client:
        payload = examples("1.1.0")[0]["request"] | update
        assert client.post("/predict", json=payload).status_code == 422


def test_missing_field_and_nullable_payment():
    with TestClient(create_app(ARTIFACTS / "1.1.0")) as client:
        payload = examples("1.1.0")[0]["request"].copy()
        del payload["TotalCharges"]
        assert client.post("/predict", json=payload).status_code == 422
        assert client.post("/predict", json=payload | {"TotalCharges": None}).status_code == 200


def test_unavailable_model(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/model-info").status_code == 503
        assert client.post("/predict", json=examples("1.1.0")[0]["request"]).status_code == 503


def test_rollback_changes_an_actual_decision():
    old, new = examples("1.0.0")[0], examples("1.1.0")[0]
    assert old["request"] == new["request"]
    assert old["prediction"] != new["prediction"]
    actual = []
    for version in ("1.1.0", "1.0.0"):
        with TestClient(create_app(ARTIFACTS / version)) as client:
            response = client.post("/predict", json=new["request"])
            actual.append((response.json()["model_version"], response.json()["prediction"]))
    assert actual == [("1.1.0", new["prediction"]), ("1.0.0", old["prediction"])]
