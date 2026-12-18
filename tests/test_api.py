"""Unit tests for the Flask API (health, train, predict, logfile)."""

from __future__ import annotations

import pytest

from aavail import api, config


@pytest.fixture(scope="module")
def client(trained_test_models):
    app = api.create_app(test=True)
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["environment"] == "test"


def test_predict_all_countries(client):
    resp = client.get("/predict?series=all")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["series"] == "all"
    assert data["prediction"] > 0
    assert data["target_date"] == "2019-08-01"
    assert "model" in data


def test_predict_specific_country_query_and_path(client):
    q = client.get("/predict?series=united_kingdom")
    p = client.get("/predict/united_kingdom")
    assert q.status_code == p.status_code == 200
    a, b = q.get_json(), p.get_json()
    assert a["series"] == b["series"] == "united_kingdom"
    assert a["prediction"] == b["prediction"]
    assert a["prediction"] > 0


def test_predict_default_series_is_all(client):
    resp = client.get("/predict")
    assert resp.status_code == 200
    assert resp.get_json()["series"] == "all"


def test_predict_with_date(client):
    resp = client.get("/predict?series=all&date=2019-07-01")
    assert resp.status_code == 200
    assert resp.get_json()["target_date"] == "2019-07-01"


def test_predict_unknown_series_is_404(client):
    resp = client.get("/predict/atlantis")
    assert resp.status_code == 404
    assert "available" in resp.get_json()


def test_predict_bad_date_is_400(client):
    resp = client.get("/predict?series=all&date=not-a-date")
    assert resp.status_code == 400


def test_logfile_returns_prediction_entries(client):
    client.get("/predict?series=all")
    resp = client.get("/logfile?kind=predict&limit=5")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["kind"] == "predict"
    assert data["count"] >= 1
    assert data["entries"][-1]["kind"] == "predict"
    assert "tests" in data["path"] or "logs" in data["path"]


def test_logfile_bad_kind_is_400(client):
    assert client.get("/logfile?kind=banana").status_code == 400


def test_train_endpoint_trains_requested_series(client):
    resp = client.post("/train", json={"series": ["all"], "test": True})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["test"] is True
    assert "all" in data["series"]
    assert data["series"]["all"]["validation"]["baseline_rmse"] > 0


def test_404_and_405_json(client):
    assert client.get("/nope").status_code == 404
    assert client.post("/health").status_code == 405
