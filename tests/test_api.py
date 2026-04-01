"""
Tests for all API endpoints: correct status codes, response shapes,
validation errors, and rate limiting.
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

VALID_PAYLOAD = {
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


@pytest.fixture
def client(tmp_path):
    """Create a test client with a fully mocked prediction engine and temp database."""
    from sklearn.preprocessing import LabelEncoder
    from src.train import CATEGORICAL_COLUMNS

    # Patch database to use a temp file
    db_path = str(tmp_path / "test.db")

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0])
    mock_model.predict_proba.return_value = np.array([[0.72, 0.28]])

    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        enc = LabelEncoder()
        enc.fit(["Unknown", "State-gov", "Bachelors", "Never-married",
                 "Adm-clerical", "Not-in-family", "White", "Male",
                 "United-States", "Private", "Self-emp"])
        encoders[col] = enc

    import os
    os.environ["DATABASE_URL"] = f"sqlite:///./{db_path}"

    with patch("src.predict.engine._model", mock_model), \
         patch("src.predict.engine._encoders", encoders), \
         patch("src.drift_detector.detector._reference_df", None), \
         patch("src.scheduler.start_scheduler"), \
         patch("src.scheduler.stop_scheduler"), \
         patch("src.database.DATABASE_PATH", db_path):

        from src.database import initialise_database
        initialise_database(db_path)

        from api.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_shape(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "model_loaded" in data
        assert "database_ok" in data


class TestPredictEndpoint:
    def test_predict_valid_returns_200(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200

    def test_predict_response_shape(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "prediction" in data
        assert "probability" in data
        assert "label" in data
        assert data["prediction"] in (0, 1)
        assert 0.0 <= data["probability"] <= 1.0

    def test_predict_missing_field_returns_422(self, client):
        payload = dict(VALID_PAYLOAD)
        del payload["age"]
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_age_returns_422(self, client):
        payload = dict(VALID_PAYLOAD)
        payload["age"] = -5
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_sex_returns_422(self, client):
        payload = dict(VALID_PAYLOAD)
        payload["sex"] = "Unknown"
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_content_type(self, client):
        response = client.post(
            "/predict",
            data="not json",
            headers={"Content-Type": "text/plain"},
        )
        assert response.status_code in (415, 422)


class TestBatchPredictEndpoint:
    def test_batch_predict_returns_200(self, client):
        payload = {"records": [VALID_PAYLOAD, VALID_PAYLOAD]}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 200

    def test_batch_predict_response_count(self, client):
        payload = {"records": [VALID_PAYLOAD, VALID_PAYLOAD, VALID_PAYLOAD]}
        data = client.post("/predict/batch", json=payload).json()
        assert data["count"] == 3
        assert len(data["predictions"]) == 3

    def test_batch_predict_empty_returns_422(self, client):
        payload = {"records": []}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 422


class TestMonitorEndpoints:
    def test_drift_endpoint_returns_200(self, client):
        response = client.get("/monitor/drift")
        assert response.status_code == 200

    def test_drift_response_shape(self, client):
        data = client.get("/monitor/drift").json()
        assert "drift_detected" in data
        assert "overall_drift_score" in data
        assert "feature_scores" in data

    def test_history_endpoint_returns_200(self, client):
        response = client.get("/monitor/history")
        assert response.status_code == 200

    def test_history_response_shape(self, client):
        data = client.get("/monitor/history").json()
        assert "history" in data
        assert "count" in data

    def test_history_invalid_limit_returns_400(self, client):
        response = client.get("/monitor/history?limit=999")
        assert response.status_code == 400

    def test_metrics_returns_404_when_no_data(self, client):
        # Patch the function used by the route so it returns None regardless of db state
        with patch("api.routes.monitor.get_latest_metrics", return_value=None):
            response = client.get("/monitor/metrics")
            assert response.status_code == 404

    def test_summary_returns_200(self, client):
        response = client.get("/monitor/summary")
        assert response.status_code == 200

    def test_summary_response_shape(self, client):
        data = client.get("/monitor/summary").json()
        assert "total_predictions" in data
        assert "recent_predictions" in data


class TestSecurityHeaders:
    def test_security_headers_present(self, client):
        response = client.get("/health")
        assert "x-content-type-options" in response.headers
        assert "x-frame-options" in response.headers
        assert "x-xss-protection" in response.headers

    def test_no_server_header(self, client):
        response = client.get("/health")
        assert "server" not in response.headers
