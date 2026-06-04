"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient

from fraud_detection.api.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_check(self, client):
        """Without a loaded model the service reports degraded/model_loaded=False."""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert "version" in data
        assert "timestamp" in data
        # Value assertions: unloaded service is degraded, not loaded.
        assert data["model_loaded"] is False
        assert data["status"] == "degraded"

    def test_health_check_loaded(self, loaded_client):
        """With a loaded model the service reports healthy/model_loaded=True."""
        response = loaded_client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert data["model_loaded"] is True
        assert data["status"] == "healthy"

    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert "name" in data
        assert data["name"] == "Fraud Detection API"


class TestPredictEndpoint:
    """Tests for prediction endpoint (backed by a real loaded model)."""

    def test_predict_valid_transaction(self, loaded_client, sample_transaction):
        """A valid transaction returns a real, well-formed prediction."""
        response = loaded_client.post("/predict", json=sample_transaction)

        assert response.status_code == 200, response.text
        data = response.json()
        assert isinstance(data["is_fraud"], bool)
        assert 0 <= data["fraud_probability"] <= 1
        assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert 0 <= data["threshold_used"] <= 1
        # New fields are populated, not null (regression: schema/endpoint match).
        assert data["processing_time_ms"] is not None
        assert data["input_risk_score"] is not None

    def test_predict_detects_fraud_signal(self, loaded_client, fraud_transaction):
        """A transaction with strong fraud signal scores higher than a benign one."""
        fraud_resp = loaded_client.post("/predict", json=fraud_transaction).json()
        # Benign baseline: all-zero PCA components, modest amount.
        benign = {f"V{i}": 0.0 for i in range(1, 29)}
        benign.update({"Time": 1000.0, "Amount": 50.0})
        benign_resp = loaded_client.post("/predict", json=benign).json()

        assert fraud_resp["fraud_probability"] > benign_resp["fraud_probability"]

    def test_predict_missing_fields(self, loaded_client):
        """Test prediction with missing required fields."""
        incomplete_tx = {"Time": 0.0, "Amount": 100.0}  # Missing V1-V28
        response = loaded_client.post("/predict", json=incomplete_tx)
        assert response.status_code == 422  # Validation error

    def test_predict_invalid_amount(self, loaded_client, sample_transaction):
        """Test prediction with negative amount."""
        sample_transaction["Amount"] = -100.0
        response = loaded_client.post("/predict", json=sample_transaction)
        assert response.status_code == 422  # Validation error

    def test_predict_with_custom_threshold(self, loaded_client, sample_transaction):
        """Test prediction with custom threshold."""
        response = loaded_client.post(
            "/predict", json=sample_transaction, params={"threshold": 0.5}
        )
        assert response.status_code == 200, response.text
        assert response.json()["threshold_used"] == 0.5


class TestBatchPredictEndpoint:
    """Tests for batch prediction endpoint."""

    def test_batch_predict(self, loaded_client, sample_transaction):
        """Test batch prediction returns one result per input."""
        batch = {"transactions": [sample_transaction, sample_transaction]}
        response = loaded_client.post("/predict/batch", json=batch)

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["total_transactions"] == 2
        assert len(data["predictions"]) == 2
        assert data["processing_time_ms"] >= 0
        assert 0 <= data["fraud_detected"] <= 2

    def test_batch_empty_list(self, client):
        """Test batch prediction with empty list."""
        response = client.post("/predict/batch", json={"transactions": []})
        assert response.status_code == 422  # Min 1 transaction required

    def test_batch_too_large(self, client, sample_transaction):
        """Test batch prediction exceeds max size."""
        batch = {"transactions": [sample_transaction] * 1001}
        response = client.post("/predict/batch", json=batch)
        assert response.status_code == 422  # Max 1000 transactions


class TestModelInfoEndpoint:
    """Tests for model info endpoint."""

    def test_model_info(self, loaded_client):
        """Model info exposes real metrics from the artifact."""
        response = loaded_client.get("/model/info")
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["n_features"] > 0
        assert len(data["feature_names"]) == data["n_features"]
        assert 0 <= data["threshold"] <= 1
        # Held-out metrics are surfaced (PR-AUC present), not hardcoded.
        assert "pr_auc" in data["training_metrics"]

    def test_model_info_not_loaded(self, client):
        """Without a loaded model, /model/info returns 503."""
        # Unique forwarded IP -> fresh rate-limit bucket, so this assertion is
        # independent of how many requests other tests made against the app.
        response = client.get(
            "/model/info", headers={"X-Forwarded-For": "203.0.113.77"}
        )
        assert response.status_code == 503


class TestMetricsEndpoint:
    """Tests for Prometheus metrics endpoint."""

    def test_metrics(self, loaded_client, sample_transaction):
        """After a prediction, /metrics exposes the app's own counter."""
        # Exercise the prediction path so the counter is incremented/registered.
        pred = loaded_client.post("/predict", json=sample_transaction)
        assert pred.status_code == 200, pred.text

        response = loaded_client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]

        # The application's own metric must be present (no python_gc fallback).
        content = response.text
        assert "fraud_predictions_total" in content
