"""Regression tests for the model service (train/serve consistency).

These lock in the fixes for two inference bugs:
1. The feature engineer was *re-fit* at inference time, which silently dropped
   the label-derived anomaly features and leaked across requests.
2. The decision threshold was hardcoded instead of loaded from the artifact.
"""

import joblib

from fraud_detection.api.service import ModelService


def test_bundled_feature_engineer_is_fitted(trained_model_path):
    """The artifact bundles an already-fitted feature engineer."""
    artifact = joblib.load(trained_model_path)
    fe = artifact["feature_engineer"]
    assert fe is not None
    assert fe._is_fitted is True
    # The label-derived anomaly feature must be part of the training columns.
    assert "Dist_to_fraud" in artifact["feature_names"]


def test_inference_does_not_refit_feature_engineer(
    trained_model_path, sample_transaction
):
    """Predicting must not re-fit the feature engineer (no train/serve skew)."""
    service = ModelService(model_path=trained_model_path)
    service.load()

    fe = service._feature_engineer
    transformers_before = fe._transformers
    scaler_before = fe._scaler

    service.predict_single(sample_transaction)

    # Same fitted objects -> transform-only path, no refit on request data.
    assert service._feature_engineer._transformers is transformers_before
    assert service._feature_engineer._scaler is scaler_before
    assert fe._is_fitted is True


def test_anomaly_features_present_at_inference(trained_model_path, sample_transaction):
    """The label-derived anomaly features survive inference (were zeroed before)."""
    service = ModelService(model_path=trained_model_path)
    service.load()

    import pandas as pd

    df = service._feature_engineer.transform(pd.DataFrame([sample_transaction]))
    assert "Dist_to_fraud" in df.columns
    # No missing features need zero-filling.
    assert not set(service.feature_names) - set(df.columns)


def test_threshold_loaded_from_artifact(trained_model_path):
    """The service uses the bundled (validation-selected) threshold, not 0.5."""
    artifact = joblib.load(trained_model_path)
    bundled = artifact["threshold"]
    assert bundled is not None

    service = ModelService(model_path=trained_model_path)  # no override
    service.load()
    assert service.threshold == bundled


def test_threshold_override_wins(trained_model_path):
    """An explicit threshold override takes precedence over the bundled one."""
    service = ModelService(model_path=trained_model_path, threshold=0.5)
    service.load()
    assert service.threshold == 0.5
