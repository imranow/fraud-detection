"""A few more tests to cover the app lifespan and selection branches."""

import shutil

import numpy as np
import pandas as pd

from fraud_detection.features import FeatureSelector


def _xy(n=150, seed=2):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"f{i}": rng.normal(0, 1, n) for i in range(6)})
    y = pd.Series(((X["f0"] + X["f1"] + rng.normal(0, 0.3, n)) > 0).astype(int))
    return X, y


def test_app_lifespan_loads_model(trained_model_path, tmp_path, monkeypatch):
    """The FastAPI lifespan discovers and loads a model from ./models."""
    from fastapi.testclient import TestClient

    from fraud_detection.api import service as svc
    from fraud_detection.api.main import app

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shutil.copy(trained_model_path, models_dir / "random_forest_lifespan.joblib")
    monkeypatch.chdir(tmp_path)
    svc._model_service = None

    with TestClient(app) as client:  # triggers startup + shutdown
        health = client.get("/health").json()
        assert health["model_loaded"] is True
    svc._model_service = None


def test_feature_selector_combined_and_correlation():
    X, y = _xy()
    X["f0_dup"] = X["f0"]  # perfectly correlated with f0

    combined = FeatureSelector(method="combined", n_features=4, random_state=0)
    Xc = combined.fit_transform(X, y)
    assert Xc.shape[0] == len(X)
    assert Xc.shape[1] <= X.shape[1]

    corr = FeatureSelector(method="correlation", correlation_threshold=0.95)
    Xr = corr.fit_transform(X, y)
    # One of the perfectly-correlated pair should be dropped.
    assert not ({"f0", "f0_dup"} <= set(Xr.columns))
