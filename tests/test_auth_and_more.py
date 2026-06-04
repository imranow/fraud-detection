"""Additional unit tests: auth, MLflow no-op safety, optional trainers, redis fallback."""

import asyncio

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from fraud_detection.api import auth


def _xy(n=100, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"f{i}": rng.normal(0, 1, n) for i in range(6)})
    y = pd.Series(((X["f0"] + rng.normal(0, 0.3, n)) > 0).astype(int))
    return X, y


@pytest.fixture(autouse=True)
def _reset_api_keys(monkeypatch):
    """Each test controls API keys via env; reset the module cache around it."""
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    auth._API_KEYS = None
    yield
    auth._API_KEYS = None


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
def test_generate_api_key_format():
    key = auth.generate_api_key()
    assert key.startswith("fd_")
    assert len(key) > 20
    assert auth.generate_api_key("x").startswith("x_")


def test_auth_disabled_allows_all():
    auth._API_KEYS = None
    assert auth.is_auth_enabled() is False
    # No key required when auth disabled.
    assert asyncio.run(auth.verify_api_key(None)) is None


def test_auth_enabled_validates_keys(monkeypatch):
    monkeypatch.setenv("API_KEYS", "good-key, another")
    auth._API_KEYS = None
    assert auth.is_auth_enabled() is True

    assert asyncio.run(auth.verify_api_key("good-key")) == "good-key"

    with pytest.raises(HTTPException) as missing:
        asyncio.run(auth.verify_api_key(None))
    assert missing.value.status_code == 401

    with pytest.raises(HTTPException) as bad:
        asyncio.run(auth.verify_api_key("wrong"))
    assert bad.value.status_code == 403


def test_optional_api_key(monkeypatch):
    assert asyncio.run(auth.optional_api_key(None)) is None
    monkeypatch.setenv("API_KEY", "k1")
    auth._API_KEYS = None
    assert asyncio.run(auth.optional_api_key("k1")) == "k1"
    assert asyncio.run(auth.optional_api_key("nope")) is None


# --------------------------------------------------------------------------- #
# MLflow helpers degrade gracefully when MLflow is unavailable
# --------------------------------------------------------------------------- #
def test_mlflow_helpers_noop_when_unavailable(monkeypatch):
    from fraud_detection.utils import mlflow_config as mlf

    monkeypatch.setattr(mlf, "MLFLOW_AVAILABLE", False)
    assert mlf.is_mlflow_available() is False
    # None of these should raise when MLflow is "unavailable".
    mlf.setup_mlflow()
    mlf.log_params({"a": 1})
    mlf.log_metrics({"m": 1.0})
    mlf.log_artifact("x")
    mlf.set_tags({"t": "v"})
    assert mlf.log_model(object()) is None
    assert mlf.get_best_run() is None
    assert mlf.load_model("runs:/x/model") is None
    assert mlf.register_model("uri", "name") is None
    assert mlf.transition_model_stage("n", "1", "Production") is False
    with mlf.start_run() as run:
        assert run is None


def test_mlflow_register_and_load(tmp_path):
    from sklearn.ensemble import RandomForestClassifier

    from fraud_detection.utils import mlflow_config as mlf

    mlf.setup_mlflow(tracking_uri=str(tmp_path / "mlruns"), experiment_name="reg")
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    X, y = _xy()
    model.fit(X, y)

    with mlf.start_run():
        uri = mlf.log_model(model, artifact_path="model")
    assert uri is not None
    reloaded = mlf.load_model(uri)
    assert reloaded is not None
    assert reloaded.predict(X).shape == (len(X),)


# --------------------------------------------------------------------------- #
# Optional gradient-boosting trainers. xgboost/lightgbm are optional extras;
# these tests run only when the libraries import successfully (they can fail to
# load on systems without libomp), and skip cleanly otherwise.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model_type", ["xgboost", "lightgbm"])
def test_optional_trainers(model_type, tmp_path):
    from fraud_detection.models import get_trainer
    from fraud_detection.models.trainers import HAS_LIGHTGBM, HAS_XGBOOST

    available = {"xgboost": HAS_XGBOOST, "lightgbm": HAS_LIGHTGBM}
    if not available[model_type]:
        pytest.skip(f"{model_type} not importable in this environment")

    trainer = get_trainer(
        model_type, random_state=0, model_dir=tmp_path, use_early_stopping=False
    )
    X, y = _xy(n=160)
    trainer.fit(X, y)
    assert trainer.predict_proba(X).shape == (len(X), 2)
    assert trainer.get_default_params()


# --------------------------------------------------------------------------- #
# Redis rate limiter falls back to allow-all when redis is unavailable
# --------------------------------------------------------------------------- #
def test_redis_rate_limiter_fallback():
    from fraud_detection.api.rate_limit import RateLimitConfig, RedisRateLimiter

    limiter = RedisRateLimiter(RateLimitConfig(redis_url="redis://localhost:65535"))

    async def run():
        return await limiter.is_allowed("c1"), await limiter.get_client_stats("c1")

    (allowed, headers), stats = asyncio.run(run())
    assert allowed is True  # fail-open when redis can't connect
    assert isinstance(headers, dict)
    assert isinstance(stats, dict)


def test_create_rate_limiter_factory():
    from fastapi import FastAPI

    from fraud_detection.api.rate_limit import create_rate_limiter

    factory = create_rate_limiter(requests_per_minute=10)
    middleware = factory(FastAPI())
    assert middleware is not None
