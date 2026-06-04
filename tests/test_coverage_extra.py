"""Focused unit tests for previously-untested modules.

Covers the MLflow helpers, rate limiter, model trainers, feature selection,
artifact load/version-check, input validation and evaluation helpers.
"""

import asyncio

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection.evaluation import FraudEvaluator, evaluate_model
from fraud_detection.features import FeatureSelector
from fraud_detection.models import RandomForestTrainer, get_trainer


def _xy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"f{i}": rng.normal(0, 1, n) for i in range(8)})
    # Linearly separable-ish target on f0/f1 so models learn something.
    y = pd.Series(((X["f0"] + X["f1"] + rng.normal(0, 0.3, n)) > 0).astype(int))
    return X, y


# --------------------------------------------------------------------------- #
# MLflow helpers
# --------------------------------------------------------------------------- #
def test_mlflow_logging_roundtrip(tmp_path):
    from sklearn.ensemble import RandomForestClassifier

    from fraud_detection.utils import mlflow_config as mlf

    assert mlf.is_mlflow_available() is True
    mlf.setup_mlflow(tracking_uri=str(tmp_path / "mlruns"), experiment_name="t")

    model = RandomForestClassifier(n_estimators=5, random_state=0)
    X, y = _xy()
    model.fit(X, y)

    with mlf.start_run(run_name="unit", tags={"kind": "test"}):
        mlf.log_params({"a": 1, "long": "x" * 300})
        mlf.log_metrics({"roc_auc": 0.9})
        mlf.set_tags({"stage": "test"})
        mlf.log_model(model, artifact_path="model")

    best = mlf.get_best_run(experiment_name="t", metric="roc_auc")
    assert best is not None
    assert best["metrics"]["roc_auc"] == pytest.approx(0.9)


# --------------------------------------------------------------------------- #
# Rate limiter
# --------------------------------------------------------------------------- #
def test_in_memory_rate_limiter_allows_then_denies():
    from fraud_detection.api.rate_limit import InMemoryRateLimiter, RateLimitConfig

    limiter = InMemoryRateLimiter(RateLimitConfig(requests_per_minute=3, burst_size=3))

    async def run():
        results = [await limiter.is_allowed("client-a") for _ in range(5)]
        stats = await limiter.get_client_stats("client-a")
        return results, stats

    results, stats = asyncio.run(run())
    allowed = [ok for ok, _ in results]
    assert allowed[:3] == [True, True, True]
    assert allowed[3] is False  # burst exhausted
    assert stats["minute_requests"] == 3


def test_rate_limit_middleware_returns_429():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fraud_detection.api.rate_limit import RateLimitConfig, RateLimitMiddleware

    app = FastAPI()
    app.add_middleware(
        RateLimitMiddleware,
        config=RateLimitConfig(requests_per_minute=2, burst_size=2),
    )

    @app.get("/ping")
    def ping():
        return {"ok": True}

    client = TestClient(app)
    codes = [client.get("/ping").status_code for _ in range(4)]
    assert 200 in codes
    assert 429 in codes  # limit kicks in
    # Exempt path is never limited.
    assert client.get("/health").status_code in (200, 404)


# --------------------------------------------------------------------------- #
# Trainers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "model_type", ["random_forest", "gradient_boosting", "logistic_regression"]
)
def test_get_trainer_fits_and_predicts(model_type):
    trainer = get_trainer(model_type, random_state=0)
    assert trainer.get_default_params()  # non-empty
    X, y = _xy()
    trainer.fit(X, y)
    preds = trainer.predict(X)
    proba = trainer.predict_proba(X)
    assert len(preds) == len(X)
    assert proba.shape == (len(X), 2)
    assert trainer.is_fitted is True
    assert trainer.get_params()


def test_get_trainer_unknown_raises():
    with pytest.raises(ValueError):
        get_trainer("not_a_model")


def test_cross_validate(tmp_path):
    trainer = RandomForestTrainer(random_state=0, model_dir=tmp_path, n_estimators=10)
    X, y = _xy()
    cv = trainer.cross_validate(X, y, n_folds=3)
    assert set(cv) == {"y_pred", "y_proba", "y_true"}
    assert len(cv["y_proba"]) == len(X)


# --------------------------------------------------------------------------- #
# Artifact save/load + version check
# --------------------------------------------------------------------------- #
def test_load_warns_on_sklearn_version_mismatch(tmp_path, caplog):
    trainer = RandomForestTrainer(random_state=0, model_dir=tmp_path, n_estimators=5)
    X, y = _xy()
    trainer.fit(X, y)
    path = trainer.save(
        filename="m.joblib", threshold=0.4, eval_metrics={"pr_auc": 0.5}
    )

    # Tamper the recorded version to trigger the mismatch warning path.
    art = joblib.load(path)
    art["sklearn_version"] = "0.0.1"
    joblib.dump(art, path)

    with caplog.at_level("WARNING"):
        loaded = RandomForestTrainer.load(path)
    assert any("version mismatch" in r.message.lower() for r in caplog.records)
    assert loaded._threshold == 0.4
    assert loaded._eval_metrics["pr_auc"] == 0.5
    assert loaded.get_feature_importance() is not None


# --------------------------------------------------------------------------- #
# Feature selection
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["importance", "mutual_info", "correlation"])
def test_feature_selector(method):
    X, y = _xy(n=150)
    assert X.shape[1] > 4  # input is genuinely wider than n_features
    selector = FeatureSelector(method=method, n_features=4, random_state=0)
    Xt = selector.fit_transform(X, y)
    assert Xt.shape[0] == X.shape[0]
    # Rows preserved, no columns invented, and output is a genuine subset.
    assert Xt.shape[1] <= X.shape[1]
    assert set(Xt.columns).issubset(set(X.columns))
    assert list(Xt.columns) == selector.get_selected_features()


@pytest.mark.parametrize("method", ["importance", "mutual_info"])
def test_feature_selector_reduces_to_exact_n_features(method):
    """Top-k methods reduce a wide input to exactly n_features columns."""
    X, y = _xy(n=150)
    assert X.shape[1] > 4
    selector = FeatureSelector(method=method, n_features=4, random_state=0)
    Xt = selector.fit_transform(X, y)
    assert Xt.shape[1] == 4
    assert list(Xt.columns) == selector.get_selected_features()


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
def test_input_validator_flags_anomalies_and_bad_values():
    from fraud_detection.api.input_validation import (
        get_validator,
        validate_with_details,
    )

    validator = get_validator()
    normal = {f"V{i}": 0.0 for i in range(1, 29)}
    normal.update({"Time": 90000.0, "Amount": 80.0})
    res = validator.validate(normal)
    assert res.is_valid and res.risk_score >= 0

    anomalous = dict(normal)
    anomalous["V14"] = -50.0  # far outside bounds
    res2 = validator.validate(anomalous)
    assert res2.anomalies  # at least one anomaly flagged

    bad = dict(normal)
    bad["V1"] = float("nan")
    res3 = validator.validate(bad)
    assert res3.is_valid is False

    results, summary = validator.validate_batch([normal, anomalous])
    assert summary["total"] == 2

    _, report = validate_with_details(anomalous)
    assert "V14" in report


# --------------------------------------------------------------------------- #
# Loader extras
# --------------------------------------------------------------------------- #
def test_loader_summary_weights_and_random_split(tmp_path):
    from fraud_detection.data import FraudDataLoader

    rng = np.random.default_rng(1)
    n = 400
    data = {f"V{i}": rng.normal(0, 1, n) for i in range(1, 29)}
    data["Amount"] = np.abs(rng.normal(80, 40, n))
    data["Time"] = rng.uniform(0, 172800, n)
    data["Class"] = (rng.uniform(0, 1, n) < 0.2).astype(int)
    csv = tmp_path / "creditcard.csv"
    pd.DataFrame(data).to_csv(csv, index=False)

    loader = FraudDataLoader(data_path=csv, random_state=0)
    summary = loader.get_summary()
    assert summary["total_records"] == n
    weights = loader.get_class_weights()
    assert set(weights) == {0, 1}

    X, y = loader.get_features_and_target(scale_features=True)
    assert abs(X["Amount"].mean()) < 0.1  # scaled

    X_tr, X_te, y_tr, y_te = loader.get_train_test_split(
        test_size=0.25, temporal=False, scale_features=True
    )
    assert len(X_tr) + len(X_te) == n


# --------------------------------------------------------------------------- #
# Evaluation extras
# --------------------------------------------------------------------------- #
def test_evaluator_helpers():
    rng = np.random.default_rng(0)
    y_true = (rng.uniform(0, 1, 200) < 0.2).astype(int)
    y_proba = np.clip(y_true * 0.6 + rng.uniform(0, 0.4, 200), 0, 1)

    ev = FraudEvaluator()
    for metric in ("f1", "recall", "cost"):
        thr, score = ev.find_optimal_threshold(y_true, y_proba, metric=metric)
        assert 0 <= thr <= 1

    df = ev.evaluate_at_multiple_thresholds(y_true, y_proba)
    assert len(df) > 0
    assert "precision" in ev.get_precision_recall_curve(y_true, y_proba)
    assert "fpr" in ev.get_roc_curve(y_true, y_proba)
    report = ev.get_classification_report(y_true, (y_proba >= 0.5).astype(int))
    assert "Fraud" in report

    result = evaluate_model(y_true, y_proba, threshold=0.5, print_results=False)
    assert 0 <= result.roc_auc <= 1
    assert "roc_auc" in result.to_dict()
    assert "EVALUATION RESULTS" in str(result)
