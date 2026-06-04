"""Pytest configuration and fixtures."""

import os
import sys
from pathlib import Path

# Neutralize rate limiting for the shared API app BEFORE it is imported.
# The app uses a process-global in-memory limiter; without this, requests
# accumulated across tests (same client id) can trip 429s depending on test
# order/timing. Dedicated rate-limit tests build their own app with explicit
# low limits, so they are unaffected by these high values.
os.environ.setdefault("FRAUD_API_RPM", "1000000")
os.environ.setdefault("FRAUD_API_RPH", "100000000")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _make_dataset(n_samples: int = 300, fraud_rate: float = 0.1, seed: int = 7):
    """Build a small, separable synthetic dataset shaped like the real data.

    Columns match the credit-card schema (Time, V1-V28, Amount). Fraud rows are
    shifted on a few V components so a tree model can actually learn signal —
    enough to exercise the real prediction path in tests.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(2, int(n_samples * fraud_rate))
    n_legit = n_samples - n_fraud

    def _block(n, shift):
        data = {f"V{i}": rng.normal(0, 1, n) for i in range(1, 29)}
        # Inject signal into the components known to matter for fraud.
        for v in ("V14", "V17", "V12", "V10"):
            data[v] = data[v] + shift
        data["Amount"] = np.abs(rng.normal(80, 50, n))
        return pd.DataFrame(data)

    legit = _block(n_legit, shift=0.0)
    fraud = _block(n_fraud, shift=-4.0)
    X = pd.concat([legit, fraud], ignore_index=True)
    y = pd.Series([0] * n_legit + [1] * n_fraud, name="Class")

    # Shuffle and assign a Time column.
    order = rng.permutation(len(X))
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    X["Time"] = np.arange(len(X), dtype=float) * 100.0
    X = X[[f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]]
    return X, y


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory) -> Path:
    """Train a small, fully-bundled model artifact and return its path.

    The artifact bundles the fitted FeatureEngineer, the validation-selected
    threshold and held-out metrics — exactly like the production training
    pipeline — so API tests exercise real inference.
    """
    from fraud_detection.evaluation import FraudEvaluator
    from fraud_detection.features import FeatureEngineer
    from fraud_detection.models import RandomForestTrainer

    X, y = _make_dataset()
    split = int(len(X) * 0.7)
    X_tr, X_val = X.iloc[:split], X.iloc[split:]
    y_tr, y_val = y.iloc[:split], y.iloc[split:]

    fe = FeatureEngineer()
    fe.fit(X_tr, y_tr)
    X_tr_fe = fe.transform(X_tr)
    X_val_fe = fe.transform(X_val)

    model_dir = tmp_path_factory.mktemp("models")
    trainer = RandomForestTrainer(
        random_state=7, model_dir=model_dir, n_estimators=40, max_depth=6
    )
    trainer.fit(X_tr_fe, y_tr)

    proba = trainer.predict_proba(X_val_fe)[:, 1]
    evaluator = FraudEvaluator()
    threshold, _ = evaluator.find_optimal_threshold(y_val.values, proba, metric="f2")
    metrics = evaluator.evaluate(y_val.values, proba, threshold=threshold).to_dict()

    path = trainer.save(
        filename="random_forest_test.joblib",
        feature_engineer=fe,
        threshold=threshold,
        eval_metrics={k: v for k, v in metrics.items() if isinstance(v, (int, float))},
    )
    return Path(path)


@pytest.fixture
def loaded_client(trained_model_path):
    """A TestClient backed by a real, loaded model service."""
    from fastapi.testclient import TestClient

    from fraud_detection.api import service as service_module
    from fraud_detection.api.main import app

    service_module.init_model_service(model_path=trained_model_path)
    try:
        yield TestClient(app)
    finally:
        # Reset global service so other tests aren't affected.
        service_module._model_service = None


@pytest.fixture
def sample_transaction() -> dict:
    """Single sample transaction for testing."""
    return {
        "Time": 0.0,
        "V1": -1.359807134,
        "V2": -0.072781173,
        "V3": 2.536346738,
        "V4": 1.378155224,
        "V5": -0.338321107,
        "V6": 0.462387778,
        "V7": 0.239598554,
        "V8": 0.098697901,
        "V9": 0.363787079,
        "V10": 0.090794172,
        "V11": -0.551599533,
        "V12": -0.617800856,
        "V13": -0.991389847,
        "V14": -0.311169354,
        "V15": 1.468176972,
        "V16": -0.470400525,
        "V17": 0.207971242,
        "V18": 0.02579058,
        "V19": 0.403992960,
        "V20": 0.251412098,
        "V21": -0.018306778,
        "V22": 0.277837576,
        "V23": -0.110473910,
        "V24": 0.066928075,
        "V25": 0.128539358,
        "V26": -0.189114844,
        "V27": 0.133558377,
        "V28": -0.021053053,
        "Amount": 149.62,
    }


@pytest.fixture
def sample_dataframe(sample_transaction) -> pd.DataFrame:
    """Sample DataFrame with multiple transactions."""
    # Create 100 sample transactions with some variation
    np.random.seed(42)
    n_samples = 100

    data = []
    for i in range(n_samples):
        tx = sample_transaction.copy()
        # Add noise to create variation
        for key in tx:
            if key != "Time":
                tx[key] = tx[key] + np.random.normal(0, 0.1)
        tx["Time"] = float(i * 100)
        data.append(tx)

    return pd.DataFrame(data)


@pytest.fixture
def sample_labels() -> pd.Series:
    """Sample labels for testing (5% fraud rate)."""
    np.random.seed(42)
    labels = np.zeros(100)
    labels[:5] = 1  # 5 fraud cases
    np.random.shuffle(labels)
    return pd.Series(labels, name="Class")


@pytest.fixture
def fraud_transaction() -> dict:
    """Sample fraudulent transaction (based on fraud patterns)."""
    return {
        "Time": 472.0,
        "V1": -2.3015,
        "V2": 1.7598,
        "V3": -0.3598,
        "V4": 2.3304,
        "V5": -0.8213,
        "V6": -0.0758,
        "V7": 0.5627,
        "V8": -0.3999,
        "V9": -0.2381,
        "V10": -1.5253,
        "V11": 2.0325,
        "V12": -4.8312,
        "V13": 0.2145,
        "V14": -6.5871,  # V14 is very negative - fraud signal
        "V15": -0.2376,
        "V16": -1.3088,
        "V17": -5.5401,
        "V18": -1.8095,
        "V19": 0.7684,
        "V20": 0.4052,
        "V21": 0.3989,
        "V22": 0.8151,
        "V23": 0.0387,
        "V24": -0.4252,
        "V25": -0.0698,
        "V26": -0.0237,
        "V27": 0.5995,
        "V28": 0.3032,
        "Amount": 1.00,
    }
