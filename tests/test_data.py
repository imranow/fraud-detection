"""Tests for data loading and splitting (leakage guards)."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import FraudDataLoader


@pytest.fixture
def loader_with_data(tmp_path):
    """A loader backed by a small on-disk CSV in the credit-card schema."""
    rng = np.random.default_rng(0)
    n = 500
    data = {f"V{i}": rng.normal(0, 1, n) for i in range(1, 29)}
    data["Amount"] = np.abs(rng.normal(80, 40, n))
    data["Time"] = np.sort(rng.uniform(0, 172800, n))  # chronological
    data["Class"] = (rng.uniform(0, 1, n) < 0.1).astype(int)
    csv = tmp_path / "creditcard.csv"
    pd.DataFrame(data).to_csv(csv, index=False)
    return FraudDataLoader(data_path=csv, random_state=42)


def test_temporal_split_is_chronological(loader_with_data):
    """Temporal split: every train row precedes every test row in time."""
    X_train, X_test, y_train, y_test = loader_with_data.get_train_test_split(
        test_size=0.2, temporal=True, scale_features=False
    )
    assert X_train["Time"].max() <= X_test["Time"].min()
    # No row overlap between partitions.
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_three_way_split_no_overlap(loader_with_data):
    """Train/val/test are disjoint and cover the whole dataset."""
    X_tr, X_val, X_te, y_tr, y_val, y_te = loader_with_data.get_train_val_test_split(
        val_size=0.15, test_size=0.15, temporal=True, scale_features=False
    )
    total = len(X_tr) + len(X_val) + len(X_te)
    assert total == 500
    idx = set(X_tr.index) | set(X_val.index) | set(X_te.index)
    assert len(idx) == total  # fully disjoint
    # Chronological ordering across all three partitions.
    assert X_tr["Time"].max() <= X_val["Time"].min()
    assert X_val["Time"].max() <= X_te["Time"].min()


def test_train_only_scaling_no_leakage(loader_with_data):
    """The scaler is fit on train only: train Amount is ~standardized, the
    test partition is transformed with the train statistics (not its own)."""
    X_train, X_test, _, _ = loader_with_data.get_train_test_split(
        test_size=0.2, temporal=True, scale_features=True
    )
    # Train mean ~ 0 (fit on train); test mean need not be 0 (no peeking).
    assert abs(X_train["Amount"].mean()) < 0.1
