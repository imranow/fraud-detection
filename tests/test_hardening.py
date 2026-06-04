"""Tests for the second-wave hardening fixes: CORS, auth fail-closed,
input-validation enforcement, /metrics gating, body-size limit, CLI."""

import asyncio
import json

import pytest
from fastapi import HTTPException

from fraud_detection.api import auth
from fraud_detection.api.main import resolve_cors_config

_JSON_HEADERS = {"content-type": "application/json"}


# --------------------------------------------------------------------------- #
# CORS: never serve `*` together with credentials
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "env,expected_origins,expected_creds",
    [
        ("*", ["*"], False),
        ("", ["*"], False),  # empty -> safe default
        (" , ", ["*"], False),  # whitespace-only -> safe default
        ("https://a.com", ["https://a.com"], True),
        ("https://a.com,https://b.com", ["https://a.com", "https://b.com"], True),
        ("*,https://a.com", ["*"], False),  # wildcard in a mixed list collapses
        ("https://a.com,*", ["*"], False),
    ],
)
def test_resolve_cors_config(env, expected_origins, expected_creds):
    origins, creds = resolve_cors_config(env)
    assert origins == expected_origins
    assert creds is expected_creds
    # Invariant: wildcard and credentials are never both active.
    assert not (origins == ["*"] and creds is True)


# --------------------------------------------------------------------------- #
# Auth: fail closed when REQUIRE_AUTH is set but no keys exist; no stale cache
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _clean_auth_env(monkeypatch):
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("REQUIRE_AUTH", raising=False)
    auth._warned_no_keys = False
    yield


def test_require_auth_fails_closed(monkeypatch):
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    assert auth.is_auth_required() is True
    with pytest.raises(HTTPException) as exc:
        asyncio.run(auth.verify_api_key(None))
    assert exc.value.status_code == 503


def test_keys_not_cached_across_changes(monkeypatch):
    # No keys initially -> auth disabled.
    assert auth.is_auth_enabled() is False
    # Configure a key AFTER the first read -> must be picked up immediately.
    monkeypatch.setenv("API_KEYS", "late-key")
    assert auth.is_auth_enabled() is True
    assert asyncio.run(auth.verify_api_key("late-key")) == "late-key"


# --------------------------------------------------------------------------- #
# Input validation enforcement on the API
# --------------------------------------------------------------------------- #
def test_predict_rejects_nan_with_422(loaded_client, sample_transaction):
    bad = dict(sample_transaction)
    bad["V1"] = float("nan")
    # httpx refuses to serialize NaN, so send a raw body (the server's JSON
    # parser accepts NaN). Our validator must then reject it -> 422.
    body = json.dumps(bad)  # allow_nan=True -> emits the NaN token
    resp = loaded_client.post("/predict", content=body, headers=_JSON_HEADERS)
    assert resp.status_code == 422, resp.text


def test_predict_rejects_extreme_with_422(loaded_client, sample_transaction):
    extreme = dict(sample_transaction)
    extreme["Amount"] = 1e308  # finite but overflows engineered features
    resp = loaded_client.post("/predict", json=extreme)
    assert resp.status_code == 422, resp.text


def test_batch_rejects_invalid_member(loaded_client, sample_transaction):
    bad = dict(sample_transaction)
    bad["V2"] = float("inf")
    body = json.dumps({"transactions": [sample_transaction, bad]})
    resp = loaded_client.post("/predict/batch", content=body, headers=_JSON_HEADERS)
    assert resp.status_code == 422, resp.text


# --------------------------------------------------------------------------- #
# /metrics gating + body-size limit
# --------------------------------------------------------------------------- #
def test_metrics_public_by_default(loaded_client):
    assert loaded_client.get("/metrics").status_code == 200


def test_metrics_require_auth_misconfig_503(loaded_client, monkeypatch):
    monkeypatch.setenv("FRAUD_API_METRICS_REQUIRE_AUTH", "true")
    # No API keys configured -> gated endpoint reports misconfiguration.
    assert loaded_client.get("/metrics").status_code == 503


def test_oversized_body_rejected(loaded_client, sample_transaction, monkeypatch):
    # Shrink the limit so a normal request body trips the guard (httpx sets the
    # real Content-Length, so we can't fake an oversized header directly).
    monkeypatch.setenv("FRAUD_API_MAX_BODY_BYTES", "100")
    resp = loaded_client.post("/predict", json=sample_transaction)
    assert resp.status_code == 413


# --------------------------------------------------------------------------- #
# CLI entrypoint exists and works
# --------------------------------------------------------------------------- #
def test_cli_commands():
    from click.testing import CliRunner

    from fraud_detection import __version__
    from fraud_detection.cli import main

    runner = CliRunner()
    assert runner.invoke(main, ["version"]).output.strip() == __version__
    key_result = runner.invoke(main, ["generate-key"])
    assert key_result.exit_code == 0
    assert key_result.output.strip().startswith("fd_")
