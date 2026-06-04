"""FastAPI application for fraud detection service."""

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import JSONResponse, Response

from fraud_detection import __version__
from fraud_detection.api.auth import is_auth_enabled, verify_api_key
from fraud_detection.api.input_validation import get_validator
from fraud_detection.api.rate_limit import RateLimitConfig, RateLimitMiddleware
from fraud_detection.api.schemas import (
    BatchPredictionOutput,
    BatchTransactionInput,
    HealthResponse,
    ModelInfoResponse,
    PredictionOutput,
    TransactionInput,
)
from fraud_detection.api.service import get_model_service, init_model_service
from fraud_detection.utils.logging import get_logger

logger = get_logger(__name__)

# Prometheus metrics
PREDICTIONS_TOTAL = Counter(
    "fraud_predictions_total",
    "Total number of predictions made",
    ["result"],
)
PREDICTION_LATENCY = Histogram(
    "fraud_prediction_latency_seconds",
    "Time spent processing prediction requests",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)
FRAUD_DETECTED = Counter(
    "fraud_detected_total",
    "Total number of fraud cases detected",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup
    logger.info("Starting fraud detection API...")

    try:
        # Prefer the stable DVC-produced artifact, else the latest model file.
        model_dir = Path("models")
        stable = model_dir / "model.joblib"
        if stable.exists():
            latest_model = stable
        else:
            model_files = sorted(model_dir.glob("*.joblib"))
            latest_model = model_files[-1] if model_files else None

        if latest_model is not None:
            init_model_service(model_path=latest_model)
            logger.info(f"Model loaded: {latest_model}")
        else:
            logger.warning(
                "No model found. API will return errors until model is loaded."
            )
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")

    yield

    # Shutdown
    logger.info("Shutting down fraud detection API...")


# Create FastAPI app
app = FastAPI(
    title="Fraud Detection API",
    description="""
    Production-grade API for real-time credit card fraud detection.

    ## Features
    - Single and batch transaction predictions
    - Risk level classification (LOW, MEDIUM, HIGH, CRITICAL)
    - Statistical input validation / anomaly scoring
    - Token-bucket rate limiting
    - Prometheus metrics for monitoring
    - Health checks for orchestration

    ## Model
    A tree-based classifier trained on the credit-card dataset (284,807
    transactions, 0.17% fraud). Evaluated on a held-out, chronologically-later
    test set. Because the data is highly imbalanced, **PR-AUC** is the headline
    metric (ROC-AUC is reported for reference but is optimistic at this
    prevalence). Live metrics are exposed at `GET /model/info`.
    """,
    version=__version__,
    lifespan=lifespan,
)


# ---- CORS ----------------------------------------------------------------
def resolve_cors_config(origins_env: str):
    """Resolve a safe (origins, allow_credentials) pair from the env value.

    A wildcard origin is incompatible with credentialed requests. If a wildcard
    appears *anywhere* in the list we collapse to ["*"] and DISABLE credentials,
    so there is no way to end up serving `ACAO: *` together with `ACAC: true`
    (the unsafe combination), even on a misconfigured mixed list.
    """
    origins = [o.strip() for o in origins_env.split(",") if o.strip()] or ["*"]
    if "*" in origins:
        return ["*"], False
    return origins, True


_cors_origins, _allow_credentials = resolve_cors_config(
    os.getenv("FRAUD_API_CORS_ORIGINS", "*")
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ---- Rate limiting -------------------------------------------------------
_rpm = int(os.getenv("FRAUD_API_RPM", "120"))
app.add_middleware(
    RateLimitMiddleware,
    config=RateLimitConfig(
        requests_per_minute=_rpm,
        requests_per_hour=int(os.getenv("FRAUD_API_RPH", "5000")),
        # Burst defaults to the per-minute limit so the advertised
        # X-RateLimit-Limit matches the real instantaneous ceiling.
        burst_size=int(os.getenv("FRAUD_API_BURST", str(_rpm))),
        use_redis=os.getenv("FRAUD_API_USE_REDIS", "false").lower() == "true",
        redis_url=os.getenv("REDIS_URL", ""),
    ),
)

# ---- Request body size limit --------------------------------------------
# Fast-reject oversized bodies via the Content-Length header (cheap DoS guard).
# This is defense-in-depth, not the authoritative limit: a chunked/streaming
# request without Content-Length bypasses it, so the real cap should be enforced
# at the ASGI server / ingress (e.g. uvicorn limits, nginx client_max_body_size).
# The app also bounds work via BatchTransactionInput.max_length (<=1000 items).
# Read at request time so it is configurable per-deployment (and testable).
_DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    max_bytes = int(os.getenv("FRAUD_API_MAX_BODY_BYTES", str(_DEFAULT_MAX_BODY_BYTES)))
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request body exceeds {max_bytes} bytes"},
                )
        except ValueError:
            pass
    return await call_next(request)


async def verify_metrics_access(_: str = Depends(verify_api_key)) -> None:
    """Gate /metrics behind auth when FRAUD_API_METRICS_REQUIRE_AUTH=true.

    Defaults to public (the usual Prometheus scrape setup); set the env var to
    require an API key so prediction volumes / latencies aren't world-readable.
    """
    require = os.getenv("FRAUD_API_METRICS_REQUIRE_AUTH", "false").lower() == "true"
    if require and not is_auth_enabled():
        raise HTTPException(
            status_code=503, detail="Metrics auth required but no API keys configured"
        )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Fraud Detection API",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint for load balancers and orchestration."""
    service = get_model_service()

    return HealthResponse(
        status="healthy" if service.is_loaded else "degraded",
        model_loaded=service.is_loaded,
        model_name=service.model_name if service.is_loaded else "none",
        version=__version__,
        timestamp=datetime.now(),
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info(_: str = Depends(verify_api_key)):
    """Get information about the loaded model."""
    service = get_model_service()

    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return ModelInfoResponse(
        model_name=service.model_name,
        n_features=len(service.feature_names),
        feature_names=service.feature_names,
        threshold=service.threshold,
        # Surface the real held-out metrics (PR-AUC, ROC-AUC, recall, ...)
        # alongside the training metadata, instead of hardcoded numbers.
        training_metrics={**service.training_metrics, **service.eval_metrics},
    )


@app.post("/predict", response_model=PredictionOutput, tags=["Predictions"])
async def predict_transaction(
    transaction: TransactionInput,
    threshold: Optional[float] = Query(
        None, ge=0.0, le=1.0, description="Custom threshold"
    ),
    _: str = Depends(verify_api_key),
):
    """
    Predict fraud for a single transaction.

    Returns the fraud classification, probability, and risk level.
    """
    service = get_model_service()

    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Use custom threshold if provided
    if threshold is not None:
        original_threshold = service.threshold
        service.threshold = threshold

    start_time = time.time()

    try:
        tx = transaction.model_dump()

        # Statistical input validation / anomaly scoring. Reject structurally
        # invalid input (NaN/Inf/non-numeric) with 422 rather than letting it
        # reach the model and surface as a 500.
        validation = get_validator().validate(tx)
        if not validation.is_valid:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Invalid transaction input",
                    "warnings": validation.warnings,
                },
            )
        if validation.warnings:
            logger.warning(
                "Input anomalies for prediction request: %s",
                "; ".join(validation.warnings[:3]),
            )

        try:
            is_fraud, probability, risk_level = service.predict_single(tx)
        except (ValueError, FloatingPointError) as exc:
            # e.g. extreme magnitudes producing non-finite engineered features.
            logger.warning("Prediction failed for malformed input: %s", exc)
            raise HTTPException(
                status_code=422,
                detail="Input could not be processed into valid features",
            )

        # Record metrics
        latency = time.time() - start_time
        PREDICTION_LATENCY.observe(latency)
        PREDICTIONS_TOTAL.labels(result="fraud" if is_fraud else "legit").inc()

        if is_fraud:
            FRAUD_DETECTED.inc()

        return PredictionOutput(
            is_fraud=is_fraud,
            fraud_probability=probability,
            risk_level=risk_level,
            threshold_used=service.threshold,
            input_risk_score=round(validation.risk_score, 4),
            processing_time_ms=round(latency * 1000, 3),
        )

    finally:
        # Restore original threshold
        if threshold is not None:
            service.threshold = original_threshold


@app.post("/predict/batch", response_model=BatchPredictionOutput, tags=["Predictions"])
async def predict_batch(
    batch: BatchTransactionInput,
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    _: str = Depends(verify_api_key),
):
    """
    Predict fraud for multiple transactions in batch.

    Maximum 1000 transactions per request.
    """
    service = get_model_service()

    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if threshold is not None:
        original_threshold = service.threshold
        service.threshold = threshold

    start_time = time.time()

    try:
        transactions = [t.model_dump() for t in batch.transactions]

        # Validate the whole batch; reject if any transaction is structurally
        # invalid so we never feed NaN/Inf to the model.
        validator = get_validator()
        invalid = [
            i
            for i, tx in enumerate(transactions)
            if not validator.validate(tx).is_valid
        ]
        if invalid:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Invalid transactions in batch",
                    "indices": invalid[:20],
                },
            )

        try:
            results = service.predict(transactions)
        except (ValueError, FloatingPointError) as exc:
            logger.warning("Batch prediction failed for malformed input: %s", exc)
            raise HTTPException(
                status_code=422,
                detail="Input could not be processed into valid features",
            )

        predictions = [
            PredictionOutput(
                is_fraud=is_fraud,
                fraud_probability=prob,
                risk_level=risk,
                threshold_used=service.threshold,
            )
            for is_fraud, prob, risk in results
        ]

        fraud_count = sum(1 for p in predictions if p.is_fraud)
        latency = (time.time() - start_time) * 1000  # Convert to ms

        # Record metrics
        PREDICTION_LATENCY.observe(latency / 1000)
        for p in predictions:
            PREDICTIONS_TOTAL.labels(result="fraud" if p.is_fraud else "legit").inc()
        FRAUD_DETECTED.inc(fraud_count)

        return BatchPredictionOutput(
            predictions=predictions,
            total_transactions=len(predictions),
            fraud_detected=fraud_count,
            processing_time_ms=latency,
        )

    finally:
        if threshold is not None:
            service.threshold = original_threshold


@app.get("/metrics", tags=["Monitoring"])
async def metrics(_: None = Depends(verify_metrics_access)):
    """Prometheus metrics endpoint.

    Public by default (standard scrape setup); set
    FRAUD_API_METRICS_REQUIRE_AUTH=true to require an API key.
    """
    return Response(
        content=generate_latest(),
        media_type="text/plain",
    )


# For running with uvicorn directly
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "fraud_detection.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
