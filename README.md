# Fraud Detection System

<div align="center">

![CI](https://github.com/imranow/fraud-detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Demo-FF4B4B.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-blue.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**A production-grade machine learning system for real-time credit card fraud detection.**

[🚀 Live Demo](https://fraud-detection-osf8xo9afx6h4yt8gnrdq8.streamlit.app) • [Features](#-features) • [Quick Start](#-quick-start) • [API Docs](#-api-endpoints)

</div>

---

<div align="center">
<img src="docs/images/demo_screenshot.png" alt="Fraud Detection Demo" width="700"/>
<p><em>Interactive fraud detection dashboard with real-time predictions</em></p>
</div>

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph Client["Client Layer"]
        WEB[Web App]
        MOB[Mobile App]
        API_CLIENT[API Client]
    end

    subgraph Gateway["API Gateway"]
        AUTH[Authentication]
        RATE[Rate Limiter]
        LB[Load Balancer]
    end

    subgraph Application["Application Layer"]
        API[FastAPI Server]
        VALID[Input Validator]
    end

    subgraph ML["ML Pipeline"]
        FE[Feature Engineering]
        MODEL[Random Forest Model]
    end

    subgraph Storage["Data Layer"]
        REDIS[(Redis Cache)]
        MODEL_REG[(Model Registry)]
    end

    subgraph Monitoring["Observability"]
        PROM[Prometheus]
        GRAF[Grafana]
        LOKI[Loki Logs]
        ALERT[Alertmanager]
    end

    WEB --> AUTH
    MOB --> AUTH
    API_CLIENT --> AUTH
    
    AUTH --> RATE
    RATE --> LB
    LB --> API
    
    API --> VALID
    VALID --> FE
    FE --> MODEL

    API --> REDIS
    MODEL --> MODEL_REG
    
    API --> PROM
    PROM --> GRAF
    API --> LOKI
    PROM --> ALERT

    style API fill:#4CAF50,color:#fff
    style MODEL fill:#2196F3,color:#fff
    style PROM fill:#E65100,color:#fff
    style GRAF fill:#F57C00,color:#fff
```

## 🎯 Live Demo

> **Interactive Demo**: [fraud-detection-osf8xo9afx6h4yt8gnrdq8.streamlit.app](https://fraud-detection-osf8xo9afx6h4yt8gnrdq8.streamlit.app) *(Free hosted demo)*
>
> **API Endpoint**: `https://fraud-detection.up.railway.app` *(Deploy your own - see below)*

### Try the Streamlit Demo Locally

```bash
# Clone and run
git clone https://github.com/imranow/fraud-detection.git
cd fraud-detection
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### API Example

```bash
curl -X POST https://your-app.up.railway.app/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 0, "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10, "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62, "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47, "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25, "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07, "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02, "Amount": 149.62}'
```

## 🚀 Features

| Category | Features |
|----------|----------|
| **ML/AI** | Tree-based classifier, 78 engineered features, leakage-free temporal evaluation |
| **API** | FastAPI, async, batch predictions, custom thresholds |
| **Security** | API key auth, rate limiting, input validation |
| **MLOps** | MLflow tracking, DVC pipeline (`dvc repro`), automated retraining |
| **Monitoring** | Prometheus metrics, Grafana dashboards, Loki logs |
| **Infrastructure** | Docker, Kubernetes, CI/CD, HPA autoscaling |
| **Testing** | pytest (model-backed API tests), Locust load tests |

## 📊 Model Performance

The dataset is extremely imbalanced (0.17% fraud), so **PR-AUC is the headline
metric** — ROC-AUC is optimistic at this prevalence and is shown only for
reference. The model is selected and its threshold tuned on a **validation**
split; the **held-out test set is scored exactly once**.

**Honest protocol — chronological (temporal) split** (test set is strictly
later than train, the realistic setting for transactions):

| Metric | Value | Notes |
|--------|-------|-------|
| **PR-AUC** | **0.76** | Headline metric under class imbalance |
| ROC-AUC | 0.94 | For reference only (inflated at 0.17% prevalence) |
| Recall | 73% | Fraud caught at the operating threshold |
| Precision | 79% | Of flagged transactions, share that are fraud |
| F2 Score | 0.74 | Recall-weighted |
| Threshold | 0.33 | Selected on validation (F2-optimal) |

> **Why these numbers differ from a "0.968 ROC-AUC" claim:** a *random*
> train/test split leaks future information on temporal data and inflates the
> score (random-split PR-AUC ≈ 0.80, ROC-AUC ≈ 0.96). The temporal numbers
> above are the honest, deployment-relevant ones. Reproduce both with
> `python scripts/train.py --split-strategy temporal|random`.

Live metrics for the currently-served model are always available at
`GET /model/info` (read from the model artifact, never hardcoded).

## 📥 Getting the Data

The dataset is the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (144MB). It's not included due to size limits.

```bash
# Option 1: Download script (recommended)
python scripts/download_data.py

# Option 2: Manual - download from Kaggle, place in data/raw/

# Option 3: DVC (for teams with remote storage configured)
dvc pull
```

## 📁 Project Structure

```
fraud-detection/
├── src/fraud_detection/
│   ├── api/              # FastAPI + auth + rate limiting
│   ├── data/             # Data loading & preprocessing
│   ├── features/         # Feature engineering + store
│   ├── models/           # Model trainers
│   ├── evaluation/       # Metrics & evaluation
│   └── utils/            # MLflow config, logging
├── k8s/                  # Kubernetes manifests
├── prometheus/           # Alerting rules
├── grafana/              # Dashboards
├── tests/                # Unit + load tests
└── scripts/              # Training, deployment
```

## 🛠️ Quick Start

### Docker (Recommended)

```bash
# Clone
git clone https://github.com/imranow/fraud-detection.git
cd fraud-detection

# Download data
python scripts/download_data.py

# Run with monitoring
docker-compose --profile monitoring up -d

# Test
curl http://localhost:8000/health
```

### Local Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
PYTHONPATH=src uvicorn fraud_detection.api.main:app --reload
```

### CLI

The package installs a `fraud-detection` console script:

```bash
fraud-detection version        # print the package version
fraud-detection generate-key   # generate a new API key
fraud-detection info           # show served model + held-out metrics
fraud-detection serve --port 8000   # run the API with uvicorn
```

## ⚙️ Configuration (environment variables)

All settings are read from the environment, so the defaults are safe for local
dev and can be hardened for production.

| Variable | Description | Default |
|----------|-------------|---------|
| `FRAUD_API_CORS_ORIGINS` | Comma-separated list of allowed CORS origins | `*` |
| `REQUIRE_AUTH` | Fail closed on protected routes when no keys are set | `false` |
| `API_KEYS` / `API_KEY` | Valid API key(s); `API_KEYS` is comma-separated, `API_KEY` is a single key | unset (auth disabled) |
| `FRAUD_API_RPM` | Rate limit: requests per minute | `120` |
| `FRAUD_API_RPH` | Rate limit: requests per hour | `5000` |
| `FRAUD_API_BURST` | Rate limit: burst size | value of `FRAUD_API_RPM` |
| `FRAUD_API_MAX_BODY_BYTES` | Maximum request body size in bytes | `10485760` (10 MiB) |
| `FRAUD_API_METRICS_REQUIRE_AUTH` | Require an API key for `GET /metrics` | `false` |
| `FRAUD_API_USE_REDIS` | Back the rate limiter with Redis (else in-memory) | `false` |
| `REDIS_URL` | Redis connection URL when Redis is enabled | `redis://localhost:6379` |
| `MLFLOW_TRACKING_URI` | MLflow tracking server / store URI | `mlruns` |
| `MLFLOW_EXPERIMENT_NAME` | MLflow experiment name | `fraud-detection` |

## 🔐 API Authentication

```bash
# Generate API key
source .venv/bin/activate
PYTHONPATH=src python -c "from fraud_detection.api.auth import generate_api_key; print(generate_api_key())"

# Use in requests
curl -H "X-API-Key: your-key" http://localhost:8000/predict ...
```

By default, auth is **disabled/open** for local dev when no keys are configured.
Set `REQUIRE_AUTH=true` to **fail closed**: protected endpoints return
`503 Service Unavailable` until `API_KEYS`/`API_KEY` is set.

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /health` | Health check |
| `POST /predict` | Single prediction |
| `POST /predict/batch` | Batch predictions (up to 1000) |
| `GET /model/info` | Model metadata |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Swagger UI |

### Example Response

```json
{
  "is_fraud": false,
  "fraud_probability": 0.0049,
  "risk_level": "LOW",
  "threshold_used": 0.33,
  "input_risk_score": 0.04,
  "processing_time_ms": 12.5
}
```

## 📈 Monitoring Dashboard

Access after running `docker-compose --profile monitoring up -d`:

| Service | URL | Credentials |
|---------|-----|-------------|
| **API Docs** | http://localhost:8000/docs | - |
| **Prometheus** | http://localhost:9090 | - |
| **Grafana** | http://localhost:3000 | admin/admin |

## ☸️ Kubernetes Deployment

```bash
# Deploy all components
./scripts/k8s-deploy.sh deploy

# Or with kubectl
kubectl apply -k k8s/

# Port forward
./scripts/k8s-deploy.sh forward
```

## 🚀 Deploy to Cloud

### Streamlit Cloud (Interactive Demo)

Deploy the interactive Streamlit demo for free:

1. Fork this repo to your GitHub account
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub and select this repo
4. Set main file path to `streamlit_app.py`
5. Click Deploy!

### Railway (API)

[![Deploy on Railway](https://railway.app/button.svg)](https://railway.app/template/fraud-detection)

```bash
# Or via CLI
railway login
railway init
railway up
```

### Google Cloud Run

```bash
gcloud run deploy fraud-detection \
  --source . \
  --region us-central1 \
  --allow-unauthenticated
```

## 🔥 Load Testing

```bash
pip install locust
locust -f tests/load/locustfile.py --host=http://localhost:8000
```

## 🧪 Testing

```bash
# Install test/dev tooling
pip install -r requirements-dev.txt

# Unit + API tests (API tests train a small in-memory model via fixtures,
# so no external model artifact is required)
PYTHONPATH=src pytest tests/ -v --cov=src/fraud_detection

# Load tests
locust -f tests/load/locustfile.py --headless -u 50 -r 10 -t 60s
```

## 🔁 Reproducibility (DVC pipeline)

```bash
pip install -r requirements-dev.txt   # includes dvc

# Reproduce data -> model -> metrics from pinned code + data + params.yaml
dvc repro

# Inspect / compare runs
dvc metrics show
dvc metrics diff
```

`dvc repro` produces the deterministic artifact `models/model.joblib` (plus
`reports/metrics.json`) from pinned code + data + `params.yaml`. The API serves
`models/model.joblib` if present, otherwise it falls back to the latest
`models/*.joblib`.

Training parameters live in [`params.yaml`](params.yaml); the pipeline graph is
in [`dvc.yaml`](dvc.yaml). Experiments are also tracked in MLflow
(`mlflow ui` to browse runs).

## 📝 License

MIT License - feel free to use for your own projects!

---

<div align="center">

**Built with ❤️ by [Imran](https://github.com/imranow)**

</div>
