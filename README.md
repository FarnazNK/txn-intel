# TxnIntel — Financial Transaction Machine Learning & MLOps

**A hands-on reference platform for transaction anomaly detection, customer churn prediction, recommendation systems and end-to-end ML engineering.**

[![CI](https://github.com/FarnazNK/txn-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/FarnazNK/txn-intel/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-ML-EE4C2C?logo=pytorch&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)

Explore how financial transaction data moves from synthetic generation and point-in-time features to model training, inference, monitoring and LLM-assisted analysis — in one repository.

**Start here:** [Models](./app/ml/models/) · [API](./app/api/main.py) · [Data generator](./scripts/generate_data.py) · [Tests](./tests/) · [CI](./.github/workflows/ci.yml)

## Why TxnIntel?

| Capability | Implementation |
| --- | --- |
| Transaction anomaly detection | Keras autoencoder reconstruction error + supervised dense classifier |
| Customer churn prediction | PyTorch MLP, class-weighted binary cross-entropy and AdamW |
| Recommendations | PyTorch two-tower model with BPR loss + Keras ranker |
| Feature engineering | PostgreSQL point-in-time joins and Redis online cache |
| Model lifecycle | Framework-agnostic registry, champion/challenger selection and promotion |
| Model monitoring | Population Stability Index (PSI) and Kolmogorov–Smirnov (KS) statistic |
| Financial data exploration | SQL and semantic retrieval tools for an Anthropic LLM agent |

Useful for developers learning financial ML, fraud/anomaly detection techniques, recommendation systems, feature stores and MLOps architecture. Injected anomalies are synthetic labels, not verified fraud.

## Quick start

Requires Python 3.11, Docker with Compose, and local PostgreSQL/Redis services. Begin with the small dataset configuration used by CI rather than the full-scale generator defaults.

```bash
git clone https://github.com/FarnazNK/txn-intel.git
cd txn-intel
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
docker compose up -d postgres redis
python -m scripts.generate_data --merchants 10 --customers 200 --transactions 5000 --months 6 --seed 1
python -m scripts.load_to_postgres
python -m scripts.train_all
uvicorn app.api.main:app --reload
```

Consult [environment configuration](./.env.example) for connection settings and optional Anthropic credentials. Once the API is running, visit `http://localhost:8000/docs` for interactive API documentation. Successful inference requires trained model artifacts and working services; the commands are a local development path, not a verified hosted demo.

```bash
pytest tests/test_registry.py tests/test_drift.py tests/test_agent_tools.py tests/test_data_generator.py -v
```

## Architecture

```mermaid
flowchart TD
    G[Synthetic transaction generator] --> P[(PostgreSQL + pgvector)]
    P --> F[Point-in-time feature store]
    F <--> R[(Redis online cache)]
    F --> T[PyTorch and Keras training]
    T --> M[Model registry]
    M --> A[FastAPI inference]
    F --> A
    P --> L[SQL and vector retrieval agent]
    L --> A
    A --> D[Prediction logs and drift monitoring]
```

| API route | Purpose |
| --- | --- |
| `/predict/churn` | Customer churn inference |
| `/predict/anomaly` | Transaction anomaly inference |
| `/recommend` | Product recommendations |
| `/agent/query` | LLM-assisted data exploration |

## Synthetic dataset at scale

The generator is configurable and seeded for reproducible experiments. Its default target scale is:

| Entity | Default scale |
| --- | ---: |
| Merchants | 500 |
| Industry verticals | 12 |
| Customers | 50,000 |
| Transactions | 5,000,000 |
| Observation window | 24 months |
| SKUs | 2,000 |
| Support tickets | Approximately 120,000 |
| Injected anomalies | Approximately 0.8% |

The data includes weekly and annual seasonality, customer cohort decay, merchant-level pricing, basket affinity and declining engagement patterns. All records are synthetic; there is no real customer PII. These are generator targets, not measured production throughput or validated real-world performance.

## ML engineering and statistical monitoring

- **Training:** custom PyTorch loops with early stopping; Keras functional models, autoencoders and callbacks; scikit-learn preprocessing.
- **Feature store:** PostgreSQL offline features with point-in-time joins and a Redis online cache.
- **Registry:** PyTorch state dictionaries, native Keras files and joblib sidecars; registered metrics, training windows, schemas, atomic champion promotion and metric-based garbage collection.
- **Serving:** FastAPI loads champion models at startup and records predictions for monitoring.
- **Drift:** nightly monitoring logic compares feature distributions with PSI and prediction distributions with the KS statistic against training references.
- **Infrastructure:** Docker Compose for PostgreSQL/pgvector, Redis and the API.
- **Quality:** GitHub Actions includes selected unit tests, generator smoke tests, a training attempt and Docker builds. Training commands currently tolerate failure, so CI is not a strict successful-training gate.

## Repository map

| Path | Contents |
| --- | --- |
| [`app/ml/models/`](./app/ml/models/) | Churn, anomaly and recommendation models |
| [`app/ml/features/`](./app/ml/features/) | Feature views and point-in-time joins |
| [`app/ml/registry.py`](./app/ml/registry.py) | Model artifact lifecycle |
| [`app/monitoring/`](./app/monitoring/) | Drift and performance monitoring |
| [`app/api/`](./app/api/) | FastAPI routes and schemas |
| [`app/agents/`](./app/agents/) | LLM agent and tools |
| [`app/db/`](./app/db/) | Database models and sessions |
| [`scripts/`](./scripts/) | Generation, ingestion and training entry points |
| [`tests/`](./tests/) | Automated tests |

## Scope and roadmap

TxnIntel is an engineering reference project, not a production SaaS deployment, trading strategy or validated fraud prevention product. No public API, real-world predictive performance or production latency is claimed.

Potential next steps include strict end-to-end training checks, temporal holdout evaluation, precision-recall and calibration reports for imbalanced labels, baseline comparisons and reproducible inference latency benchmarks.

## Feedback

If you find this reference useful for learning financial machine learning or building ML infrastructure, consider starring the repository. Suggestions, reproducibility reports and technical feedback are welcome.
