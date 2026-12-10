# TxnIntel — Financial Transaction ML & Risk Analytics

**A hands-on reference platform for transaction anomaly detection, customer churn prediction, recommendation systems and end-to-end ML engineering.**

[![CI](https://github.com/FarnazNK/txn-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/FarnazNK/txn-intel/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-ML-EE4C2C?logo=pytorch&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)

Explore how financial transaction data moves from synthetic generation and point-in-time features to model training, inference, monitoring and LLM-assisted analysis — in one repository.

**Start here:** [Models](./app/ml/models/) · [API](./app/api/main.py) · [Data generator](./scripts/generate_data.py) · [Tests](./tests/) · [CI](./.github/workflows/ci.yml)

## Measured research results

A chronological synthetic anomaly holdout from [GitHub Actions](https://github.com/FarnazNK/txn-intel/actions/runs/46542388429) contains **7,595 actual transactions**, including **1,519 test rows and 18 positive labels** (1.18% prevalence).

| Model | Average precision ↑ | ROC-AUC ↑ | Brier ↓ | Warm p95 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Prevalence baseline | 0.0118 | 0.5000 | 0.01173 | 0.007 ms |
| Logistic regression | 0.1459 | 0.8484 | **0.01120** | 0.476 ms |
| Gradient boosting | **0.2113** | **0.8542** | 0.01254 | 0.618 ms |

![Measured precision-recall and calibration curves](./docs/images/measured-evaluation.svg)

Boosting ranks anomalies better in this run; logistic regression has the lowest Brier score. With only 18 positive test examples, neither result establishes real-world performance. Latency measures warm single-row sklearn prediction on a Linux x86_64 CI runner, not HTTP serving. [Full archived methodology and metrics](./docs/results/2026-12-01.md).

The current experiment adds a validation-only cost threshold and exploratory bootstrap uncertainty; these additions are not part of the archived results above.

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
python -m scripts.generate_data --merchants 10 --customers 1000 --transactions 20000 --months 12 --seed 1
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
- **Quality:** GitHub Actions includes selected unit tests, generator smoke tests, a training attempt and Docker builds. Training failures now fail CI; successful execution must be confirmed in GitHub Actions.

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

## Hugging Face transaction sequence research

An optional local experiment uses a small Hugging Face BERT encoder trained from scratch on synthetic transaction sequences. Strictly earlier same-customer history, chronological partitions, training-only scaling and validation-based checkpoint selection prevent future transaction features from entering training or evaluation inputs. The experiment compares against a current-transaction gradient boosting baseline on identical holdout rows and saves Safetensors weights and JSON metrics without automatic model promotion.

See [Transformer research](./docs/transformer-research.md) for isolated CPU setup, security boundaries and execution instructions. No paid service or pretrained model download is required. Measured transformer results will only be reported after execution; pretrained fine-tuning and production integration are not implemented by this experiment.

## Mathematical foundations and design decisions

[Research methodology](./docs/research-methodology.md) covers reconstruction error, BPR, PSI, Brier score, decision costs, validation and framework trade-offs.

## Research lab: evaluation, charts and benchmarks

A separate chronological holdout experiment compares a prevalence baseline, logistic regression and gradient boosting on synthetic anomaly labels. It uses transaction-time features only, trains on the earliest 60%, chooses a decision threshold on the next 20%, and evaluates on the final 20% (timestamp ties stay together). It does not claim to evaluate the registry's neural models.

```bash
pip install -r requirements-research.txt
python -m scripts.generate_data --merchants 10 --customers 1000 --transactions 20000 --months 12 --seed 1
python -m scripts.evaluate_anomaly
streamlit run demo/app.py
```

Outputs: precision–recall and calibration PNGs, average precision, ROC-AUC, Brier score, warm p50/p95/p99 model latency and holdout predictions in `reports/anomaly/`. CI is configured to upload this report on success. The new report also includes validation-selected hypothetical decision costs and row-bootstrap AP intervals.

**Notebooks:** [Temporal anomaly research](./notebooks/01_anomaly_research.ipynb) · [Threshold analysis](./notebooks/02_threshold_analysis.ipynb). Start JupyterLab from the repository root and use the root as the working directory.

**HTTP benchmark:** with the trained local API running, save a valid request body to a JSON file and run `python -m scripts.benchmark_api --url http://127.0.0.1:8000/predict/anomaly --payload payload.json`. Failed responses abort the benchmark. This measures sequential end-to-end HTTP latency, not production capacity.

**Local demo:** the Streamlit research lab lets users inspect measured metrics, change an exploratory decision threshold and view the confusion matrix. No public deployment is claimed.

## License

[MIT](./LICENSE).

## Scope and roadmap

TxnIntel is an engineering reference project, not a production SaaS deployment, trading strategy or validated fraud prevention product. No public API, real-world predictive performance or production latency is claimed.

Next steps: temporal evaluation of the registry's neural models, validation-only threshold selection, uncertainty estimates and a hosted demo. The existing neural training pipelines use their original split methods and are not certified leakage-free. The synthetic generator accepts --end-date to fix the calendar window.

## Contributing

[Contribution guidelines](./CONTRIBUTING.md).

## Feedback

If you find this reference useful for learning financial machine learning or building ML infrastructure, consider starring the repository. Suggestions, reproducibility reports and technical feedback are welcome.
