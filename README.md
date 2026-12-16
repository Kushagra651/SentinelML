# SentinelML

Production ML monitoring, delayed-label calibration, shadow/canary rollout, and automated retraining stack. Supports both **UCI Adult Income** (tabular serving, drift injection, Airflow DAGs) and **OpenML Electricity (`Elec2`, 45,312 chronological records)** for real-world non-stationary concept drift benchmarking, with Prometheus + Grafana observability and a dark-mode Streamlit control plane.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Data Sources                             │
│              (DB / CSV / S3 via data/ingest.py)                 │
└───────────────────────────┬─────────────────────────────────────┘
                            │
              ┌─────────────▼──────────────┐
              │   Airflow: training_dag     │  weekly
              │  ingest→validate→features  │
              │  →train→evaluate→register  │
              └─────────────┬──────────────┘
                            │ artifacts/
                            ▼
┌───────────────────────────────────────────────────────────────┐
│                    FastAPI  :8000                              │
│   POST /predict   POST /predict/batch   GET /metrics          │
│   api/predict.py  api/logger.py  api/metrics.py               │
└───────────┬───────────────────────────────┬───────────────────┘
            │ prediction logs               │ /metrics
            ▼                               ▼
      Postgres :5432              Prometheus Exporter :9100
      public.prediction_logs      (drift + quality + API metrics)
      drift_reports                          │
      quality_reports                        ▼
      model_registry                  Prometheus :9090
      alert_log                              │
            │                               ▼
            └──────────────────────► Grafana :3000
                                     (dashboards + alerts)
            ┌──────────────────────────────────────┐
            │   Airflow: drift_check_dag  (6h)     │
            │   load_ref→fetch_live→drift→quality  │
            │   →gate (drift, quality in parallel)│
            └──────────────┬───────────────────────┘
                           │ sets Airflow Variable
            ┌──────────────▼───────────────────────┐
            │  Airflow: retrain_trigger_dag (6h+30m)│
            │  check cooldown → trigger training   │
            └──────────────────────────────────────┘
```

Note: drift and quality reports are JSON files under `artifacts/`, not Postgres rows. Prediction logs are written by `api/logger.py` to `public.prediction_logs`; `ml.prediction_logs` in `init_db.sql` is currently unused.

---

## Quick Start

```bash
# 1. Clone and configure
git clone https://github.com/Kushagra651/SentinelML
cd SentinelML
cp .env.example .env
# Edit .env — fill in POSTGRES_PASSWORD, SLACK_WEBHOOK_URL, etc.

# 2. Start the stack
docker compose up -d

# 3. Verify services
docker compose ps
curl http://localhost:8000/health      # API
curl http://localhost:9090/-/healthy   # Prometheus
open http://localhost:3000             # Grafana (admin / see .env)
open http://localhost:8080             # Airflow  (admin / see .env)
```

### Generate Airflow Fernet key
```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
# Paste output into AIRFLOW_FERNET_KEY in .env
```

---

## Project Structure

```
SentinelML/
├── api/
│   ├── schemas.py          # PredictionInput / PredictionOutput / HealthResponse (Pydantic v2)
│   ├── predict.py          # Model loading, hot-reload, predict() / predict_batch()
│   ├── logger.py           # Async prediction logger → Postgres + JSONL
│   ├── metrics.py          # In-process metrics registry (thread-safe singleton)
│   └── main.py             # FastAPI app: /predict /metrics /logs /model/reload
├── data/
│   ├── ingest.py               # Pull raw UCI Adult DataFrame from DB / CSV / S3
│   ├── temporal_ingest.py      # Download & chronologically split OpenML Elec2 (45,312 rows)
│   ├── validate.py             # 5 hard + 2 soft checks → ValidationReport
│   ├── features.py             # FeaturePipeline fit/transform/save/load
│   └── drift_injector.py       # 6 active drift injectors + 1 no-op (temporal) for testing
├── training/
│   ├── train.py                # 7-step pipeline → model + pipeline artifacts
│   ├── evaluate.py             # Held-out eval: metrics, confusion matrix, calibration
│   └── register_model.py       # gates + ROC-AUC delta check, production_model.json pointer, registry JSON, audit log
├── monitoring/
│   ├── drift_report.py         # KS / Chi2 / PSI per feature + prediction drift
│   ├── delayed_eval.py         # Delayed-label FeedbackStore, ECE, Brier score, entropy shift
│   ├── canary_gate.py          # Shadow/Canary telemetry tracker & automated SLO rollback
│   ├── quality_report.py       # 7 quality checks → QualityReport
│   └── prometheus_exporter.py  # HTTP server exporting all metrics as Prometheus text
├── airflow/dags/
│   ├── training_dag.py         # Weekly full training pipeline
│   ├── drift_check_dag.py      # 6-hourly drift + quality check
│   └── retrain_trigger_dag.py  # Polls drift Variable, triggers training w/ cooldown
├── alerting/
│   ├── notify.py               # Slack / PagerDuty / email / webhook dispatcher
│   └── grafana_alerts.json     # 11 rules (NOT mounted: provisioning this file crashes Grafana)
├── agent/                      # LangGraph agent: tools, graph, prompts, query_logger
├── experiments/                # measured experiments + MLflow helper (outputs in results/)
├── tests/
├── .streamlit/
│   └── config.toml             # Dark-mode theme for Streamlit control plane
├── streamlit_app.py            # Sleek 6-page Streamlit control plane (Overview, Predict, Live Demo, Logs, Grafana, Chat)
├── dockerfiles/
│   ├── Dockerfile.api          # Multi-stage FastAPI image
│   ├── Dockerfile.airflow      # Extends official Airflow image
│   └── Dockerfile.mlflow       # MLflow tracking server (own image: SQLAlchemy 2.x)
├── grafana/
│   ├── datasources.yaml        # Auto-provisioned Prometheus datasource
│   └── dashboards.json         # ML Monitoring dashboard (4 rows, 20+ panels)
├── prometheus/
│   └── prometheus.yml          # Scrape config: API, exporter, Airflow, node, cAdvisor
├── .github/workflows/
│   └── ci.yml                  # CI: ruff/black, mypy, pytest, image builds, GHCR push on main
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── init_db.sql                 # Postgres schema (7 tables in schema ml; api/logger.py also creates public.prediction_logs)
└── README.md
```

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness — returns model version |
| `GET` | `/ready` | Readiness — 503 if model not loaded |
| `POST` | `/predict` | Single prediction |
| `GET` | `/model/info` | Loaded model metadata |
| `GET` | `/metrics` | Prometheus scrape endpoint |
| `GET` | `/metrics/summary` | Human-readable metrics snapshot |
| `POST` | `/model/reload` | Hot-reload model without restart |
| `GET` | `/logs` | Time-windowed prediction log query |
| `POST` | `/feedback` | Submit delayed ground-truth label (`request_id`, `actual_label`) for online ECE/AUC tracking |
| `GET` | `/monitoring/calibration` | Delayed-label calibration report (`matched_count`, `ece`, `brier_score`, `roc_auc`, `calibration_degraded`) |
| `GET` | `/canary/status` | Live shadow/canary telemetry (`prod_p95_ms`, `cand_p95_ms`, `shadow_agreement_rate`, error rates) |
| `POST` | `/canary/evaluate` | Evaluate shadow/canary SLOs (`promote` / `hold` / `rollback`) with optional `auto_rollback=true` |
| `GET` | `/experiments/temporal` | Measured OpenML Elec2 temporal drift & canary benchmark JSON |
| `POST` | `/agent/query` | Natural-language agent, body `{"question": "...", "stream": false}` |

**Prediction request:**
```json
{
  "age": 34, "fnlwgt": 200000, "education_num": 13,
  "capital_gain": 0, "capital_loss": 0, "hours_per_week": 40,
  "workclass": "Private", "education": "Bachelors", "marital_status": "Never-married",
  "occupation": "Craft-repair", "relationship": "Not-in-family", "race": "White",
  "sex": "Male", "native_country": "United-States"
}
```

**Prediction response:**
```json
{
  "prediction": 1,
  "probability_class_0": 0.13,
  "probability_class_1": 0.87,
  "confidence": 0.87,
  "model_version": "v20260809_080617",
  "model_alias": "production",
  "latency_ms": 4.2,
  "features_used": ["age", "fnlwgt", "..."],
  "warnings": [],
  "request_id": "<uuid>"
}
```

---

## Drift Detection

Runs every 6 hours via `drift_check_dag`. Compares the last `DRIFT_WINDOW_HOURS` of live predictions against the training reference dataset.

| Feature type | Test | Threshold |
|---|---|---|
| Numerical | Kolmogorov-Smirnov | p < `KS_P_THRESHOLD` (0.05) |
| Categorical | Chi-square | p < `CHI2_P_THRESHOLD` (0.05) |
| Both | PSI | ≥ 0.1 warning / ≥ 0.2 critical |
| Predictions | Chi-square on class dist | p < 0.05 |

If drift or quality failure is detected, `retrain_trigger_dag` fires `ml_training_pipeline` after a `RETRAIN_COOLDOWN_HOURS` (12h) cooldown and a `RETRAIN_MAX_PER_DAY` (2) daily cap.

**Measured behaviour** (`experiments/results/`): the rule "any of 14 features has p<0.05" false-alarms on 44-62% of drift-free windows (200 windows per cell) because 14 tests run per window; Bonferroni lowers this to 6.5% at 1,000 samples. The cooldown and daily cap limit the cost of those false alarms.

---

## Grafana Alerts

| Alert | Severity | Condition |
|---|---|---|
| Critical Feature Drift | critical | `drift_critical_count > 0` for 5m |
| Feature Drift Warning | warning | `drift_warning_count > 0` for 15m |
| Prediction Distribution Drift | warning | `drift_prediction == 1` for 10m |
| Drift Report Stale | warning | report age > 12h |
| Data Quality Hard Failure | critical | `quality_hard_failures > 0` for 5m |
| High Feature Missing Rate | warning | missing % > 15% for 10m |
| Quality Report Stale | warning | report age > 12h |
| High API Error Rate | critical | error rate > 5% for 5m |
| High API Latency (p99) | warning | p99 > 2000ms for 5m |
| Low Prediction Confidence | warning | mean confidence < 0.55 for 15m |
| No Production Model | critical | model_loaded < 1 for 2m |

Routing: `critical` → Slack + PagerDuty. `warning` → Slack only.

---

## Temporal Drift, Delayed-Label Calibration & Canary Gate

Real production ML systems face non-stationary concept drift and delayed ground-truth labels (hours or days after inference). SentinelML models this end-to-end:

### 1. Chronological Benchmark (`data/temporal_ingest.py`, `experiments/temporal_benchmark.py`)
- **Dataset:** OpenML Electricity (`Elec2`, `data_id=151`), **45,312** half-hourly chronological records from the Australian NSW Electricity Market.
- **Zero-Leakage Chronological Splits:**
  - `elec2_train.parquet`: first **50%** (`22,656` rows)
  - `elec2_val.parquet`: next **15%** (`6,796` rows)
  - `elec2_stream.parquet`: final **35%** (`15,860` rows across market regime shifts)
- Evaluates **31 streaming windows** (`500` rows/window = `15,500` rows) with a simulated **2-window (`1,000`-row) label delay**.

### 2. Label-Free Early Warning & Delayed Calibration (`monitoring/delayed_eval.py`)
- **Before labels arrive:** `compute_uncertainty_shift()` tracks prediction confidence drops and Shannon entropy spikes (`compute_binary_entropy()`) against the reference distribution.
- **When delayed labels arrive (`POST /feedback`):** Thread-safe `FeedbackStore` joins `request_id` predictions with ground truth to compute **Expected Calibration Error (`compute_ece`)**, **Brier score**, **ROC-AUC**, **F1**, and average label delay, flagging `calibration_degraded` when `ECE > ECE_ALERT_THRESHOLD` (`0.08`).

### 3. Shadow / Canary Rollout & Automated Rollback (`monitoring/canary_gate.py`)
Every retrained candidate is validated against production SLOs via `CanaryTracker` and `evaluate_canary_health()` before promotion:
- **Latency SLO:** candidate p95 latency ≤ `1.5x` production p95 (`max_latency_ratio = 1.5`)
- **Error Rate SLO:** candidate error rate ≤ `2.0%` (`max_error_rate = 0.02`)
- **Shadow Agreement SLO:** candidate/production class agreement ≥ `80%` (`min_shadow_agreement = 0.80`)
- **Calibration SLO:** candidate ECE regression ≤ `+0.03` (`max_ece_regression = 0.03`)
- On violation, `rollback_canary()` removes `artifacts/canary_model.json` and records a `CANARY_ROLLBACK` entry in `artifacts/models/promotion_audit.log`.

---

## Streamlit Control Plane

`streamlit_app.py` provides a dark-mode 6-page operational UI:
1. **📈 Overview & Notes** — KPI strip, interactive Plotly Accuracy & ECE charts across all 31 chronological Elec2 windows (with Canary Rollback markers), Engineering Notes & Measured Metrics cards, and live `/monitoring/calibration` + `/canary/status` feeds.
2. **🎯 Predict** — Live 14-feature inference form with confidence gauge.
3. **🚦 Live Demo** — Configurable traffic burst generator for Prometheus/Grafana load testing.
4. **📋 Logs** — Filterable prediction log table.
5. **📊 Grafana** — Embedded Grafana dashboard view.
6. **🤖 Agent Chat** — Streaming SSE LangGraph agent for natural-language pipeline diagnostics.

Run locally alongside the API:
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
streamlit run streamlit_app.py --server.port 8501
```

---

## Measured results

All numbers come from `experiments/` (reproducible outputs in `experiments/results/`).

| Benchmark / Metric | Baseline / Before | SentinelML / After |
|---|---|---|
| **Elec2 Temporal Stream Accuracy** (`n=15,500`, 2-window label delay) | `0.6299` (Static) | **`0.7448`** (+11.5 pts Adaptive) |
| **Elec2 Temporal Stream ROC-AUC** | `0.8424` (Static) | **`0.8487`** (Adaptive) |
| **Elec2 Calibration Error (ECE)** under concept drift | `0.3005` (Static) | **`0.1552`** (-48.4% reduction) |
| **Elec2 Retrain & Canary Rollout Events** | — | **`29` retrains / `1` SLO rollback** |
| **UCI Adult Held-out Test** (`n=15,060`) | — | `86.67%` Acc `[86.10, 87.18]` / `0.9212` ROC-AUC `[0.9164, 0.9257]` |
| **Severe Synthetic Covariate Drift Recovery** | `86.67% -> 79.96%` | **`85.35%`** after auto-retraining |
| **Detector False-Alarm Rate** (`W=1,000`, 14 features) | `44.0%` (uncorrected) | **`6.5%`** (Bonferroni + PSI gate) |
| **Serving Load Test** (`1` uvicorn worker, `10` concurrent users) | — | `~48-52 req/s`, `298 ms` p95 (`2.5s` @ 100 users), `0%` errors |

---

## Testing & CI Verification

```bash
# Lint & Format
ruff check .
black --check .

# Type Check
mypy api/ data/ training/ monitoring/ alerting/ --ignore-missing-imports --no-strict-optional --explicit-package-bases

# Unit & Integration Tests
pytest tests/test_temporal_and_canary.py tests/test_drift_correction.py tests/test_smoke.py -v

# Re-run Elec2 Temporal Drift & Canary Benchmark
python -m data.temporal_ingest
python -m experiments.temporal_benchmark
```

## Development

### Local setup (no Docker)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env && source .env  # or use python-dotenv

# Run training pipeline
python -m training.train

# Start API
uvicorn api.main:app --reload --port 8000

# Run drift check manually
python -c "
from monitoring.drift_report import compute_drift_report
import pandas as pd
ref = pd.read_parquet('data/feature_store/train.parquet')
cur = pd.read_parquet('artifacts/live_window.parquet')
report = compute_drift_report(ref, cur)
print(report.summary)
"

# Emit metrics once
python -m monitoring.prometheus_exporter --once
```

### Rebuild a single service
```bash
docker compose build ml_api
docker compose up -d --no-deps ml_api
```

### Tail logs
```bash
docker compose logs -f ml_api
docker compose logs -f airflow_scheduler
```

### Rollback model
```bash
# From inside the ml_api container or directly:
python -c "
from training.register_model import rollback
rollback('20231201')
"
# Then hot-reload the API:
curl -X POST http://localhost:8000/model/reload
```

---

## Environment Variables

See [`.env.example`](.env.example) for the full annotated list. Key variables:

| Variable | Default | Description |
|---|---|---|
| `ENVIRONMENT` | `production` | Label attached to all metrics and alerts |
| `AUTO_PROMOTE` | `false` | Auto-promote model after training |
| `DRIFT_WINDOW_HOURS` | `6` | Live window size for drift check |
| `RETRAIN_COOLDOWN_HOURS` | `12` | Minimum hours between auto-retrains |
| `SLACK_WEBHOOK_URL` | — | Required for Slack alerts |
| `PAGERDUTY_ROUTING_KEY` | — | Required for PagerDuty escalation |
| `AIRFLOW_FERNET_KEY` | — | **Required** — generate before first start |

---

## License

MIT