<p align="center">
  <h1 align="center">💧 WaterRich</h1>
  <p align="center">
    Real-time water quality anomaly detection powered by machine learning
  </p>
  <p align="center">
    <a href="https://github.com/rgotzmann/water-quality-monitor/actions"><img src="https://github.com/rgotzmann/water-quality-monitor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/coverage-76%25-yellow" alt="Coverage 76%">
    <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
    <img src="https://img.shields.io/badge/models-Isolation%20Forest%20%7C%20LOF-purple" alt="Models">
  </p>
</p>
=======
# WaterRich — Real-Time Water Quality Monitor


**Live API:** https://water-quality-monitor-swmo.onrender.com  
**Repo:** https://github.com/rgotzmann/water-quality-monitor

---

**WaterRich** processes **23,000+ water quality readings from 207 USGS monitoring sites** in real time, flagging anomalies with **<2 ms latency** and triggering alerts before contamination events escalate. It replaces infrequent manual sampling with continuous, ML-driven monitoring — and includes a **natural language query interface** powered by Amazon Bedrock RAG so non-technical users can explore water quality data conversationally.

> **Live API:** [waterrich.onrender.com/docs](https://waterrich.onrender.com/docs)

---

## Architecture

```mermaid
flowchart LR
    subgraph Data Sources
        USGS[("🌊 USGS\nWater Quality Portal")]
        Sensors[("📡 IoT Sensors")]
    end

    subgraph Ingestion
        KP["Kafka Producer"]
        KT[("Kafka Topic\n(water-raw)")]
        SI["Stream Ingestor\n• Validation (Pandera)\n• Parquet snapshots"]
    end

    subgraph ML Pipeline
        IF["🟢 Isolation Forest\n(Primary — Group A)"]
        LOF["🔵 Local Outlier Factor\n(Challenger — Group B)"]
        AB["A/B Router\n(sensor_id hash)"]
    end

    subgraph Serving
        API["FastAPI Service\n• /predict  • /metrics\n• /switch   • /alerts"]
        RAG["Amazon Bedrock RAG\n• Natural language queries\n• Claude API"]
    end

    subgraph Ops
        Alerts[("🚨 Alert Topic")]
        Dash["Dashboard"]
        Drift["Drift Monitor\n(PSI)"]
        CI["GitHub Actions CI/CD\n• Daily retrain @ 02:00 UTC\n• Docker → GHCR → Render"]
    end

    USGS --> KP
    Sensors --> KP
    KP --> KT --> SI
    SI --> AB
    AB --> IF
    AB --> LOF
    IF --> API
    LOF --> API
    API --> Alerts --> Dash
    API --> RAG
    SI --> Drift
    Drift -.->|retrain trigger| CI
    CI -.->|deploy| API
```

| Parameter | Healthy Range | Why It Matters |
|---|---|---|
| **pH** | 6.5 – 8.5 | Aquatic life survival, corrosion control |
| **Dissolved Oxygen** | > 5 mg/L | Fish and ecosystem health |
| **Turbidity** | < 4 NTU | Sediment runoff, treatment effectiveness |
| **Temperature** | Species-dependent | Thermal pollution detection |
| **Conductivity** | 150 – 500 µS/cm | Salinity and industrial discharge |

## ML Models & A/B Testing

Two unsupervised anomaly detectors are trained on historical USGS readings with a chronological train/test split. Traffic is routed by a deterministic hash of `sensor_id`:
=======
Due to lack of labeling, two unsupervised anomaly detection models are trained on historical USGS readings using a chronological split (no temporal leakage):

| Model | A/B Group | ROC-AUC | PR-AUC | p50 Latency |
|---|---|---|---|---|
| **Isolation Forest** ✅ | A (Primary) | 0.7242 | 0.3685 | 1.36 ms |
| Local Outlier Factor | B (Challenger) | 0.4735 | 0.1430 | 1.52 ms |

Isolation Forest is the deployed primary model. LOF serves as the challenger — it compares data points against their local neighborhoods, which may better suit waterways with varying baselines. A/B results are written to a Kafka topic and analyzed offline.
=======
Isolation Forest is the deployed model. It randomly partitions the feature space and counts how many splits are necessary to isolate a point. Feature value anomalies are isolated relatively quickly because they are "isolated" from the dense cluster of the most frequent ("normal") values. It is a common model for tabular anomaly detection. 

Local Outlier Factor (LOF) is the A/B challenger because of the type of anomaly it detects. Isolation Forest uses global density but LOF compares each point to its local neighborhood which identifies local rather than global outliers. Sensor readings in geographically distinct waterways often have different baselines, which positions this model as an effective check of local density comparison.    

A/B traffic is split deterministically by `sensor_id` hash. Results are written to `WaterRich.reco_responses` and analysed via `scripts/ab_analysis.py`.

```python
# Model configuration
MODEL_CONFIG = {
    "isolation_forest": {
        "contamination": 0.05,
        "n_estimators": 200,
        "random_state": 42,
    },
    "local_outlier_factor": {
        "contamination": 0.05,
        "n_neighbors": 20,
        "novelty": True,
    },
}
```

## Natural Language Query Interface (RAG)

Non-technical stakeholders can explore water quality data using plain English questions:

```
> "What was the average dissolved oxygen in Palm Beach County last month?"
> "Show me sites with pH anomalies in the past 7 days"
> "Which sensors triggered the most alerts this quarter?"
```

Built with **Amazon Bedrock** and the **Claude API**, the RAG pipeline:
- Indexes water quality readings and anomaly reports into a vector store
- Retrieves relevant context based on the user's question
- Generates accurate, cited answers grounded in actual sensor data

This bridges the gap between raw ML outputs and actionable insights for water utility operators, environmental researchers, and policymakers.

## API Endpoints

| Endpoint | Method | Description | Latency Target |
|---|---|---|---|
| `/` | GET | Service info and version | < 50 ms |
| `/health` | GET | Liveness + dependency checks | < 100 ms |
| `/predict` | POST | Run anomaly detection on sensor readings | < 10 ms |
| `/metrics` | GET | Prometheus-compatible model metrics | < 50 ms |
| `/switch` | POST | Hot-swap active model (zero downtime) | < 100 ms |
| `/alerts/active` | GET | Currently active anomaly alerts | < 50 ms |

<details>
<summary><strong>Example request & response</strong></summary>

```bash
curl -X POST https://waterrich.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sensor_id": "USGS-08447410",
    "ph": 7.2,
    "dissolved_oxygen": 4.1,
    "turbidity": 12.5,
    "temperature": 28.3,
    "conductivity": 620
  }'
```

Response includes provenance fields: model version, A/B group assignment, and container digest for full reproducibility.
</details>

## Project Structure

```
water-quality-monitor/
├── src/
│   ├── ingest/          # Kafka consumers, Pandera validation
│   ├── transform/       # Feature engineering, normalization
│   ├── train/           # Model training & registry
│   ├── drift/           # PSI-based distribution monitoring
│   └── online_eval/     # A/B analysis, model comparison
├── tests/               # 27 unit tests, 76% coverage
│   ├── test_ingest.py
│   ├── test_train.py    # 98% coverage
│   ├── test_drift.py    # 75% coverage
│   ├── test_eval.py     # 82% coverage
│   └── test_transform.py # 61% coverage
├── scripts/
│   ├── probe.py         # Manual data inspection
│   ├── retrain.py       # On-demand retraining
│   ├── ab_analysis.py   # A/B test evaluation
│   └── availability.py  # Uptime monitoring
├── models/              # Versioned model artifacts
├── .github/workflows/   # CI/CD pipeline
├── api.py               # FastAPI application
├── pipeline.py          # End-to-end pipeline runner
├── events.py            # Kafka event generator
├── Dockerfile           # Multi-stage production build
├── runbook.md           # Operational playbook
└── requirements.txt
```

## Getting Started

### Prerequisites
- Python 3.11+
- Docker & Docker Compose (for Kafka)

### Setup

```bash
# 1. Clone and create environment
git clone https://github.com/rgotzmann/water-quality-monitor.git
cd water-quality-monitor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Start Kafka (KRaft mode, no Zookeeper)
docker compose up -d

# 3. Create topics
for topic in water-raw water-validated water-anomalies water-alerts water-ab; do
  docker exec kafka kafka-topics.sh --create --topic $topic --bootstrap-server localhost:9092
done

# 4. Download training data (Palm Beach County, FL)
python scripts/download_usgs.py

# 5. Train models
python -m src.train.train

# 6. Run the pipeline (separate terminals)
python pipeline.py          # Ingestor
python events.py            # Event generator
python scripts/alerts.py    # Alert consumer

# 7. Start the API
uvicorn api:app --reload    # → http://localhost:8000/docs
```

### Configuration

Copy `.env.example` to `.env` and adjust:

| Variable | Default | Description |
|---|---|---|
| `KAFKA_BROKER` | `localhost:9092` | Kafka bootstrap server |
| `ACTIVE_MODEL` | `isolation_forest` | Primary model for predictions |
| `ALERT_THRESHOLD` | `0.05` | Anomaly score threshold |
| `CONTAMINATION` | `0.05` | Training contamination rate |
| `DATA_PATH` | `data/usgs/` | Training data directory |

## CI/CD Pipeline

On every push to `main`, GitHub Actions runs:

1. **Lint** — Ruff + type checking
2. **Test** — pytest with 70% coverage gate
3. **Build** — Multi-stage Docker image → GitHub Container Registry
4. **Deploy** — Automated deploy to Render

Additionally, a **daily retraining job** runs at 02:00 UTC, training on the latest USGS data and committing new model versions to the registry.

Models can also be hot-swapped in production via the `/switch` endpoint — zero downtime.

## Testing

```bash
pytest --cov=src --cov-report=term-missing
```

| Module | Coverage |
|---|---|
| `src/train` | 98% |
| `src/online_eval` | 82% |
| `src/drift` | 75% |
| `src/transform` | 61% |
| **Total** | **76%** |

## Data Sources

| Source | Records | Sites |
|---|---|---|
| [USGS Water Quality Portal](https://www.waterqualitydata.us/) | 23,222 | 207 |
| [EPA Water Quality Portal](https://www.epa.gov/waterdata) | Supplementary | — |
| [OpenAQ](https://openaq.org/) | Supplementary | — |

## Monitoring & Operations

- **Live metrics** at `/metrics` (Prometheus-compatible)
- **Drift detection** via Population Stability Index (PSI) on feature distributions
- **Availability monitoring** via `scripts/availability.py`
- **Operational runbook** in `runbook.md` covering alert rules, escalation, and rollback procedures

## Tech Stack

| Category | Tools |
|---|---|
| **Streaming** | Apache Kafka (KRaft mode) |
| **ML** | scikit-learn (Isolation Forest, LOF) |
| **Validation** | Pandera |
| **API** | FastAPI + Uvicorn |
| **RAG** | Amazon Bedrock, Claude API |
| **Infrastructure** | Docker (multi-stage), GitHub Actions, Render |
| **Data** | USGS Water Quality Portal, Python 3.11 |

## License

[MIT](LICENSE)

---

<p align="center">
  Built by <a href="https://linkedin.com/in/romina-gotzmann">Romina Gotzmann</a>
</p>
