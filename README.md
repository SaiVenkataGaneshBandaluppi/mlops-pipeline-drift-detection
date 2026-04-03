# DriftWatch — MLOps Pipeline with Data Drift Detection

<p align="center">
  <img src="assets/logo.svg" alt="DriftWatch logo" width="100" />
</p>

> End-to-end MLOps pipeline with real-time data drift detection, model serving API, and live monitoring dashboard.

![Demo GIF here]

---

## What it does

DriftWatch trains an XGBoost classifier on the UCI Adult Income dataset, serves predictions via a FastAPI REST API, and continuously monitors incoming data for distribution drift using Evidently AI. When drift is detected, the monitoring dashboard raises an alert automatically. Everything runs in Docker with a GitHub Actions CI pipeline.

---

## Features

- **XGBoost classifier** — trained on Adult Income data (predict income >50K), achieving ~87% accuracy
- **FastAPI serving** — single and batch prediction endpoints with full input validation
- **Evidently AI drift detection** — per-feature drift scores compared against the training baseline
- **Background monitoring** — APScheduler checks for drift every 30 minutes automatically
- **Live dashboard** — dark-theme Vanilla JS dashboard with real-time charts (auto-refresh 30s)
- **SQLite persistence** — predictions, drift reports, and training metrics all stored
- **Rate limiting** — slowapi enforces per-IP limits on all endpoints
- **Docker ready** — multi-stage Dockerfile with non-root user; docker-compose.yml included
- **GitHub Actions CI** — lint (flake8) + tests (pytest) on every push

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Model | XGBoost 2.0, scikit-learn 1.5.2 |
| API | FastAPI 0.135.2, Uvicorn |
| Drift detection | Evidently AI 0.4 |
| Scheduling | APScheduler 3.10 |
| Database | SQLite (via stdlib) |
| Rate limiting | slowapi |
| Dashboard | Vanilla JS, Chart.js 4 |
| Containerisation | Docker, docker-compose |
| CI/CD | GitHub Actions |

---

## Prerequisites

- Python 3.11+
- pip
- Docker + docker-compose (optional, for containerised run)

---

## Setup (local)

```bash
# 1. Clone
git clone https://github.com/SaiVenkataGaneshBandaluppi/mlops-pipeline-drift-detection.git
cd mlops-pipeline-drift-detection

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set environment variables
cp .env.example .env
# Edit .env as needed — defaults work for local development

# 5. Train the model (downloads dataset automatically)
python -m src.train

# 6. Start the API
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000/dashboard` to view the monitoring dashboard.

---

## Setup (Docker)

```bash
# Build and start
docker-compose up --build

# Run training inside container
docker exec mlops-api python -m src.train
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness and readiness check |
| `POST` | `/predict` | Single prediction |
| `POST` | `/predict/batch` | Batch predictions (up to 500) |
| `GET` | `/monitor/drift` | Latest drift report |
| `GET` | `/monitor/history` | Drift history (up to 100 records) |
| `GET` | `/monitor/metrics` | Latest training metrics |
| `GET` | `/monitor/summary` | Dashboard aggregated summary |
| `POST` | `/monitor/drift/run` | Manually trigger drift check |

### Example prediction request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States"
  }'
```

Response:
```json
{
  "prediction": 0,
  "probability": 0.2341,
  "label": "<=50K",
  "prediction_id": 1
}
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
mlops-pipeline-drift-detection/
├── src/
│   ├── train.py            # Training pipeline
│   ├── predict.py          # Inference engine
│   ├── drift_detector.py   # Evidently drift detection
│   ├── database.py         # SQLite operations
│   └── scheduler.py        # Background drift monitor
├── api/
│   ├── main.py             # FastAPI app + middleware
│   ├── schemas.py          # Pydantic request/response models
│   └── routes/
│       ├── health.py
│       ├── predict.py
│       └── monitor.py
├── dashboard/
│   ├── index.html          # Monitoring dashboard
│   └── static/
│       ├── app.js
│       ├── style.css
│       └── logo.svg
├── tests/
│   ├── test_predict.py
│   ├── test_drift.py
│   └── test_api.py
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## License

MIT — see [LICENSE](LICENSE).
