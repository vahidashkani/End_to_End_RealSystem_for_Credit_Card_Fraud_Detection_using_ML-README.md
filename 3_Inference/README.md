# Credit Card Fraud Detection — Inference API

## Overview

This project exposes a trained Logistic Regression classifier through a REST API built with FastAPI and Uvicorn. It is the third stage of the credit card fraud detection workflow: dataset generation, baseline training, and inference.

The API loads a previously trained Scikit-learn pipeline once at startup. Numerical scaling, categorical encoding, and classification are performed automatically by the pipeline. No retraining or manual preprocessing is required for inference.

## Architecture

```mermaid
flowchart TD
    A[Synthetic transaction dataset] --> B[Logistic Regression training]
    B --> C[Saved sklearn pipeline]
    C --> D[FastAPI inference service]
    E[JSON transaction request] --> D
    D --> F[Input validation]
    F --> G[Scaling and encoding]
    G --> H[Fraud score and threshold]
    H --> I[JSON prediction response]
```

## Project structure

```text
CreditCardFraudDetection/
├── README.md
├── generate_dataset.py
├── train_baseline.py
├── inference_api.py
├── templates/
│   └── index.html                 # Optional custom web interface
├── data/
│   └── credit_card_transactions_latest.csv
└── outputs/
    ├── models/
    │   └── p3_01_baseline/
    │       ├── model_latest.pkl
    │       └── metadata_latest.json
    └── results/
        └── logistic_regression_*.json
```

## Installation

Use Python 3.10 or newer. From the project directory, create and activate a virtual environment (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn joblib fastapi uvicorn 'pydantic>=2'
```

Use the same Scikit-learn and dependency versions used to train the model. Only load trusted PKL artifacts, because deserialization can execute code.

## How to run

### 1. Generate the dataset (if needed)

```bash
python generate_dataset.py --output-dir ./data
```

### 2. Train the baseline model (if needed)

```bash
python train_baseline.py \
    --input-csv ./data/credit_card_transactions_latest.csv \
    --output-dir ./outputs \
    --test-size 0.2 \
    --seed 42
```

### 3. Start the inference API

```bash
python inference_api.py \
    --model-path ./outputs/models/p3_01_baseline/model_latest.pkl \
    --metadata-path ./outputs/models/p3_01_baseline/metadata_latest.json \
    --host 127.0.0.1 \
    --port 8000 \
    --threshold 0.5
```

With the default artifact paths, the shorter command is:

```bash
python inference_api.py --host 127.0.0.1
```

Keep the terminal running. Stop the server with `Ctrl+C`. Open [Swagger UI](http://localhost:8000/docs) to test requests interactively.

### Command-line arguments

| Argument | Default | Description |
|---|---|---|
| `--model-path` | `outputs/models/p3_01_baseline/model_latest.pkl` | Trained pipeline file |
| `--metadata-path` | `outputs/models/p3_01_baseline/metadata_latest.json` | Model metadata |
| `--template-path` | `templates/index.html` beside the script | Custom HTML interface |
| `--host` | `0.0.0.0` | Server bind address; use `127.0.0.1` locally |
| `--port` | `8000` | TCP port (1–65535) |
| `--threshold` | `0.5` | Classification threshold, strictly between 0 and 1 |

```bash
python inference_api.py --help
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Model availability and health |
| GET | `/ui` | Custom HTML interface (requires template) |
| GET | `/docs` | Interactive Swagger documentation |
| GET | `/openapi.json` | Machine-readable API specification |
| POST | `/inference` | Predict fraud for one transaction |

## Inputs

The service requires a trained `model_latest.pkl` file. The metadata JSON is optional in the updated implementation; missing metadata produces a warning. The CSV dataset is not required at inference time.

Each POST request must contain the following eight raw features as JSON. Do not include the training target `is_fraud` or manually scale or encode features.

| Field | Type | Constraints | Description |
|---|---|---|---|
| `transaction_amount` | float | > 0 | Transaction amount in USD |
| `transaction_hour` | integer | 0–23 | Hour of transaction |
| `days_since_last_txn` | integer | >= 0 | Days since last transaction |
| `avg_transaction_amount` | float | > 0 | Customer's average transaction amount |
| `merchant_category` | string | Allowed categories below | Merchant type |
| `card_present` | string | `yes` or `no` | Physical card presence |
| `international` | string | `yes` or `no` | International transaction indicator |
| `transaction_count_24h` | integer | >= 1 | Transaction count in the last 24 hours |

Allowed merchant categories: `grocery`, `gas_station`, `restaurant`, `retail`, `online_shopping`, `pharmacy`, `entertainment`, `utilities`, `travel`, `electronics`, `furniture`, `jewelry`.

### Example inference request

Run in a second terminal:

```bash
curl -X POST 'http://localhost:8000/inference' \
    -H 'Content-Type: application/json' \
    -d '{
        "transaction_amount": 2500,
        "transaction_hour": 2,
        "days_since_last_txn": 0,
        "avg_transaction_amount": 120,
        "merchant_category": "electronics",
        "card_present": "no",
        "international": "yes",
        "transaction_count_24h": 7
    }'
```

## Outputs

The inference endpoint returns one JSON prediction per request. It does not create new CSV files, model artifacts, or evaluation reports.

Illustrative response (not a measured prediction):

```json
{
  "prediction": "FRAUD",
  "probability": 0.963,
  "threshold": 0.5,
  "risk_score": "CRITICAL",
  "confidence": 0.926,
  "model_name": "p3_01_baseline",
  "message": "Potential fraud detected. Fraud score: 96.3%. Recommend further review."
}
```

| Field | Meaning |
|---|---|
| `prediction` | `FRAUD` or `LEGITIMATE` |
| `probability` | Model score for fraud class 1, between 0 and 1 |
| `threshold` | Decision threshold used |
| `risk_score` | LOW, MEDIUM, HIGH, or CRITICAL |
| `confidence` | Heuristic distance from the decision threshold |
| `model_name` | Baseline model identifier |
| `message` | Human-readable prediction summary |

### Decision logic

A transaction is classified as `FRAUD` when its fraud score is greater than or equal to the configured threshold; otherwise it is `LEGITIMATE`.

| Risk level | Fraud score p |
|---|---|
| LOW | 0 <= p < 0.30 |
| MEDIUM | 0.30 <= p < 0.60 |
| HIGH | 0.60 <= p < 0.90 |
| CRITICAL | 0.90 <= p <= 1 |

Risk bands are independent of the classification threshold. For example, a score of 0.55 is MEDIUM risk but classified as FRAUD at threshold 0.5.

The confidence field is calculated as `min(2 * abs(probability - threshold), 1.0)`. It is not calibrated statistical confidence. The balanced class weights used during training also mean that the fraud score should not be interpreted as a calibrated real-world fraud probability.

## Health check

```bash
curl http://localhost:8000/health
```

Example when the model is loaded:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "p3_01_baseline",
  "model_type": "Logistic Regression",
  "version": "1.0.0"
}
```

Metadata values may vary. The health endpoint returns HTTP 200 even when its body reports `unhealthy`; readiness checks should inspect `model_loaded` or use a dedicated readiness endpoint in production.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| Model not loaded / HTTP 503 | Train the model first and verify `--model-path` |
| HTTP 422 | Check required JSON fields, types, ranges and allowed categories |
| HTTP 500 during inference | Inspect server logs; verify model compatibility and feature schema |
| `/ui` returns HTTP 500 | Supply `templates/index.html` or use `/docs` instead |
| Address already in use | Select another port, such as `--port 8001` |
| Model deserialization fails | Match the training environment's library versions |



