# Credit Card Fraud Detection

**An end-to-end machine learning project for synthetic transaction generation, fraud classification, feature engineering, and real-time model serving.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

## Overview

This repository demonstrates a modular machine learning workflow for detecting potentially fraudulent credit card transactions. It generates synthetic transaction data, trains a Logistic Regression baseline, evaluates technical and business performance, serves predictions through a REST API, and constructs an additional behavioral feature for future model development.

The project uses a scikit-learn Pipeline to package preprocessing and classification together, ensuring that the same fitted transformations are used during training and inference.

## Project architecture

```mermaid
flowchart TD
    A[1. Synthetic data generation] --> B[Raw transaction CSV]
    B --> C[2. Stratified train/test split]
    C --> D[Training set]
    C --> E[Test set]
    D --> F[Scaling and one-hot encoding]
    F --> G[Logistic Regression]
    G --> H[Saved sklearn pipeline]
    G --> I[Technical and business evaluation]
    E --> I
    H --> J[3. FastAPI inference service]
    K[Incoming transaction JSON] --> J
    J --> L[Prediction and risk score JSON]
    B --> M[4. Feature engineering]
    M --> N[Enhanced CSV with amount_ratio]
```

Feature engineering is a separate branch from the raw dataset. The existing baseline model and API use eight original features; the enhanced dataset is intended for subsequent training experiments.

## Repository structure

```text
.
├── 1_Generate_data/          # Synthetic dataset generation
├── 2_train_model/            # Baseline model training and evaluation
├── 3_Inference/              # FastAPI inference service
├── 4_feature_engineering/    # Additional feature generation
├── LICENSE
└── README.md
```

| Module | Purpose |
| --- | --- |
| [1_Generate_data](./1_Generate_data) | Generate reproducible synthetic transaction records |
| [2_train_model](./2_train_model) | Train, evaluate and serialize the baseline pipeline |
| [3_Inference](./3_Inference) | Load the trained model and serve transaction predictions |
| [4_feature_engineering](./4_feature_engineering) | Generate an enhanced dataset with relative spending information |

See the documentation in each module for implementation-specific details.

## Technology stack

| Technology | Role |
| --- | --- |
| Python | Core implementation |
| NumPy | Synthetic data generation and numerical operations |
| pandas | CSV processing and feature transformations |
| scikit-learn | Preprocessing, classification and evaluation |
| joblib | Model serialization and loading |
| FastAPI | REST inference endpoints |
| Pydantic | Request and response validation |
| Uvicorn | ASGI application server |
| Swagger UI | Interactive API testing |

## Installation

Clone or download this repository using the GitHub **Code** menu, then open a terminal in the repository root. Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn joblib fastapi uvicorn "pydantic>=2"
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead.

Use the same scikit-learn version for training and inference. For reproducibility, record the installed package versions with `python -m pip freeze > requirements.txt`.

## Quick start

Run the following commands from the repository root. They assume the script filenames used in the standalone implementations documented for this project. If your uploaded filenames differ, substitute the actual filenames in the corresponding folders. Generated datasets and models are stored in shared root-level `data/` and `outputs/` directories.

### 1. Generate synthetic data

```bash
python 1_Generate_data/generate_dataset.py \
    --output-dir ./data
```

Expected outputs:

- `data/credit_card_transactions_latest.csv`
- `data/credit_card_transactions_<timestamp>.csv`

The default generator creates 10,000 transactions, initially comprising 9,800 legitimate and 200 fraudulent examples. Noise injection flips 1% of labels, so the final fraud prevalence differs from the initial 2%. The default random seed is 42.

### 2. Train the baseline model

```bash
python 2_train_model/train_baseline.py \
    --input-csv ./data/credit_card_transactions_latest.csv \
    --output-dir ./outputs \
    --test-size 0.2 \
    --seed 42
```

Expected outputs:

```text
outputs/
├── models/p3_01_baseline/
│   ├── model_latest.pkl
│   └── metadata_latest.json
└── results/
    └── logistic_regression_p3_01_baseline_<timestamp>.json
```

### 3. Start the inference API

```bash
python 3_Inference/inference_api.py \
    --model-path ./outputs/models/p3_01_baseline/model_latest.pkl \
    --metadata-path ./outputs/models/p3_01_baseline/metadata_latest.json \
    --host 127.0.0.1 \
    --port 8000 \
    --threshold 0.5
```

Keep the server running and open [Swagger UI](http://127.0.0.1:8000/docs) in your browser. Stop the server with `Ctrl+C`.

### 4. Generate engineered features

In another terminal with the environment activated, or after stopping the API:

```bash
python 4_feature_engineering/feature_engineering.py \
    --input-csv ./data/credit_card_transactions_latest.csv \
    --output-csv ./data/credit_card_transactions_fe1_amount_ratio.csv
```

The feature engineering module requires its accompanying `utils/feature_engineering_utils.py` file inside `4_feature_engineering/`. It can run independently of model training and inference once the raw CSV exists.

Each standalone script supports `--help` for its command-line options.

## Dataset and input features

The synthetic dataset contains eight predictors and one binary target. It simulates transaction amounts, spending patterns, merchant categories and transaction frequency without requiring real customer records.

| Column | Type | Description |
| --- | --- | --- |
| `transaction_amount` | Numeric | Current transaction amount |
| `transaction_hour` | Integer | Hour of day, 0–23 |
| `days_since_last_txn` | Integer | Days since the previous transaction |
| `avg_transaction_amount` | Numeric | Simulated typical transaction amount |
| `merchant_category` | Categorical | Merchant type |
| `card_present` | Categorical | Whether the card was physically present (`yes`/`no`) |
| `international` | Categorical | International transaction indicator (`yes`/`no`) |
| `transaction_count_24h` | Integer | Number of transactions in the last 24 hours |
| `is_fraud` | Binary target | 0 = legitimate; 1 = fraud |

## Baseline model

The baseline uses **Logistic Regression**, a supervised binary classification algorithm. It estimates a fraud score using a sigmoid transformation of a linear combination of preprocessed features.

$$P(y=1\mid x)=\frac{1}{1+e^{-(w^Tx+b)}}$$

| Component | Configuration |
| --- | --- |
| Numerical preprocessing | StandardScaler |
| Categorical preprocessing | OneHotEncoder |
| Classifier | Logistic Regression |
| Regularization | L2, C = 1.0 |
| Class weighting | Balanced |
| Default split | 80% training / 20% testing, stratified |
| Default random seed | 42 |
| Default inference threshold | 0.5 |

Preprocessing is fitted on the training set only. The saved pipeline accepts raw features and applies the fitted transformations automatically. Balanced class weights help address class imbalance, but the resulting probability scores are not necessarily calibrated.

### Evaluation

The training stage reports classification metrics and illustrative business impact. Precision measures how many flagged transactions are fraudulent; recall measures how many actual frauds are detected. F1 summarizes their trade-off. Accuracy alone is insufficient for an imbalanced dataset. ROC-AUC and precision-recall metrics are useful for assessing discrimination.

The business evaluation uses configurable assumptions:

```text
Net benefit = TP × benefit_per_TP − FP × cost_per_FP − FN × cost_per_FN
```

These values are simulated economic assumptions, not measured financial savings. Consult the generated results JSON for actual run metrics; no benchmark results are claimed in this README.

## Inference API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | API information |
| GET | `/health` | Model availability and health |
| GET | `/docs` | Interactive Swagger documentation |
| GET | `/ui` | Custom HTML interface |
| POST | `/inference` | Predict fraud for a single transaction |

The custom `/ui` endpoint requires `templates/index.html` beside the inference script. Swagger works without that template.

### Example input

```bash
curl -X POST http://127.0.0.1:8000/inference \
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

### Example output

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

This response is illustrative; actual scores depend on the trained model. The confidence field is a heuristic distance from the decision threshold, not a calibrated confidence estimate.

| Risk level | Fraud score |
| --- | --- |
| LOW | 0 to below 0.30 |
| MEDIUM | 0.30 to below 0.60 |
| HIGH | 0.60 to below 0.90 |
| CRITICAL | 0.90 to 1.00 |

Check the model status using `curl http://127.0.0.1:8000/health`. A missing model causes inference requests to return HTTP 503; invalid request data generally returns HTTP 422.

## Feature engineering

The fourth module introduces `amount_ratio`, a numerical feature describing the current transaction relative to typical spending.

$$\text{amount ratio}=\frac{\text{transaction amount}}{\text{average transaction amount}}$$

| Current amount | Average amount | Amount ratio |
| ---: | ---: | ---: |
| 50 | 100 | 0.50 |
| 100 | 100 | 1.00 |
| 1500 | 120 | 12.50 |

The implementation replaces zero denominators with 1 to avoid division by zero. It preserves the original rows and labels and appends the new column. For the default 10,000-row dataset, the shape changes from 10,000 × 9 to 10,000 × 10 (nine predictors plus the target).

A high ratio can indicate unusual spending, but does not establish fraud. The feature-enhanced dataset is not automatically used by the existing baseline API.

## Inputs and outputs at a glance

| Stage | Input | Output |
| --- | --- | --- |
| Data generation | Random seed and simulation rules | Raw transaction CSV files |
| Training | Raw CSV with labels | Serialized pipeline, metadata and metrics JSON |
| Inference | Trained pipeline and transaction JSON | Prediction, fraud score, risk and confidence JSON |
| Feature engineering | Raw CSV | Enhanced CSV with `amount_ratio` |

## Reproducibility and limitations

- Use consistent package versions and random seeds.
- Keep test data separate from model fitting and threshold selection.
- For real-world data, calculate historical spending features using only information available before each transaction.
- Synthetic records do not establish real-world model effectiveness or represent verified customer histories.
- Only load trusted serialized model files. The local API is a demonstration and does not include production authentication, HTTPS or monitoring.

## Future development

Potential extensions include training a feature-enhanced classifier, comparing tree-based models, cross-validation, probability calibration, business-aware threshold optimization, experiment tracking with MLflow, Docker packaging and deployment monitoring. These are proposed extensions, not claims of implemented functionality.

## License

Distributed under the [Apache License 2.0](./LICENSE).

