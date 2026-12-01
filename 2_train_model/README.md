A reproducible binary classification baseline for synthetic credit card transactions. The saved scikit-learn pipeline combines preprocessing and classification, allowing inference directly from raw transaction features.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn joblib
```

## Run the project

Place `generate_dataset.py` (the dataset generation stage) and `train_baseline.py` in the project root.

```bash
python generate_dataset.py --output-dir ./data
python train_baseline.py --input-csv ./data/credit_card_transactions_latest.csv --output-dir ./outputs --test-size 0.2 --seed 42
```

Use `python train_baseline.py --help` to see all arguments.

| Argument | Default | Purpose |
|---|---|---|
| `--input-csv` | Required | Input transaction CSV |
| `--output-dir` | `outputs` | Root for model and results |
| `--test-size` | 0.2 | Held-out test fraction |
| `--seed` | 42 | Random seed |
| `--tp-benefit` | 100 | Illustrative benefit per detected fraud |
| `--fp-cost` | 10 | Illustrative cost per false alarm |
| `--fn-cost` | 100 | Illustrative cost per missed fraud |

## Dataset

The generator creates 10,000 synthetic transactions with approximately 3% positive labels after noise injection. The target `is_fraud` is binary (0 legitimate, 1 fraud).

Numerical features: `transaction_amount`, `transaction_hour`, `days_since_last_txn`, `avg_transaction_amount`, `transaction_count_24h`.

Categorical features: `merchant_category`, `card_present`, `international`.

## Methodology

1. Validate the input schema and binary labels.
2. Perform a stratified train/test split (80/20 by default).
3. Fit StandardScaler on numerical columns and OneHotEncoder on categorical columns using training data only. Unknown categories are ignored during inference.
4. Fit Logistic Regression with balanced class weights, L2 regularization (default), C=1, LBFGS solver, and 5,000 maximum iterations.
5. Evaluate on the held-out test set using the default decision threshold of 0.5.
6. Serialize the entire fitted pipeline and export metadata and metrics.

## Evaluation

Reports accuracy, precision, recall, F1, ROC-AUC, average precision, false positive rate and confusion matrix (rows actual, columns predicted, label order 0 then 1).

The illustrative business score is `TP × tp_benefit − FP × fp_cost − FN × fn_cost`. These configurable amounts are assumptions, not measured financial savings or necessarily equivalent to the original utility implementation.

## Outputs

```text
outputs/
├── models/p3_01_baseline/
│   ├── model_latest.pkl
│   └── metadata_latest.json
└── results/
    └── logistic_regression_p3_01_baseline_<UTC timestamp>.json
```

Latest model and metadata are overwritten on each run; timestamped evaluation files are retained.

## Inference

```python
import joblib
import pandas as pd

model = joblib.load('outputs/models/p3_01_baseline/model_latest.pkl')
data = pd.read_csv('data/credit_card_transactions_latest.csv')
X = data.drop(columns=['is_fraud'])
labels = model.predict(X)
scores = model.predict_proba(X)[:, 1]
```


