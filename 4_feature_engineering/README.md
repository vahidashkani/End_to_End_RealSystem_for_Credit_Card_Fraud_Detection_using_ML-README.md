Stage 4 of the fraud detection project extends the synthetic transaction dataset with a behavioral predictor, `amount_ratio`. The goal is to capture spending relative to a customer's usual transaction amount and evaluate whether this improves classification over the original eight-feature Logistic Regression baseline.

This stage transforms data only; it does not train a model or make fraud predictions.

## Feature definition

```text
amount_ratio = transaction_amount / avg_transaction_amount
```

| Transaction amount | Average amount | Amount ratio |
|---:|---:|---:|
| 50 | 100 | 0.5 |
| 100 | 100 | 1.0 |
| 250 | 100 | 2.5 |
| 1500 | 120 | 12.5 |

A ratio above 1 indicates spending above the recorded average. A high ratio may be informative but does not establish fraud. To preserve the original implementation, zero denominators are replaced with 1 before division. Missing values are not imputed.

## Project structure

```text
CreditCardFraudDetection/
├── generate_dataset.py
├── train_baseline.py
├── inference_api.py
├── feature_engineering.py
├── utils/
│   ├── __init__.py
│   └── feature_engineering_utils.py
└── data/
    ├── credit_card_transactions_latest.csv
    └── credit_card_transactions_fe1_amount_ratio.csv
```

`feature_engineering.py` manages command-line arguments, CSV loading, transformation and reporting. `utils/feature_engineering_utils.py` implements the reusable transformation and optional CSV export.

## Installation

Use Python 3.10 or newer (the utility uses union type annotations). From the project root, create an environment if you do not already have one:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. NumPy is required by the preceding dataset generation stage; the feature engineering scripts directly require only pandas and the Python standard library.

Ensure both feature engineering files are saved in the locations shown above. On macOS/Linux, an empty package initializer can be created with:

```bash
mkdir -p utils
touch utils/__init__.py
```

## How to run

### 1. Generate the input dataset (if needed)

```bash
python generate_dataset.py --output-dir ./data
```

Skip this step if the original CSV already exists.

### 2. Apply feature engineering

```bash
python feature_engineering.py \
    --input-csv ./data/credit_card_transactions_latest.csv \
    --output-csv ./data/credit_card_transactions_fe1_amount_ratio.csv
```

The same default paths are used when running:

```bash
python feature_engineering.py
```

To inspect the available arguments:

```bash
python feature_engineering.py --help
```

| Argument | Default | Description |
|---|---|---|
| `--input-csv` | `data/credit_card_transactions_latest.csv` | Source transaction CSV |
| `--output-csv` | `data/credit_card_transactions_fe1_amount_ratio.csv` | Destination CSV |

Relative paths are resolved from the current working directory. Absolute paths are also supported. The output directory is created automatically. An existing output file is overwritten; use a distinct output path to preserve the original dataset.

## Input and output

**Input:** `data/credit_card_transactions_latest.csv`

**Output:** `data/credit_card_transactions_fe1_amount_ratio.csv`

| Property | Input | Output |
|---|---:|---:|
| Transactions (default generated dataset) | 10,000 | 10,000 |
| Numerical predictors | 5 | 6 |
| Categorical predictors | 3 | 3 |
| Total predictors | 8 | 9 |
| Target columns | 1 | 1 |
| Total columns | 9 | 10 |

The transformation preserves the row count, row order, original columns and target labels. It appends `amount_ratio` for the original dataset and exports the CSV without a DataFrame index. If the input already contains `amount_ratio`, it is recalculated rather than duplicated.

### Dataset schema

| Column | Type | Description |
|---|---|---|
| `transaction_amount` | Numeric | Current transaction amount |
| `transaction_hour` | Integer | Hour of day (0–23) |
| `days_since_last_txn` | Integer | Days since previous transaction |
| `avg_transaction_amount` | Numeric | Recorded average transaction amount |
| `merchant_category` | Categorical | Merchant type |
| `card_present` | Categorical | Whether the card was present (yes/no) |
| `international` | Categorical | International transaction (yes/no) |
| `transaction_count_24h` | Integer | Transaction count in the last 24 hours |
| `is_fraud` | Binary target | 0 = legitimate; 1 = fraud |
| `amount_ratio` | Numeric | New relative-spending predictor (output only) |

The utility requires the two monetary columns; the other columns are preserved if present. The expected schema above corresponds to the preceding dataset generation stage.

## Processing workflow

```mermaid
flowchart TD
    A[Original CSV: 8 predictors + target] --> B[Load transaction data]
    B --> C[Copy DataFrame and check required columns]
    C --> D[Replace zero denominators with 1]
    D --> E[Calculate amount_ratio]
    E --> F[Save enhanced CSV: 9 predictors + target]
    F --> G[Print feature preview and summary]
```

The console reports source and destination paths, transaction counts, column counts, newly added features and a preview of the monetary columns and ratio.

## Verify the output

```python
import pandas as pd
import numpy as np

raw = pd.read_csv('data/credit_card_transactions_latest.csv')
enhanced = pd.read_csv('data/credit_card_transactions_fe1_amount_ratio.csv')

assert len(raw) == len(enhanced)
pd.testing.assert_frame_equal(raw, enhanced[raw.columns])
expected = raw['transaction_amount'] / raw['avg_transaction_amount'].replace(0, 1)
np.testing.assert_allclose(enhanced['amount_ratio'], expected, equal_nan=True)
print(enhanced.shape)
print(enhanced[['transaction_amount', 'avg_transaction_amount', 'amount_ratio']].head())
```

For the default generated dataset, the expected output shape is `(10000, 10)`.

## Reuse the transformation

```python
import pandas as pd
from utils.feature_engineering_utils import apply_feature_engineering

transactions = pd.read_csv('data/credit_card_transactions_latest.csv')
enhanced = apply_feature_engineering(transaction_data=transactions)
```

Omit `save_path` to return the transformed DataFrame without writing a file. Supply `save_path='data/enhanced.csv'` to export it. The source DataFrame is not modified. The updated utility uses `transaction_data` and `save_path`; callers using the old `df` or `output_filepath` keyword arguments must be updated.

## Next stage: model comparison

Train a feature-enhanced classifier using all nine predictors and compare it against the original eight-feature baseline. Update the training feature selection to include `amount_ratio` as a numerical predictor; simply passing the enhanced CSV to a script with a fixed eight-feature schema may not use the new feature. Keep the same train/test partition, seed and evaluation protocol for a fair comparison. Compare precision, recall, F1, ROC-AUC, average precision and business metrics. Use validation data for model or threshold selection and reserve the test set for final evaluation.

For deployment, apply the same transformation to incoming transactions before prediction, preferably inside the saved preprocessing pipeline. The existing eight-feature inference API does not automatically support a nine-feature model.

 expected dimensions and examples in this README describe the supplied scripts; they are not measured results from an executed dataset.

