The dataset includes class imbalance, overlapping feature distributions, and artificial noise to create a more challenging classification problem. No real customer or credit card information is used.

## 1. Dataset characteristics

| Characteristic | Value |
|---|---|
| Total transactions | 10,000 |
| Initial legitimate transactions | 9,800 |
| Initial fraudulent transactions | 200 |
| Initial fraud rate | 2% |
| Expected fraud rate after label noise | 2.96% |
| Input features | 8 |
| Target column | `is_fraud` |
| Transaction amount noise | 5% standard deviation (multiplicative Gaussian noise) |
| Label noise | 1% (100 randomly flipped labels) |
| Random seed | 42 |
| Output format | CSV |

The final class counts are calculated by the script after noise injection. The expected fraud rate is not a guaranteed exact value.

## 2. Requirements

- Python 3.8 or later (with compatible dependency versions)
- NumPy
- pandas

The script also uses the Python standard library modules `argparse`, `os`, and `datetime`, which do not require separate installation.

### Install dependencies

```bash
python3 -m pip install numpy pandas
```

Optionally, create an isolated environment first (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas
```

## 3. Project structure

```text
FraudDetection/
├── README.md
├── generate_dataset.py
└── data/                         # Automatically generated
    ├── credit_card_transactions_YYYYMMDD_HHMMSS.csv
    └── credit_card_transactions_latest.csv
```

## 4. How to run

Save the dataset generation script as `generate_dataset.py` and navigate to the project directory:

```bash
cd /path/to/FraudDetection
```

### Run with a custom output directory

```bash
python3 generate_dataset.py \
    --output-dir ./data
```

### Run with an absolute output path

macOS example:

```bash
python3 generate_dataset.py \
    --output-dir ~/Desktop/FraudDetection/data
```

Linux example:

```bash
python3 generate_dataset.py \
    --output-dir /home/vahid/FraudDetection/data
```

Replace these example paths with your preferred location. The output directory is created automatically if it does not exist.

### Run with the default output directory

```bash
python3 generate_dataset.py
```

The default output directory is `./data`, relative to the current working directory.

### Command-line arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--output-dir` | String | `./data` | Directory in which both CSV files are saved |
| `--help` | Flag | — | Display command-line usage |

```bash
python3 generate_dataset.py --help
```

## 5. Dataset generation pipeline

1. Generate 9,800 legitimate transactions.
2. Generate 200 fraudulent transactions.
3. Combine and randomly shuffle both classes.
4. Inject transaction amount noise, hour perturbations, and label noise.
5. Round monetary features to two decimal places.
6. Calculate and display dataset statistics.
7. Save timestamped and latest CSV files.

### Legitimate transaction patterns

- 85% of transactions are sampled from a lower-value gamma distribution and 15% from a higher-value gamma distribution.
- Transactions are more common during daytime and evening hours.
- Grocery stores, restaurants, gas stations, and retail are common merchant categories.
- Card-present transactions are more frequent (70%).
- International transactions are less frequent (8%).
- Daily transaction counts range from 1 to 5.

### Fraudulent transaction patterns

- 20% of transactions are sampled as small test purchases ($5–$100 before noise).
- 80% are sampled as larger purchases ($500–$3,000 before noise).
- Overnight transactions have higher relative probabilities than in the legitimate class.
- Electronics, jewelry, and online shopping are more common merchant categories.
- Card-not-present transactions are more frequent (70%).
- International transactions are more frequent (30%).
- Daily transaction counts range from 2 to 8.

These are synthetic assumptions, not verified rules about real-world fraud.

### Noise injection

| Noise type | Implementation |
|---|---|
| Amount noise | Multiply each transaction amount by a Gaussian random factor with mean 1.0 and standard deviation 0.05; clip to $5–$5,000 |
| Hour noise | Randomly add −1, 0, or +1 hour; clip to 0–23 |
| Label noise | Randomly select 100 transactions and flip their binary labels |

## 6. Dataset feature descriptions

Each CSV contains 10,000 rows and 9 columns: eight input features and one binary target.

| Column | Data type | Description |
|---|---|---|
| `transaction_amount` | Float | Current transaction amount in dollars |
| `transaction_hour` | Integer | Hour of transaction (0–23) |
| `days_since_last_txn` | Integer | Days since the previous transaction |
| `avg_transaction_amount` | Float | Synthetic historical average transaction amount |
| `merchant_category` | String | Merchant business category |
| `card_present` | String | Whether the physical card is present (`yes` or `no`) |
| `international` | String | Whether the transaction is international (`yes` or `no`) |
| `transaction_count_24h` | Integer | Synthetic transaction count within 24 hours |
| `is_fraud` | Integer | Binary classification target: 0 = legitimate, 1 = fraudulent (after label noise) |

## 7. Generated outputs

The script produces two CSV files containing identical data:

| File | Purpose |
|---|---|
| `credit_card_transactions_YYYYMMDD_HHMMSS.csv` | Timestamped dataset for experiment tracking |
| `credit_card_transactions_latest.csv` | Stable filename for downstream training and evaluation scripts; overwritten on each run |

Timestamped files generated within the same second in the same directory may also overwrite one another.

The terminal displays the output directory, initial transaction counts, applied noise settings, final class counts, fraud rate, average and minimum/maximum transaction amounts for each class, and the saved file paths.

## 8. Load and inspect the dataset

```python
import pandas as pd

df = pd.read_csv("data/credit_card_transactions_latest.csv")

print(df.head())
print(df.shape)  # Expected: (10000, 9)
print(df.dtypes)
print(df.isna().sum())
print(df["is_fraud"].value_counts())
print(df["is_fraud"].value_counts(normalize=True) * 100)

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]
```

Use the appropriate path if you selected a different output directory.

## 9. Recommended machine learning workflow

- Perform exploratory data analysis and inspect class imbalance.
- Create stratified training, validation, and test splits.
- Encode categorical features and scale numerical features where appropriate.
- Fit preprocessing and any resampling only on training data to avoid leakage.
- Train baseline models such as logistic regression, random forest, or gradient boosting.
- Evaluate using precision, recall, F1-score, PR-AUC, ROC-AUC, and a confusion matrix. Accuracy alone is insufficient for this imbalanced dataset.
- Select decision thresholds using validation data and reserve the test set for final evaluation.

## 10. Reproducibility and limitations

The script uses a fixed NumPy random seed of 42 and a fixed shuffle seed. Repeated standalone executions in the same compatible software environment should produce identical dataset contents, with different timestamped filenames. Pin dependency versions for stronger reproducibility.

This is an educational synthetic dataset. Features are sampled from predefined distributions rather than derived from actual customer histories. Label noise deliberately introduces incorrect labels. The dataset does not model evolving fraud behavior, customer identities, or chronological transaction sequences. Performance on this dataset does not establish performance on real financial transactions.

The script generates data only; it does not train a model, produce plots, or create train/test splits.
