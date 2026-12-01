"""Train and evaluate a standalone credit card fraud baseline."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)

NUM = ['transaction_amount', 'transaction_hour', 'days_since_last_txn',
       'avg_transaction_amount', 'transaction_count_24h']
CAT = ['merchant_category', 'card_present', 'international']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tp-benefit', type=float, default=100.0)
    parser.add_argument('--fp-cost', type=float, default=10.0)
    parser.add_argument('--fn-cost', type=float, default=100.0)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error('--test-size must be between 0 and 1')
    if min(args.tp_benefit, args.fp_cost, args.fn_cost) < 0:
        parser.error('Business values must be nonnegative')
    df = pd.read_csv(args.input_csv.expanduser())
    required = NUM + CAT + ['is_fraud']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df[required].isna().any().any() or set(df.is_fraud.unique()) != {0, 1}:
        raise ValueError('Expected complete features and both binary labels 0 and 1')
    X_train, X_test, y_train, y_test = train_test_split(
        df[NUM + CAT], df.is_fraud, test_size=args.test_size,
        random_state=args.seed, stratify=df.is_fraud)
    params = dict(C=1.0, max_iter=5000, random_state=args.seed,
                  class_weight='balanced', solver='lbfgs')
    pipeline = Pipeline([
        ('preprocessor', ColumnTransformer([
            ('numeric', StandardScaler(), NUM),
            ('categorical', OneHotEncoder(handle_unknown='ignore'), CAT)])),
        ('model', LogisticRegression(**params))])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    scores = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = map(int, confusion_matrix(y_test, pred, labels=[0, 1]).ravel())
    metrics = dict(accuracy=accuracy_score(y_test, pred),
                   precision=precision_score(y_test, pred, zero_division=0),
                   recall=recall_score(y_test, pred, zero_division=0),
                   f1=f1_score(y_test, pred, zero_division=0),
                   roc_auc=roc_auc_score(y_test, scores),
                   average_precision=average_precision_score(y_test, scores),
                   confusion_matrix=[[tn, fp], [fn, tp]],
                   false_positive_rate=fp/(fp+tn),
                   business_metrics=dict(tp_benefit=args.tp_benefit, fp_cost=args.fp_cost,
                                         fn_cost=args.fn_cost,
                                         net_benefit=tp*args.tp_benefit-fp*args.fp_cost-fn*args.fn_cost))
    root = args.output_dir.expanduser().resolve()
    models = root / 'models' / 'p3_01_baseline'
    results = root / 'results'
    models.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    metadata = dict(version='p3_01_baseline', model_params=params,
                    feature_names=NUM+CAT, numerical_cols=NUM, categorical_cols=CAT,
                    input_csv=str(args.input_csv), train_size=len(X_train), test_size=len(X_test),
                    train_fraud_rate=float(y_train.mean()), test_fraud_rate=float(y_test.mean()),
                    threshold=0.5, timestamp_utc=stamp)
    joblib.dump(pipeline, models / 'model_latest.pkl')
    (models / 'metadata_latest.json').write_text(json.dumps(metadata, indent=2))
    path = results / f'logistic_regression_p3_01_baseline_{stamp}.json'
    path.write_text(json.dumps({'metrics': metrics, 'dataset_info': metadata}, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f'Model: {models / "model_latest.pkl"}\nResults: {path}')


if __name__ == '__main__':
    main()
