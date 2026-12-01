#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 16:37:06 2026

@author: vahid
"""

"""
Credit Card Fraud Detection - Feature Engineering

Extends the original transaction dataset by introducing a
behavioral feature representing the relationship between the
current transaction amount and the customer's average spending.

Engineered Feature:
    amount_ratio = transaction_amount / avg_transaction_amount

Input:
    Original transaction dataset with 8 features and 1 target.

Output:
    Enhanced transaction dataset with 9 features and 1 target.
"""

import argparse
import pandas as pd
from pathlib import Path

from utils.feature_engineering_utils import apply_feature_engineering


# ============================================================
# 1. Default File Configuration
# ============================================================

DEFAULT_INPUT_PATH = (
    "data/credit_card_transactions_latest.csv"
)

DEFAULT_OUTPUT_PATH = (
    "data/credit_card_transactions_fe1_amount_ratio.csv"
)


# ============================================================
# 2. Feature Engineering Workflow
# ============================================================

def run_feature_engineering(input_path, output_path):
    """
    Load the original transaction dataset, generate additional
    features, and export the enhanced dataset.

    Parameters
    ----------
    input_path : str
        Location of the original transaction CSV file.

    output_path : str
        Destination of the feature-engineered CSV file.

    Returns
    -------
    pd.DataFrame
        Transaction dataset containing the engineered features.
    """

    source_path = Path(input_path).expanduser().resolve()
    destination_path = Path(output_path).expanduser().resolve()

    print("=" * 70)
    print("CREDIT CARD FRAUD DETECTION - FEATURE ENGINEERING")
    print("=" * 70)

    print(f"\nInput dataset:  {source_path}")
    print(f"Output dataset: {destination_path}")

    # --------------------------------------------------------
    # Stage 1: Import the original transaction records
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("STAGE 1: IMPORTING TRANSACTION DATA")
    print("-" * 70)

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Input dataset does not exist: {source_path}"
        )

    original_dataset = pd.read_csv(source_path)

    original_row_count = len(original_dataset)
    original_column_count = len(original_dataset.columns)

    print(f"Transactions loaded: {original_row_count:,}")
    print(f"Original columns:    {original_column_count}")

    # --------------------------------------------------------
    # Stage 2: Generate additional transaction attributes
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("STAGE 2: GENERATING ENGINEERED FEATURES")
    print("-" * 70)

    enhanced_dataset = apply_feature_engineering(
        transaction_data=original_dataset,
        save_path=str(destination_path)
    )

    # --------------------------------------------------------
    # Stage 3: Inspect the transformed dataset
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("STAGE 3: VALIDATING GENERATED FEATURES")
    print("-" * 70)

    enhanced_column_count = len(enhanced_dataset.columns)

    added_features = [
        column_name
        for column_name in enhanced_dataset.columns
        if column_name not in original_dataset.columns
    ]

    print(f"Original columns: {original_column_count}")
    print(f"Enhanced columns: {enhanced_column_count}")

    print(f"New features: {added_features}")

    print(
        f"Total transactions: {len(enhanced_dataset):,}"
    )

    # Display a preview of the generated feature
    print("\nEngineered feature preview:")

    print(
        enhanced_dataset[
            [
                "transaction_amount",
                "avg_transaction_amount",
                "amount_ratio"
            ]
        ].head()
    )

    # --------------------------------------------------------
    # Stage 4: Report processing results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 70)

    print(f"Transactions:       {len(enhanced_dataset):,}")
    print(f"Original columns:   {original_column_count}")
    print(f"Enhanced columns:   {enhanced_column_count}")
    print(f"Features added:     {len(added_features)}")
    print(f"Output location:    {destination_path}")

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    return enhanced_dataset


# ============================================================
# 3. Command-Line Configuration
# ============================================================

def parse_arguments():
    """Read dataset locations from command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate engineered features for credit card "
            "fraud detection."
        )
    )

    parser.add_argument(
        "--input-csv",
        type=str,
        default=DEFAULT_INPUT_PATH,
        help="Path to the original transaction CSV file"
    )

    parser.add_argument(
        "--output-csv",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the enhanced CSV file"
    )

    return parser.parse_args()


# ============================================================
# 4. Application Entry Point
# ============================================================

if __name__ == "__main__":

    arguments = parse_arguments()

    engineered_dataset = run_feature_engineering(
        input_path=arguments.input_csv,
        output_path=arguments.output_csv
    )
