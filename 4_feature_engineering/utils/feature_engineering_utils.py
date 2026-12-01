#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 16:37:06 2026

@author: vahid
"""

"""
Credit Card Fraud Detection - Feature Transformation Utilities

Provides reusable transformations for extending transaction
datasets with additional behavioral attributes.

Available Transformation:
    Amount Ratio:
        Measures the current transaction amount relative
        to the customer's historical average spending.
"""

from pathlib import Path
import pandas as pd


# ============================================================
# Feature Transformation Function
# ============================================================

def apply_feature_engineering(
    transaction_data: pd.DataFrame,
    save_path: str | None = None
) -> pd.DataFrame:
    """
    Extend a transaction dataset with engineered features.

    The amount_ratio attribute is calculated by dividing the
    current transaction amount by the customer's historical
    average transaction amount.

    Parameters
    ----------
    transaction_data : pd.DataFrame
        Original dataset containing transaction attributes.

    save_path : str or None, optional
        CSV destination for the transformed dataset.
        When None, the result is returned without saving.

    Returns
    -------
    pd.DataFrame
        Independent copy of the dataset containing the
        newly calculated features.
    """

    # Preserve the source dataset by working on a separate copy
    transformed_data = transaction_data.copy()

    # Confirm that the required monetary attributes are present
    required_columns = [
        "transaction_amount",
        "avg_transaction_amount"
    ]

    missing_columns = [
        column_name
        for column_name in required_columns
        if column_name not in transformed_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    # --------------------------------------------------------
    # Transformation 1: Relative Transaction Amount
    # --------------------------------------------------------

    # Substitute zero denominators with one to prevent
    # undefined values during division.
    safe_average_amount = transformed_data[
        "avg_transaction_amount"
    ].replace(0, 1)

    # Calculate spending relative to the customer's usual amount.
    transformed_data["amount_ratio"] = (
        transformed_data["transaction_amount"]
        / safe_average_amount
    )

    # Count predictor variables while excluding the target label.
    predictor_columns = [
        column_name
        for column_name in transformed_data.columns
        if column_name != "is_fraud"
    ]

    predictor_count = len(predictor_columns)

    print(
        f"Generated feature: amount_ratio "
        f"({predictor_count} total features)"
    )

    # --------------------------------------------------------
    # Optional Dataset Export
    # --------------------------------------------------------

    if save_path:

        destination_file = Path(
            save_path
        ).expanduser().resolve()

        # Ensure the destination directory is available.
        destination_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Export the transformed records without row indices.
        transformed_data.to_csv(
            destination_file,
            index=False
        )

        print(f"Enhanced dataset saved: {destination_file}")

    return transformed_data
