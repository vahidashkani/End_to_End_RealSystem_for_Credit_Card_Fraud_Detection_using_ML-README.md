#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 16:37:06 2026

@author: vahid
"""

"""
Credit Card Fraud Detection - Baseline Inference API

Provides real-time credit card fraud detection using a trained
Scikit-learn Logistic Regression pipeline.

The saved pipeline automatically handles:
    1. Numerical feature scaling
    2. Categorical feature encoding
    3. Fraud classification
    4. Fraud probability estimation

API Endpoints:
    GET  /           API information
    GET  /health     Model and service health
    GET  /ui         Web-based inference interface
    GET  /docs       Interactive Swagger documentation
    POST /inference  Transaction fraud prediction

Author: Vahid Ashkanichenarlogh
"""

import argparse
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
import uvicorn

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator


# ============================================================
# 1. API Configuration
# ============================================================

MODEL_NAME = "p3_01_baseline"
API_VERSION = "1.0.0"

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_THRESHOLD = 0.5

DEFAULT_MODEL_PATH = (
    "outputs/models/p3_01_baseline/model_latest.pkl"
)

DEFAULT_METADATA_PATH = (
    "outputs/models/p3_01_baseline/metadata_latest.json"
)

DEFAULT_TEMPLATE_PATH = (
    Path(__file__).resolve().parent / "templates" / "index.html"
)


# ============================================================
# 2. Logging Configuration
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("fraud_detection_api")


# ============================================================
# 3. Global Model Configuration
# ============================================================

trained_pipeline = None
model_metadata = {}

model_path = Path(DEFAULT_MODEL_PATH)
metadata_path = Path(DEFAULT_METADATA_PATH)
template_path = DEFAULT_TEMPLATE_PATH

classification_threshold = DEFAULT_THRESHOLD


# ============================================================
# 4. Model Loading
# ============================================================

def load_model_artifacts():
    """
    Load the trained machine learning pipeline and its metadata.

    Returns
    -------
    bool
        True if the model is successfully loaded.
        False if model loading fails.
    """

    global trained_pipeline, model_metadata

    trained_pipeline = None
    model_metadata = {}

    try:

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        # Load preprocessing and classification pipeline
        loaded_pipeline = joblib.load(model_path)

        # Validate the model interface
        if not hasattr(loaded_pipeline, "predict_proba"):
            raise TypeError(
                "The loaded model does not support predict_proba()."
            )

        if 1 not in loaded_pipeline.classes_:
            raise ValueError(
                "The loaded model does not contain fraud class 1."
            )

        # Load model metadata
        if metadata_path.is_file():

            with open(metadata_path, "r", encoding="utf-8") as file:
                model_metadata = json.load(file)

        else:

            logger.warning(
                "Metadata file not found: %s",
                metadata_path
            )

        trained_pipeline = loaded_pipeline

        logger.info("Model loaded successfully.")
        logger.info("Model path: %s", model_path)
        logger.info("Metadata path: %s", metadata_path)

        return True

    except Exception as error:

        trained_pipeline = None
        model_metadata = {}

        logger.error("Model loading failed: %s", error)

        return False


# ============================================================
# 5. Application Lifecycle
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage API startup and shutdown.

    The trained model is loaded once during application startup
    and reused for all subsequent inference requests.
    """

    logger.info("=" * 70)
    logger.info("STARTING CREDIT CARD FRAUD DETECTION API")
    logger.info("=" * 70)

    logger.info("Model: %s", MODEL_NAME)
    logger.info("API version: %s", API_VERSION)
    logger.info("Threshold: %.2f", classification_threshold)

    load_model_artifacts()

    yield

    logger.info("Shutting down Fraud Detection API.")


# ============================================================
# 6. FastAPI Application
# ============================================================

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description=(
        "Real-time credit card fraud detection using a trained "
        "Scikit-learn Logistic Regression pipeline."
    ),
    version=API_VERSION,
    lifespan=lifespan
)


# ============================================================
# 7. Transaction Request Schema
# ============================================================

class TransactionRequest(BaseModel):
    """
    Input schema containing the eight original transaction
    features used during baseline model training.
    """

    transaction_amount: float = Field(
        ...,
        gt=0,
        description="Transaction amount in USD",
        examples=[1500.00]
    )

    transaction_hour: int = Field(
        ...,
        ge=0,
        le=23,
        description="Transaction hour (0-23)",
        examples=[2]
    )

    days_since_last_txn: int = Field(
        ...,
        ge=0,
        description="Days since the customer's last transaction",
        examples=[0]
    )

    avg_transaction_amount: float = Field(
        ...,
        gt=0,
        description="Customer's average transaction amount",
        examples=[120.00]
    )

    merchant_category: Literal[
        "grocery",
        "gas_station",
        "restaurant",
        "retail",
        "online_shopping",
        "pharmacy",
        "entertainment",
        "utilities",
        "travel",
        "electronics",
        "furniture",
        "jewelry"
    ] = Field(
        ...,
        description="Merchant category",
        examples=["electronics"]
    )

    card_present: Literal["yes", "no"] = Field(
        ...,
        description="Whether the physical card was present",
        examples=["no"]
    )

    international: Literal["yes", "no"] = Field(
        ...,
        description="Whether the transaction is international",
        examples=["yes"]
    )

    transaction_count_24h: int = Field(
        ...,
        ge=1,
        description="Number of transactions during the last 24 hours",
        examples=[7]
    )

    @field_validator(
        "transaction_amount",
        "avg_transaction_amount"
    )
    @classmethod
    def round_currency_values(cls, value):
        """Round monetary values to two decimal places."""

        return round(value, 2)


# ============================================================
# 8. Prediction Response Schema
# ============================================================

class PredictionResponse(BaseModel):
    """Output schema returned by the inference endpoint."""

    model_config = {
        "protected_namespaces": ()
    }

    prediction: Literal["FRAUD", "LEGITIMATE"]

    probability: float = Field(
        ...,
        ge=0,
        le=1,
        description="Estimated fraud probability score"
    )

    threshold: float = Field(
        ...,
        description="Classification threshold"
    )

    risk_score: Literal[
        "LOW",
        "MEDIUM",
        "HIGH",
        "CRITICAL"
    ]

    confidence: float = Field(
        ...,
        ge=0,
        le=1,
        description="Normalized distance from the decision threshold"
    )

    model_name: str = Field(
        ...,
        description="Name of the trained model"
    )

    message: str


# ============================================================
# 9. Health Response Schema
# ============================================================

class HealthResponse(BaseModel):
    """Output schema for the model health endpoint."""

    model_config = {
        "protected_namespaces": ()
    }

    status: str
    model_loaded: bool
    model_name: str
    model_type: str
    version: str


# ============================================================
# 10. Inference Helper Functions
# ============================================================

def prepare_transaction(
    transaction: TransactionRequest
) -> pd.DataFrame:
    """
    Convert a validated API request into a Pandas DataFrame.

    Manual feature scaling and categorical encoding are not
    required because they are included in the trained pipeline.
    """

    transaction_features = transaction.model_dump()

    transaction_dataframe = pd.DataFrame(
        [transaction_features]
    )

    return transaction_dataframe


def determine_risk_level(fraud_probability: float) -> str:
    """
    Assign a risk category based on the fraud probability score.
    """

    if fraud_probability < 0.30:
        return "LOW"

    elif fraud_probability < 0.60:
        return "MEDIUM"

    elif fraud_probability < 0.90:
        return "HIGH"

    else:
        return "CRITICAL"


def calculate_confidence(
    fraud_probability: float,
    threshold: float
) -> float:
    """
    Calculate a decision-distance score between zero and one.

    This is a heuristic score, not a statistically calibrated
    estimate of model confidence.
    """

    confidence_score = abs(
        fraud_probability - threshold
    ) * 2

    return min(float(confidence_score), 1.0)


# ============================================================
# 11. API Information Endpoint
# ============================================================

@app.get("/", tags=["Information"])
async def api_information():
    """Return general information about the inference API."""

    return {
        "name": "Credit Card Fraud Detection API",
        "version": API_VERSION,
        "status": "running",
        "model": MODEL_NAME,
        "model_loaded": trained_pipeline is not None,
        "approach": "Scikit-learn Pipeline",
        "endpoints": {
            "POST /inference": "Predict transaction fraud",
            "GET /health": "Check model and API health",
            "GET /ui": "Web-based inference interface",
            "GET /docs": "Interactive Swagger documentation"
        }
    }


# ============================================================
# 12. Web Interface Endpoint
# ============================================================

@app.get(
    "/ui",
    response_class=HTMLResponse,
    tags=["Web Interface"]
)
async def web_interface():
    """Load the HTML interface for interactive inference."""

    try:

        html_content = template_path.read_text(
            encoding="utf-8"
        )

        return HTMLResponse(
            content=html_content
        )

    except FileNotFoundError:

        logger.error(
            "HTML template not found: %s",
            template_path
        )

        return HTMLResponse(
            content="<h1>Error: HTML template not found</h1>",
            status_code=500
        )


# ============================================================
# 13. Health Check Endpoint
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"]
)
async def health_check():
    """Check whether the trained model is available."""

    is_model_loaded = trained_pipeline is not None

    return HealthResponse(

        status=(
            "healthy"
            if is_model_loaded
            else "unhealthy"
        ),

        model_loaded=is_model_loaded,

        model_name=(
            model_metadata.get("model_name", MODEL_NAME)
            if is_model_loaded
            else "not loaded"
        ),

        model_type=(
            model_metadata.get(
                "model_type",
                "Logistic Regression"
            )
            if is_model_loaded
            else "unknown"
        ),

        version=API_VERSION
    )


# ============================================================
# 14. Fraud Prediction Endpoint
# ============================================================

@app.post(
    "/inference",
    response_model=PredictionResponse,
    tags=["Prediction"]
)
def predict_transaction_fraud(
    transaction: TransactionRequest
):
    """
    Predict whether a credit card transaction is fraudulent.

    Processing steps:
        1. Validate the incoming transaction.
        2. Convert transaction features into a DataFrame.
        3. Apply the trained preprocessing pipeline.
        4. Estimate fraud probability.
        5. Apply the classification threshold.
        6. Return prediction and risk information.
    """

    if trained_pipeline is None:

        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not loaded. "
                "Please train the baseline model first."
            )
        )

    try:

        # Convert the request into model-compatible input
        transaction_dataframe = prepare_transaction(
            transaction
        )

        # Obtain probability scores for both classes
        class_probabilities = trained_pipeline.predict_proba(
            transaction_dataframe
        )[0]

        # Find the probability column corresponding to fraud
        fraud_class_index = list(
            trained_pipeline.classes_
        ).index(1)

        fraud_probability = float(
            class_probabilities[fraud_class_index]
        )

        # Apply the classification threshold
        predicted_class = int(
            fraud_probability >= classification_threshold
        )

        prediction_label = (
            "FRAUD"
            if predicted_class == 1
            else "LEGITIMATE"
        )

        # Determine transaction risk level
        risk_level = determine_risk_level(
            fraud_probability
        )

        # Calculate decision-distance confidence
        confidence_score = calculate_confidence(
            fraud_probability,
            classification_threshold
        )

        # Generate a human-readable prediction message
        if predicted_class == 1:

            prediction_message = (
                f"Potential fraud detected. "
                f"Fraud score: {fraud_probability:.1%}. "
                f"Recommend further review."
            )

        else:

            prediction_message = (
                f"Transaction classified as legitimate. "
                f"Fraud score: {fraud_probability:.1%}."
            )

        # Return structured API response
        return PredictionResponse(

            prediction=prediction_label,

            probability=fraud_probability,

            threshold=classification_threshold,

            risk_score=risk_level,

            confidence=confidence_score,

            model_name=MODEL_NAME,

            message=prediction_message
        )

    except Exception as error:

        logger.exception("Transaction inference failed.")

        raise HTTPException(
            status_code=500,
            detail="An error occurred during model inference."
        ) from error


# ============================================================
# 15. Command-Line Arguments
# ============================================================

def parse_arguments():
    """Configure the inference API from the command line."""

    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection Inference API"
    )

    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained model PKL file"
    )

    parser.add_argument(
        "--metadata-path",
        type=str,
        default=DEFAULT_METADATA_PATH,
        help="Path to the model metadata JSON file"
    )

    parser.add_argument(
        "--template-path",
        type=str,
        default=str(DEFAULT_TEMPLATE_PATH),
        help="Path to the HTML web interface"
    )

    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help="API server host address"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="API server port"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Fraud classification threshold"
    )

    args = parser.parse_args()

    if not 0 < args.threshold < 1:

        parser.error(
            "--threshold must be between 0 and 1."
        )

    if not 1 <= args.port <= 65535:

        parser.error(
            "--port must be between 1 and 65535."
        )

    return args


# ============================================================
# 16. Main Application Entry Point
# ============================================================

if __name__ == "__main__":

    args = parse_arguments()

    model_path = Path(
        args.model_path
    ).expanduser().resolve()

    metadata_path = Path(
        args.metadata_path
    ).expanduser().resolve()

    template_path = Path(
        args.template_path
    ).expanduser().resolve()

    classification_threshold = args.threshold

    logger.info("=" * 70)
    logger.info("INFERENCE API CONFIGURATION")
    logger.info("=" * 70)

    logger.info("Model: %s", model_path)
    logger.info("Metadata: %s", metadata_path)
    logger.info("HTML template: %s", template_path)
    logger.info("Host: %s", args.host)
    logger.info("Port: %s", args.port)
    logger.info("Threshold: %.2f", classification_threshold)

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info"
    )
