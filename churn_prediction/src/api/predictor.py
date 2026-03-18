"""
Предсказатель оттока — загрузка модели, формирование признаков, предсказание.
"""
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostClassifier, Pool

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import (
    MODEL_PATH,
    FEATURE_NAMES_PATH,
    SCALER_PATH,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)
from src.api.schemas import CustomerFeatures, PredictionResponse


THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _load_resources() -> tuple[CatBoostClassifier, dict, object]:
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))

    with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
        feature_info = json.load(f)

    scaler = joblib.load(SCALER_PATH) if SCALER_PATH.exists() else None
    return model, feature_info, scaler


def _build_features(customer: CustomerFeatures) -> pd.DataFrame:
    data = customer.model_dump()
    df = pd.DataFrame([data])

    if "total_spent" in df.columns and "days_since_registration" in df.columns:
        df["spent_per_day"] = df["total_spent"] / (df["days_since_registration"] + 1)
    if "total_orders" in df.columns and "days_since_registration" in df.columns:
        df["orders_per_month"] = df["total_orders"] / (df["days_since_registration"] / 30 + 1)
    if "num_returns" in df.columns and "total_orders" in df.columns:
        df["return_rate"] = df["num_returns"] / (df["total_orders"] + 1)
    if "page_views_30d" in df.columns and "session_count_30d" in df.columns:
        df["pages_per_session"] = df["page_views_30d"] / (df["session_count_30d"] + 1)
    if "support_tickets" in df.columns and "total_orders" in df.columns:
        df["ticket_rate"] = df["support_tickets"] / (df["total_orders"] + 1)

    return df


def _risk_level(prob: float) -> str:
    if prob < 0.35:
        return "low"
    elif prob < 0.65:
        return "medium"
    return "high"


def predict_single(customer: CustomerFeatures) -> PredictionResponse:
    model, feature_info, scaler = _load_resources()
    features = feature_info["all_features"]
    cat_features = feature_info["categorical"]
    num_features = feature_info["numerical"]

    df = _build_features(customer)

    for col in cat_features:
        if col in df.columns:
            df[col] = df[col].astype("category")

    if scaler is not None:
        num_cols_present = [c for c in num_features if c in df.columns]
        df[num_cols_present] = scaler.transform(df[num_cols_present])

    X = df[features]
    cat_indices = [features.index(c) for c in cat_features if c in features]
    pool = Pool(X, cat_features=cat_indices)

    prob = float(model.predict_proba(pool)[0, 1])
    prediction = prob >= THRESHOLD

    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=prediction,
        risk_level=_risk_level(prob),
        threshold_used=THRESHOLD,
    )


def predict_batch(customers: list[CustomerFeatures]) -> list[PredictionResponse]:
    model, feature_info, scaler = _load_resources()
    features = feature_info["all_features"]
    cat_features = feature_info["categorical"]
    num_features = feature_info["numerical"]

    rows = [_build_features(c) for c in customers]
    df = pd.concat(rows, ignore_index=True)

    for col in cat_features:
        if col in df.columns:
            df[col] = df[col].astype("category")

    if scaler is not None:
        num_cols_present = [c for c in num_features if c in df.columns]
        df[num_cols_present] = scaler.transform(df[num_cols_present])

    X = df[features]
    cat_indices = [features.index(c) for c in cat_features if c in features]
    pool = Pool(X, cat_features=cat_indices)

    probs = model.predict_proba(pool)[:, 1]

    return [
        PredictionResponse(
            churn_probability=round(float(p), 4),
            churn_prediction=bool(p >= THRESHOLD),
            risk_level=_risk_level(float(p)),
            threshold_used=THRESHOLD,
        )
        for p in probs
    ]


def is_model_loaded() -> bool:
    return MODEL_PATH.exists() and FEATURE_NAMES_PATH.exists()
