"""
FastAPI сервер для предсказания оттока клиентов E-commerce.
Шаг 7 дорожной карты.
"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import MODEL_PATH, FEATURE_NAMES_PATH
from src.api.schemas import (
    CustomerFeatures,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
)
from src.api.predictor import predict_single, predict_batch, is_model_loaded

app = FastAPI(
    title="Churn Prediction API",
    description=(
        "REST API для прогнозирования оттока клиентов E-commerce. "
        "Модель: CatBoost с оптимизацией через Optuna.\n\n"
        "**Как использовать:**\n"
        "1. `POST /predict` — предсказание для одного клиента\n"
        "2. `POST /predict/batch` — пакетное предсказание\n"
        "3. `GET /model/info` — информация о модели\n"
        "4. `GET /health` — проверка статуса"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Система"], summary="Статус сервера")
def health_check():
    model_ready = is_model_loaded()
    return {
        "status": "ok" if model_ready else "model_not_trained",
        "model_loaded": model_ready,
        "message": "Сервер работает" if model_ready else "Сначала запустите обучение модели: python pipeline.py",
    }


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Модель"], summary="Информация о модели")
def model_info():
    if not is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Модель не обучена. Запустите: python churn_prediction/pipeline.py",
        )
    with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
        feature_info = json.load(f)

    return ModelInfoResponse(
        model_type="CatBoostClassifier (Optuna-tuned)",
        model_path=str(MODEL_PATH),
        features_count=len(feature_info["all_features"]),
        numerical_features=feature_info["numerical"],
        categorical_features=feature_info["categorical"],
        status="ready",
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Предсказание"],
    summary="Предсказание для одного клиента",
)
def predict(customer: CustomerFeatures):
    if not is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Модель не обучена. Запустите: python churn_prediction/pipeline.py",
        )
    try:
        return predict_single(customer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {e}")


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Предсказание"],
    summary="Пакетное предсказание (до 1000 клиентов)",
)
def predict_batch_endpoint(request: BatchPredictionRequest):
    if not is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Модель не обучена. Запустите: python churn_prediction/pipeline.py",
        )
    try:
        predictions = predict_batch(request.customers)
        churners = sum(1 for p in predictions if p.churn_prediction)
        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            predicted_churners=churners,
            churn_rate=round(churners / len(predictions), 4),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка пакетного предсказания: {e}")
