"""
Pydantic-схемы для FastAPI: входные данные и ответы.
"""
from typing import Literal
from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    age: float = Field(..., ge=18, le=100, description="Возраст клиента")
    gender: Literal["male", "female", "other"] = Field(..., description="Пол")
    region: Literal["moscow", "spb", "novosibirsk", "ekaterinburg", "other"] = Field(
        ..., description="Регион"
    )
    preferred_category: Literal[
        "electronics", "clothing", "food", "home", "sports", "beauty"
    ] = Field(..., description="Любимая категория товаров")
    device_type: Literal["mobile", "desktop", "tablet"] = Field(..., description="Устройство")
    payment_method: Literal["card", "sbp", "wallet", "cash_on_delivery"] = Field(
        ..., description="Способ оплаты"
    )
    subscription_tier: Literal["free", "standard", "premium"] = Field(
        ..., description="Уровень подписки"
    )
    days_since_registration: float = Field(..., ge=1, description="Дней с регистрации")
    total_orders: float = Field(..., ge=0, description="Всего заказов")
    total_spent: float = Field(..., ge=0, description="Сумма покупок (руб.)")
    avg_order_value: float = Field(..., ge=0, description="Средний чек (руб.)")
    last_order_days_ago: float = Field(..., ge=1, description="Дней с последнего заказа")
    num_categories_bought: float = Field(..., ge=1, le=6, description="Кол-во категорий")
    num_returns: float = Field(..., ge=0, description="Кол-во возвратов")
    support_tickets: float = Field(..., ge=0, description="Обращений в поддержку")
    discount_usage_rate: float = Field(..., ge=0, le=1, description="Доля использования скидок")
    session_count_30d: float = Field(..., ge=0, description="Сессий за 30 дней")
    page_views_30d: float = Field(..., ge=0, description="Просмотров страниц за 30 дней")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 35,
                "gender": "female",
                "region": "moscow",
                "preferred_category": "clothing",
                "device_type": "mobile",
                "payment_method": "card",
                "subscription_tier": "standard",
                "days_since_registration": 365,
                "total_orders": 12,
                "total_spent": 45000,
                "avg_order_value": 3750,
                "last_order_days_ago": 90,
                "num_categories_bought": 3,
                "num_returns": 1,
                "support_tickets": 2,
                "discount_usage_rate": 0.3,
                "session_count_30d": 8,
                "page_views_30d": 45,
            }
        }
    }


class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., description="Вероятность оттока (0–1)")
    churn_prediction: bool = Field(..., description="Предсказание: уйдёт ли клиент")
    risk_level: Literal["low", "medium", "high"] = Field(..., description="Уровень риска")
    threshold_used: float = Field(..., description="Порог классификации")

    model_config = {
        "json_schema_extra": {
            "example": {
                "churn_probability": 0.72,
                "churn_prediction": True,
                "risk_level": "high",
                "threshold_used": 0.5,
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_customers: int
    predicted_churners: int
    churn_rate: float


class ModelInfoResponse(BaseModel):
    model_type: str
    model_path: str
    features_count: int
    numerical_features: list[str]
    categorical_features: list[str]
    status: str
