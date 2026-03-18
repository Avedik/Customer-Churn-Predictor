import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RAW_DATA_PATH = RAW_DATA_DIR / "ecommerce_customers.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "customers_processed.csv"
MODEL_PATH = MODELS_DIR / "catboost_churn_model.cbm"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"
SCALER_PATH = MODELS_DIR / "scaler.pkl"

TARGET_COLUMN = "churn"
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

OPTUNA_N_TRIALS = 50
OPTUNA_TIMEOUT = 300

CATBOOST_FIXED_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "early_stopping_rounds": 50,
}

CATBOOST_SEARCH_SPACE = {
    "iterations": (100, 1000),
    "learning_rate": (0.01, 0.3),
    "depth": (3, 10),
    "l2_leaf_reg": (1, 10),
    "bagging_temperature": (0.0, 1.0),
    "random_strength": (0.0, 1.0),
    "border_count": (32, 255),
}

NUMERICAL_FEATURES = [
    "age",
    "days_since_registration",
    "total_orders",
    "total_spent",
    "avg_order_value",
    "last_order_days_ago",
    "num_categories_bought",
    "num_returns",
    "support_tickets",
    "discount_usage_rate",
    "session_count_30d",
    "page_views_30d",
]

CATEGORICAL_FEATURES = [
    "gender",
    "region",
    "preferred_category",
    "device_type",
    "payment_method",
    "subscription_tier",
]

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("PORT", 8000))
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", 8501))
API_BASE_URL = os.getenv("API_BASE_URL", f"http://localhost:{API_PORT}")
