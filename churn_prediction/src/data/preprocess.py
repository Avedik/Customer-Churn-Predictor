"""
Предобработка данных E-commerce клиентов.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    FEATURE_NAMES_PATH,
    SCALER_PATH,
    TARGET_COLUMN,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TEST_SIZE,
    RANDOM_SEED,
)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    print(f"Загрузка данных из {path} ...")
    df = pd.read_csv(path)
    print(f"  Загружено строк: {len(df):,}, столбцов: {df.shape[1]}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("Очистка данных...")
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates()
    print(f"  Удалено дубликатов: {before - len(df)}")

    for col in NUMERICAL_FEATURES:
        if col in df.columns:
            median_val = df[col].median()
            missing = df[col].isna().sum()
            if missing > 0:
                df[col] = df[col].fillna(median_val)
                print(f"  Заполнено пропусков в '{col}': {missing}")

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            mode_val = df[col].mode().iloc[0]
            missing = df[col].isna().sum()
            if missing > 0:
                df[col] = df[col].fillna(mode_val)
                print(f"  Заполнено пропусков в '{col}': {missing}")

    if "total_spent" in df.columns:
        q99 = df["total_spent"].quantile(0.99)
        outliers = (df["total_spent"] > q99).sum()
        df["total_spent"] = df["total_spent"].clip(upper=q99)
        print(f"  Обрезано выбросов в 'total_spent': {outliers}")

    print(f"  Строк после очистки: {len(df):,}")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    print("Feature Engineering...")
    df = df.copy()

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

    print(f"  Добавлено новых признаков. Всего столбцов: {df.shape[1]}")
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    engineered_numericals = [
        "spent_per_day",
        "orders_per_month",
        "return_rate",
        "pages_per_session",
        "ticket_rate",
    ]
    all_numericals = [f for f in NUMERICAL_FEATURES if f in df.columns] + [
        f for f in engineered_numericals if f in df.columns
    ]
    all_categoricals = [f for f in CATEGORICAL_FEATURES if f in df.columns]

    for col in all_categoricals:
        df[col] = df[col].astype("category")

    return df, all_numericals, all_categoricals


def split_and_scale(
    df: pd.DataFrame,
    numerical_features: list[str],
    target: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, stratify=df[target])

    scaler = StandardScaler()
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df[numerical_features] = scaler.fit_transform(train_df[numerical_features])
    test_df[numerical_features] = scaler.transform(test_df[numerical_features])

    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"  Scaler сохранён: {SCALER_PATH}")

    return train_df, test_df


def run_preprocessing() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    df = load_raw_data()
    df = clean_data(df)
    df = feature_engineering(df)
    df, numerical_features, categorical_features = prepare_features(df)

    train_df, test_df = split_and_scale(df, numerical_features)

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"  Обработанные данные сохранены: {PROCESSED_DATA_PATH}")

    feature_info = {
        "numerical": numerical_features,
        "categorical": categorical_features,
        "all_features": numerical_features + categorical_features,
        "target": TARGET_COLUMN,
    }
    FEATURE_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEATURE_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_info, f, ensure_ascii=False, indent=2)
    print(f"  Информация о признаках сохранена: {FEATURE_NAMES_PATH}")

    print(f"\nТрейн: {len(train_df):,} строк | Тест: {len(test_df):,} строк")
    print(f"Churn rate (train): {train_df[TARGET_COLUMN].mean():.2%}")
    print(f"Churn rate (test):  {test_df[TARGET_COLUMN].mean():.2%}")

    return train_df, test_df, numerical_features, categorical_features


if __name__ == "__main__":
    run_preprocessing()
