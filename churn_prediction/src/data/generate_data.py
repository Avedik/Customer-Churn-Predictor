"""
Генерация синтетических данных об E-commerce клиентах для демонстрации модели оттока.
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import RAW_DATA_PATH, RANDOM_SEED


def generate_ecommerce_data(n_samples: int = 10_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    genders = rng.choice(["male", "female", "other"], size=n_samples, p=[0.48, 0.50, 0.02])
    regions = rng.choice(
        ["moscow", "spb", "novosibirsk", "ekaterinburg", "other"],
        size=n_samples,
        p=[0.30, 0.15, 0.10, 0.10, 0.35],
    )
    preferred_categories = rng.choice(
        ["electronics", "clothing", "food", "home", "sports", "beauty"],
        size=n_samples,
        p=[0.25, 0.20, 0.18, 0.15, 0.12, 0.10],
    )
    device_types = rng.choice(["mobile", "desktop", "tablet"], size=n_samples, p=[0.60, 0.30, 0.10])
    payment_methods = rng.choice(
        ["card", "sbp", "wallet", "cash_on_delivery"],
        size=n_samples,
        p=[0.50, 0.25, 0.15, 0.10],
    )
    subscription_tiers = rng.choice(["free", "standard", "premium"], size=n_samples, p=[0.55, 0.30, 0.15])

    age = rng.integers(18, 70, size=n_samples).astype(float)
    days_since_registration = rng.integers(1, 1825, size=n_samples).astype(float)
    total_orders = rng.integers(0, 200, size=n_samples).astype(float)
    total_spent = np.round(rng.uniform(0, 500_000, size=n_samples), 2)
    avg_order_value = np.where(
        total_orders > 0, np.round(total_spent / np.maximum(total_orders, 1), 2), 0.0
    )
    last_order_days_ago = rng.integers(1, 365, size=n_samples).astype(float)
    num_categories_bought = rng.integers(1, 7, size=n_samples).astype(float)
    num_returns = np.clip(rng.integers(0, 20, size=n_samples), 0, None).astype(float)
    support_tickets = rng.integers(0, 15, size=n_samples).astype(float)
    discount_usage_rate = np.round(rng.uniform(0, 1, size=n_samples), 3)
    session_count_30d = rng.integers(0, 100, size=n_samples).astype(float)
    page_views_30d = rng.integers(0, 500, size=n_samples).astype(float)

    churn_score = (
        0.0
        + 0.3 * (last_order_days_ago / 365)
        - 0.2 * (total_orders / 200)
        - 0.15 * (session_count_30d / 100)
        + 0.1 * (support_tickets / 15)
        - 0.1 * (discount_usage_rate)
        + 0.05 * (num_returns / 20)
        - 0.1 * (subscription_tiers == "premium").astype(float)
        - 0.05 * (subscription_tiers == "standard").astype(float)
        + rng.normal(0, 0.1, size=n_samples)
    )

    churn_prob = 1 / (1 + np.exp(-5 * (churn_score - 0.3)))
    churn = (rng.uniform(size=n_samples) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:06d}" for i in range(1, n_samples + 1)],
            "age": age,
            "gender": genders,
            "region": regions,
            "preferred_category": preferred_categories,
            "device_type": device_types,
            "payment_method": payment_methods,
            "subscription_tier": subscription_tiers,
            "days_since_registration": days_since_registration,
            "total_orders": total_orders,
            "total_spent": total_spent,
            "avg_order_value": avg_order_value,
            "last_order_days_ago": last_order_days_ago,
            "num_categories_bought": num_categories_bought,
            "num_returns": num_returns,
            "support_tickets": support_tickets,
            "discount_usage_rate": discount_usage_rate,
            "session_count_30d": session_count_30d,
            "page_views_30d": page_views_30d,
            "churn": churn,
        }
    )

    return df


def main():
    print("Генерация синтетических данных E-commerce клиентов...")
    df = generate_ecommerce_data(n_samples=10_000)
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    churn_rate = df["churn"].mean()
    print(f"Данные сохранены: {RAW_DATA_PATH}")
    print(f"Всего записей: {len(df):,}")
    print(f"Доля оттока (churn rate): {churn_rate:.1%}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
