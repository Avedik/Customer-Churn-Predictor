"""
EDA — Исследовательский анализ данных.
Шаг 2 дорожной карты: визуализация, корреляции, инсайты.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import RAW_DATA_PATH, LOGS_DIR, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN


def run_eda(df: pd.DataFrame, save_dir: Path = LOGS_DIR) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")

    print("=== EDA: Исследовательский анализ данных ===\n")
    print(f"Форма датасета: {df.shape}")
    print(f"Churn rate: {df[TARGET_COLUMN].mean():.2%}")
    print(f"\nПропуски:\n{df.isnull().sum()[df.isnull().sum()>0]}\n")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    cols = ["last_order_days_ago", "total_orders", "session_count_30d",
            "support_tickets", "days_since_registration", "discount_usage_rate"]
    for ax, col in zip(axes.flatten(), cols):
        for churn_val, label, color in [(0, "Остался", "#2ecc71"), (1, "Ушёл", "#e74c3c")]:
            subset = df[df[TARGET_COLUMN] == churn_val][col].dropna()
            subset.hist(ax=ax, alpha=0.6, label=label, color=color, bins=30, density=True)
        ax.set_title(col)
        ax.legend()
    plt.suptitle("Распределение ключевых признаков (Churn vs Не Churn)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_dir / "eda_distributions.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  Сохранены распределения признаков")

    num_cols = [c for c in NUMERICAL_FEATURES if c in df.columns]
    corr_data = {}
    for col in num_cols:
        corr, pval = spearmanr(df[col].fillna(df[col].median()), df[TARGET_COLUMN])
        corr_data[col] = {"spearman_r": round(corr, 4), "pvalue": round(pval, 5)}

    corr_df = (
        pd.DataFrame(corr_data)
        .T.sort_values("spearman_r", key=abs, ascending=False)
    )
    print("\nSpearman-корреляция с целевой переменной:")
    print(corr_df.to_string())

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in corr_df["spearman_r"]]
    corr_df["spearman_r"].plot(kind="barh", ax=ax, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Spearman-корреляция признаков с оттоком")
    ax.set_xlabel("Spearman r")
    plt.tight_layout()
    plt.savefig(save_dir / "eda_correlations.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("\n  Сохранены корреляции")

    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    n_cats = len(cat_cols)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, col in zip(axes.flatten(), cat_cols):
        churn_by_cat = df.groupby(col)[TARGET_COLUMN].mean().sort_values(ascending=False)
        churn_by_cat.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(f"Churn rate по '{col}'")
        ax.set_ylabel("Доля оттока")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.axhline(df[TARGET_COLUMN].mean(), color="red", linestyle="--", label="Среднее")
        ax.legend()
    plt.suptitle("Churn rate по категориальным признакам", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "eda_categorical.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  Сохранены категориальные анализы")

    print("\n=== КЛЮЧЕВЫЕ ИНСАЙТЫ ===")
    insights = []

    last_order_churn = df.groupby(pd.cut(df["last_order_days_ago"], bins=[0,30,90,180,365]))[TARGET_COLUMN].mean()
    high_recency_churn = last_order_churn.iloc[-1]
    low_recency_churn = last_order_churn.iloc[0]
    ratio = high_recency_churn / max(low_recency_churn, 0.001)
    insights.append(f"1. Клиенты, не делавшие заказ >180 дней, уходят в {ratio:.1f}x чаще (churn: {high_recency_churn:.1%} vs {low_recency_churn:.1%})")

    ticket_churn = df.groupby(pd.cut(df["support_tickets"], bins=[-1, 0, 3, 15]))[TARGET_COLUMN].mean()
    insights.append(f"2. С ростом обращений в поддержку churn растёт: 0 тикетов → {ticket_churn.iloc[0]:.1%}, >3 → {ticket_churn.iloc[-1]:.1%}")

    sub_churn = df.groupby("subscription_tier")[TARGET_COLUMN].mean()
    if "premium" in sub_churn.index and "free" in sub_churn.index:
        insights.append(f"3. Премиум-клиенты уходят реже: free={sub_churn.get('free',0):.1%}, premium={sub_churn.get('premium',0):.1%}")

    session_churn = df.groupby(pd.cut(df["session_count_30d"], bins=[-1, 0, 5, 20, 100]))[TARGET_COLUMN].mean()
    insights.append(f"4. Нет сессий за 30 дней → churn {session_churn.iloc[0]:.1%}, >20 сессий → churn {session_churn.iloc[-1]:.1%}")

    region_churn = df.groupby("region")[TARGET_COLUMN].mean().sort_values(ascending=False)
    insights.append(f"5. Регион с наибольшим оттоком: {region_churn.index[0]} ({region_churn.iloc[0]:.1%}), наименьшим: {region_churn.index[-1]} ({region_churn.iloc[-1]:.1%})")

    for ins in insights:
        print(f"  {ins}")

    print(f"\nВсе графики EDA сохранены в: {save_dir}")


if __name__ == "__main__":
    df = pd.read_csv(RAW_DATA_PATH)
    run_eda(df)
