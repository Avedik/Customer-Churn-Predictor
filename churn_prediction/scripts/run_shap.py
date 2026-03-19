"""
Расчёт SHAP values на тестовой выборке и сохранение shap_summary.png.
"""
import sys
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import joblib
import shap

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import (
    PROCESSED_DATA_PATH,
    MODEL_PATH,
    FEATURE_NAMES_PATH,
    SCALER_PATH,
    TARGET_COLUMN,
    CATEGORICAL_FEATURES,
    TEST_SIZE,
    RANDOM_SEED,
    LOGS_DIR,
)
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split


SAVE_PATH = LOGS_DIR / "shap_summary.png"
MAX_DISPLAY = 15
SHAP_SAMPLE = 500

FEATURE_RU = {
    "last_order_days_ago":       "Дней с последнего заказа",
    "total_orders":              "Всего заказов",
    "session_count_30d":         "Сессий за 30 дней",
    "page_views_30d":            "Просмотров за 30 дней",
    "total_spent":               "Сумма покупок",
    "days_since_registration":   "Дней с регистрации",
    "discount_usage_rate":       "Доля скидок",
    "avg_order_value":           "Средний чек",
    "support_tickets":           "Обращений в поддержку",
    "num_returns":               "Количество возвратов",
    "num_categories_bought":     "Куплено категорий",
    "age":                       "Возраст",
    "orders_per_month":          "Заказов в месяц",
    "spent_per_day":             "Трат в день",
    "return_rate":               "Доля возвратов",
    "pages_per_session":         "Страниц за сессию",
    "ticket_rate":               "Тикетов на заказ",
    "subscription_tier":         "Подписка",
    "preferred_category":        "Категория товаров",
    "payment_method":            "Способ оплаты",
    "region":                    "Регион",
    "device_type":               "Тип устройства",
    "gender":                    "Пол",
}


def load_test_set() -> tuple[pd.DataFrame, list[str], list[str]]:
    print(f"Загрузка обработанных данных: {PROCESSED_DATA_PATH}")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
        feature_info = json.load(f)
    all_features: list[str] = feature_info["all_features"]
    cat_features: list[str] = feature_info["categorical"]

    for col in cat_features:
        if col in df.columns:
            df[col] = df[col].astype("category")

    _, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df[TARGET_COLUMN],
    )

    scaler = joblib.load(SCALER_PATH)
    num_features = [f for f in all_features if f not in cat_features]
    test_df = test_df.copy()
    test_df[num_features] = scaler.transform(test_df[num_features])

    print(f"  Тестовая выборка: {len(test_df):,} строк")
    print(f"  Churn rate (test): {test_df[TARGET_COLUMN].mean():.2%}")
    return test_df, all_features, cat_features


def compute_shap(
    model: CatBoostClassifier,
    X_test: pd.DataFrame,
    feature_names: list[str],
    cat_features: list[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    cat_indices = [feature_names.index(c) for c in cat_features if c in feature_names]
    n = min(SHAP_SAMPLE, len(X_test))
    X_sample = X_test.iloc[:n].copy()

    print(f"  Вычисляем SHAP values для {n} примеров...")
    pool = Pool(X_sample, cat_features=cat_indices)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(pool)
    print("  SHAP values рассчитаны.")
    return shap_values, X_sample


def build_summary_plot(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    feature_names: list[str],
) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    ru_names = [FEATURE_RU.get(f, f) for f in feature_names]

    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:MAX_DISPLAY]
    top_indices = order[::-1]

    top_shap = shap_values[:, top_indices]
    top_X = X_sample.iloc[:, top_indices].copy()
    top_X.columns = [ru_names[i] for i in top_indices]
    top_features_ru = [ru_names[i] for i in top_indices]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8),
                             gridspec_kw={"width_ratios": [1, 1.6]})
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#0d1117")

    ACCENT = "#00bfff"
    TEXT   = "#e6edf3"
    GRID   = "#21262d"

    mean_abs_top = mean_abs[top_indices]
    y_pos = np.arange(len(top_indices))

    bars = axes[0].barh(y_pos, mean_abs_top, color=ACCENT, alpha=0.85, height=0.65)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_features_ru, fontsize=10, color=TEXT)
    axes[0].set_xlabel("Среднее |SHAP|", fontsize=10, color=TEXT)
    axes[0].set_title("Важность признаков\n(среднее |SHAP|)", fontsize=12,
                      color=TEXT, pad=12, fontweight="bold")
    axes[0].tick_params(colors=TEXT, labelsize=9)
    axes[0].spines[:].set_color(GRID)
    axes[0].xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    axes[0].set_xlim(left=0)
    for bar in bars:
        w = bar.get_width()
        axes[0].text(w + mean_abs_top.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{w:.3f}", va="center", ha="left", fontsize=8, color=TEXT)

    CMAP = plt.cm.coolwarm

    def to_float_col(series: pd.Series) -> np.ndarray:
        if pd.api.types.is_categorical_dtype(series) or series.dtype == object:
            return series.astype("category").cat.codes.astype(float)
        return series.values.astype(float)

    all_vals = np.concatenate([
        to_float_col(top_X.iloc[:, j]) for j in range(top_X.shape[1])
    ])
    norm = plt.Normalize(
        vmin=np.percentile(all_vals, 5),
        vmax=np.percentile(all_vals, 95),
    )

    jitter_seed = np.random.default_rng(42)
    for i, (feat_idx, feat_name) in enumerate(zip(top_indices, top_features_ru)):
        col_pos = top_indices.tolist().index(feat_idx)
        sv = top_shap[:, col_pos]
        fv_raw = to_float_col(top_X.iloc[:, col_pos])
        jitter = jitter_seed.uniform(-0.2, 0.2, size=len(sv))
        colors = CMAP(norm(fv_raw))
        axes[1].scatter(sv, np.full_like(sv, i) + jitter,
                        c=colors, s=12, alpha=0.55, linewidths=0)
    axes[1].axvline(0, color=TEXT, linewidth=0.8, linestyle="--", alpha=0.4)
    axes[1].set_yticks(np.arange(len(top_indices)))
    axes[1].set_yticklabels(top_features_ru, fontsize=10, color=TEXT)
    axes[1].set_xlabel("SHAP value (влияние на прогноз оттока)", fontsize=10, color=TEXT)
    axes[1].set_title("SHAP Summary Plot\n(каждая точка — один клиент)", fontsize=12,
                      color=TEXT, pad=12, fontweight="bold")
    axes[1].tick_params(colors=TEXT, labelsize=9)
    axes[1].spines[:].set_color(GRID)
    axes[1].grid(axis="x", color=GRID, linewidth=0.5)

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[1], orientation="vertical", pad=0.02, fraction=0.03)
    cbar.ax.tick_params(colors=TEXT, labelsize=8)
    cbar.set_label("Значение признака\n(низкое → высокое)", color=TEXT, fontsize=9)
    cbar.outline.set_edgecolor(GRID)

    fig.suptitle(
        "SHAP Analysis — CatBoost Churn Prediction\nВлияние признаков на вероятность оттока клиента",
        fontsize=14, color=TEXT, y=1.01, fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  ✓ График сохранён: {SAVE_PATH}")


def main():
    print("=" * 55)
    print("  SHAP Analysis — CatBoost Churn Prediction")
    print("=" * 55)

    test_df, all_features, cat_features = load_test_set()
    X_test = test_df[all_features]

    print(f"\nЗагружаем модель: {MODEL_PATH}")
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    print("  Модель загружена.")

    shap_values, X_sample = compute_shap(model, X_test, all_features, cat_features)

    build_summary_plot(shap_values, X_sample, all_features)
    print("\nГотово!")


if __name__ == "__main__":
    main()
