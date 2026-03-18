"""
Оценка модели: ROC-AUC, PR-AUC, матрица ошибок, SHAP-важность признаков.
Шаг 6 дорожной карты.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import MODEL_PATH, FEATURE_NAMES_PATH, TARGET_COLUMN, LOGS_DIR


def load_model() -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    return model


def load_feature_info() -> dict:
    with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_roc_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_dir: Path = LOGS_DIR,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[0], name="CatBoost")
    axes[0].set_title(f"ROC Curve (AUC={roc_auc_score(y_true, y_prob):.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", label="Случайный классификатор")
    axes[0].legend()

    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=axes[1], name="CatBoost")
    axes[1].set_title(f"Precision-Recall Curve (AP={average_precision_score(y_true, y_prob):.4f})")

    plt.tight_layout()
    save_path = save_dir / "roc_pr_curves.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Сохранены кривые: {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: Path = LOGS_DIR,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Не ушёл", "Ушёл"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Матрица ошибок (Confusion Matrix)")
    plt.tight_layout()
    save_path = save_dir / "confusion_matrix.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Матрица ошибок сохранена: {save_path}")


def plot_feature_importance(
    model: CatBoostClassifier,
    feature_names: list[str],
    top_n: int = 20,
    save_dir: Path = LOGS_DIR,
) -> None:
    importances = model.get_feature_importance()
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    top_feat = feat_imp.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 7))
    top_feat.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Топ-{top_n} важных признаков (CatBoost Feature Importance)")
    ax.set_xlabel("Важность (%)")
    plt.tight_layout()
    save_path = save_dir / "feature_importance.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Важность признаков сохранена: {save_path}")


def plot_shap_values(
    model: CatBoostClassifier,
    X_test: pd.DataFrame,
    feature_names: list[str],
    cat_features: list[str],
    save_dir: Path = LOGS_DIR,
    max_display: int = 15,
) -> None:
    try:
        import shap
    except ImportError:
        print("  [INFO] shap не установлен. Пропускаем SHAP-анализ.")
        return

    print("  Вычисляем SHAP values (может занять минуту)...")
    cat_indices = [feature_names.index(c) for c in cat_features if c in feature_names]
    pool = Pool(X_test, cat_features=cat_indices)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(pool)

    sample = min(500, len(X_test))
    shap_sample = shap_values[:sample]
    X_sample = X_test.iloc[:sample]

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_sample, X_sample, feature_names=feature_names,
                      max_display=max_display, show=False)
    plt.title("SHAP Summary Plot — влияние признаков на отток")
    plt.tight_layout()
    save_path = save_dir / "shap_summary.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  SHAP Summary сохранён: {save_path}")


def run_evaluation(
    model: CatBoostClassifier,
    test_df: pd.DataFrame,
) -> dict:
    print("\n--- Оценка модели ---")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    feature_info = load_feature_info()
    features = feature_info["all_features"]
    cat_features = feature_info["categorical"]

    X_test = test_df[features]
    y_test = test_df[TARGET_COLUMN]

    cat_indices = [features.index(c) for c in cat_features if c in features]
    pool = Pool(X_test, y_test, cat_features=cat_indices)
    y_prob = model.predict_proba(pool)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
    }

    plot_roc_pr_curves(y_test.values, y_prob)
    plot_confusion_matrix(y_test.values, y_pred)
    plot_feature_importance(model, features)
    plot_shap_values(model, X_test, features, cat_features)

    print(f"\n  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:  {metrics['pr_auc']:.4f}")
    return metrics
