"""
Обучение CatBoost с подбором гиперпараметров через Optuna.
Шаг 4-5 дорожной карты.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import (
    MODEL_PATH,
    FEATURE_NAMES_PATH,
    TARGET_COLUMN,
    RANDOM_SEED,
    CV_FOLDS,
    OPTUNA_N_TRIALS,
    OPTUNA_TIMEOUT,
    CATBOOST_FIXED_PARAMS,
    CATBOOST_SEARCH_SPACE,
)


def load_feature_info() -> dict:
    with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def baseline_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target: str = TARGET_COLUMN,
) -> dict:
    print("\n--- Baseline: Logistic Regression ---")
    X_train = train_df[features].copy()
    y_train = train_df[target]
    X_test = test_df[features].copy()
    y_test = test_df[target]

    for col in X_train.select_dtypes(include="category").columns:
        X_train[col] = X_train[col].cat.codes
        X_test[col] = X_test[col].cat.codes

    lr = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )
    lr.fit(X_train, y_train)
    y_prob = lr.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
    }
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:  {metrics['pr_auc']:.4f}")
    print(f"  F1:      {metrics['f1']:.4f}")
    return metrics


def objective(
    trial: optuna.Trial,
    train_df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    target: str = TARGET_COLUMN,
    n_folds: int = CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> float:
    sp = CATBOOST_SEARCH_SPACE
    params = {
        **CATBOOST_FIXED_PARAMS,
        "iterations": trial.suggest_int("iterations", *sp["iterations"]),
        "learning_rate": trial.suggest_float("learning_rate", *sp["learning_rate"], log=True),
        "depth": trial.suggest_int("depth", *sp["depth"]),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", *sp["l2_leaf_reg"]),
        "bagging_temperature": trial.suggest_float("bagging_temperature", *sp["bagging_temperature"]),
        "random_strength": trial.suggest_float("random_strength", *sp["random_strength"]),
        "border_count": trial.suggest_int("border_count", *sp["border_count"]),
        "auto_class_weights": "Balanced",
    }

    X = train_df[features]
    y = train_df[target]
    cat_indices = [features.index(c) for c in cat_features if c in features]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    auc_scores = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        train_pool = Pool(X_tr, y_tr, cat_features=cat_indices)
        val_pool = Pool(X_val, y_val, cat_features=cat_indices)

        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, verbose=False)

        y_prob = model.predict_proba(X_val)[:, 1]
        auc_scores.append(roc_auc_score(y_val, y_prob))

        trial.report(np.mean(auc_scores), step=fold_idx)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return float(np.mean(auc_scores))


def tune_with_optuna(
    train_df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    n_trials: int = OPTUNA_N_TRIALS,
    timeout: int = OPTUNA_TIMEOUT,
) -> dict:
    print(f"\n--- Optuna: подбор гиперпараметров ({n_trials} попыток, timeout={timeout}с) ---")

    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(
        direction="maximize",
        pruner=pruner,
        sampler=sampler,
        study_name="catboost_churn",
    )

    study.optimize(
        lambda trial: objective(trial, train_df, features, cat_features),
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    best_params = study.best_params
    print(f"\n  Лучший ROC-AUC (CV): {study.best_value:.4f}")
    print(f"  Лучшие параметры: {best_params}")

    return best_params


def train_final_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    best_params: dict,
    target: str = TARGET_COLUMN,
) -> tuple[CatBoostClassifier, dict]:
    print("\n--- Обучение финальной модели CatBoost ---")

    final_params = {
        **CATBOOST_FIXED_PARAMS,
        **best_params,
        "auto_class_weights": "Balanced",
        "iterations": best_params.get("iterations", 500),
    }

    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]

    cat_indices = [features.index(c) for c in cat_features if c in features]
    train_pool = Pool(X_train, y_train, cat_features=cat_indices)
    test_pool = Pool(X_test, y_test, cat_features=cat_indices)

    model = CatBoostClassifier(**final_params)
    model.fit(train_pool, eval_set=test_pool, verbose=100)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"\n  Модель сохранена: {MODEL_PATH}")
    print(f"  ROC-AUC (test): {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC  (test): {metrics['pr_auc']:.4f}")
    print(f"  F1      (test): {metrics['f1']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Не ушёл", "Ушёл"]))

    return model, metrics


def run_training(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_trials: int = OPTUNA_N_TRIALS,
) -> tuple[CatBoostClassifier, dict, dict]:
    feature_info = load_feature_info()
    features = feature_info["all_features"]
    cat_features = feature_info["categorical"]

    baseline_metrics = baseline_model(train_df, test_df, features)

    best_params = tune_with_optuna(train_df, features, cat_features, n_trials=n_trials)
    model, catboost_metrics = train_final_model(
        train_df, test_df, features, cat_features, best_params
    )

    print("\n=== Сравнение Baseline vs CatBoost ===")
    print(f"  Baseline  ROC-AUC: {baseline_metrics['roc_auc']:.4f} | "
          f"CatBoost ROC-AUC: {catboost_metrics['roc_auc']:.4f}")
    print(f"  Baseline  PR-AUC:  {baseline_metrics['pr_auc']:.4f} | "
          f"CatBoost PR-AUC:  {catboost_metrics['pr_auc']:.4f}")
    print(f"  Baseline  F1:      {baseline_metrics['f1']:.4f} | "
          f"CatBoost F1:      {catboost_metrics['f1']:.4f}")

    return model, baseline_metrics, catboost_metrics
