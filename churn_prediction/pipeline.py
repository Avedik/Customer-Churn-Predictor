"""
Главный пайплайн: генерация данных → предобработка → обучение → оценка.
Запуск: python churn_prediction/pipeline.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.generate_data import generate_ecommerce_data, main as generate_main
from src.data.preprocess import run_preprocessing
from src.training.train import run_training
from src.training.evaluate import run_evaluation, load_model
from configs.config import RAW_DATA_PATH, OPTUNA_N_TRIALS


def main():
    start = time.time()
    print("=" * 60)
    print("  ПАЙПЛАЙН: ПРОГНОЗИРОВАНИЕ ОТТОКА E-COMMERCE")
    print("=" * 60)

    print("\n[1/4] Генерация синтетических данных...")
    if not RAW_DATA_PATH.exists():
        generate_main()
    else:
        print(f"  Данные уже существуют: {RAW_DATA_PATH}")

    print("\n[2/4] Предобработка данных и feature engineering...")
    train_df, test_df, numerical_features, categorical_features = run_preprocessing()

    print("\n[3/4] Обучение модели (Baseline + CatBoost + Optuna)...")
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else OPTUNA_N_TRIALS
    model, baseline_metrics, catboost_metrics = run_training(train_df, test_df, n_trials=n_trials)

    print("\n[4/4] Оценка модели и сохранение графиков...")
    run_evaluation(model, test_df)

    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"  ГОТОВО! Время выполнения: {elapsed:.1f} сек")
    print("=" * 60)
    print("\nСледующие шаги:")
    print("  1. Запустить FastAPI:   python churn_prediction/run_api.py")
    print("  2. Запустить Streamlit: python -m streamlit run churn_prediction/src/ui/streamlit_app.py")
    print("  3. Документация API:    http://localhost:8000/docs")


if __name__ == "__main__":
    main()
