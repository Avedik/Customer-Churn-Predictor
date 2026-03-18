# 🛒 Прогнозирование оттока клиентов E-commerce

Полный ML-пайплайн для предсказания оттока: от сырых данных до готового API и интерактивного интерфейса.

## Стек технологий

| Компонент | Библиотека |
|-----------|-----------|
| Модель | CatBoost |
| Оптимизация | Optuna (TPE + Pruning) |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Предобработка | Pandas, Scikit-learn |
| Визуализация | Matplotlib, Seaborn |

## Структура проекта

```
churn_prediction/
├── configs/
│   └── config.py           # Все настройки (пути, признаки, гиперпараметры)
├── data/
│   ├── raw/                # Исходные данные
│   └── processed/          # Обработанные данные
├── models/                 # Сохранённые модели и scaler
├── logs/                   # Графики (EDA, метрики, SHAP)
├── src/
│   ├── data/
│   │   ├── generate_data.py    # Генерация синтетических данных
│   │   ├── preprocess.py       # Предобработка + Feature Engineering
│   │   └── eda.py              # EDA: визуализация, корреляции, инсайты
│   ├── training/
│   │   ├── train.py            # Baseline + CatBoost + Optuna
│   │   └── evaluate.py         # Метрики, SHAP, кривые ROC/PR
│   ├── api/
│   │   ├── app.py              # FastAPI приложение
│   │   ├── schemas.py          # Pydantic-схемы
│   │   └── predictor.py        # Логика предсказаний
│   └── ui/
│       └── streamlit_app.py    # Streamlit интерфейс
├── pipeline.py             # Главный пайплайн (запускать первым)
├── run_api.py              # Запуск FastAPI сервера
├── run_streamlit.py        # Запуск Streamlit UI
└── requirements.txt
```

## Быстрый старт

### 1. Установка зависимостей
```bash
pip install -r churn_prediction/requirements.txt
```

### 2. Обучение модели (полный пайплайн)
```bash
# Запуск с дефолтным числом Optuna-попыток (50)
python churn_prediction/pipeline.py

# Или с указанием числа попыток
python churn_prediction/pipeline.py 20
```

### 3. Запуск FastAPI сервера
```bash
python churn_prediction/run_api.py
# Документация: http://localhost:8000/docs
```

### 4. Запуск Streamlit UI
```bash
python churn_prediction/run_streamlit.py
# Или: streamlit run churn_prediction/src/ui/streamlit_app.py
```

### 5. EDA (отдельно)
```bash
python churn_prediction/src/data/eda.py
```

## API Endpoints

| Метод | URL | Описание |
|-------|-----|----------|
| GET | `/health` | Статус сервера |
| GET | `/model/info` | Информация о модели |
| POST | `/predict` | Предсказание для одного клиента |
| POST | `/predict/batch` | Пакетное предсказание |

### Пример запроса
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35, "gender": "female", "region": "moscow",
    "preferred_category": "clothing", "device_type": "mobile",
    "payment_method": "card", "subscription_tier": "standard",
    "days_since_registration": 365, "total_orders": 12,
    "total_spent": 45000, "avg_order_value": 3750,
    "last_order_days_ago": 90, "num_categories_bought": 3,
    "num_returns": 1, "support_tickets": 2,
    "discount_usage_rate": 0.3, "session_count_30d": 8, "page_views_30d": 45
  }'
```

### Пример ответа
```json
{
  "churn_probability": 0.54,
  "churn_prediction": true,
  "risk_level": "medium",
  "threshold_used": 0.5
}
```

## Дорожная карта (выполнено)

- [x] **Шаг 1**: Структура проекта, данные
- [x] **Шаг 2**: EDA (распределения, Spearman-корреляции, инсайты)
- [x] **Шаг 3**: Предобработка (медиана, выбросы, кодирование)
- [x] **Шаг 4**: Feature Engineering (spent_per_day, return_rate, loyalty и др.)
- [x] **Шаг 5**: Baseline (LogReg) + CatBoost + Optuna TPE
- [x] **Шаг 6**: Оценка (ROC-AUC, PR-AUC, матрица ошибок, SHAP)
- [x] **Шаг 7**: FastAPI (REST API, Swagger UI, пакетное предсказание)
- [x] **Шаг 8**: Streamlit (форма, batch-загрузка CSV, уровни риска)
