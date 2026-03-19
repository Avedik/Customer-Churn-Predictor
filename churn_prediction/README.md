# Прогнозирование оттока клиентов E-commerce

Полный ML-пайплайн для предсказания вероятности ухода покупателя из интернет-магазина:
от генерации данных и EDA до обученной модели, REST API и интерактивного веб-интерфейса.

---

## Бизнес-цель

**Удержание клиентов** обходится в 5–7 раз дешевле, чем привлечение новых.
Задача модели — заблаговременно выявить покупателей с высоким риском оттока, чтобы
команда CRM успела предпринять меры: персональное предложение, звонок поддержки,
программа лояльности.

Модель предсказывает вероятность оттока для каждого клиента и присваивает уровень риска:

| Уровень | Вероятность | Рекомендация |
|---------|------------|--------------|
| 🟢 Низкий | < 35% | Допродажи, расширение корзины |
| 🟡 Средний | 35–65% | Retention-кампании, напоминания |
| 🔴 Высокий | > 65% | Немедленное персональное предложение |

---

## Стек технологий

| Слой | Инструменты |
|------|-------------|
| **Данные** | Python · Pandas · NumPy · scikit-learn |
| **Модель** | CatBoost · Optuna (TPE + Pruning) |
| **Объяснимость** | SHAP (TreeExplainer) |
| **API** | FastAPI · Uvicorn · Pydantic |
| **Web UI** | React + Vite · TailwindCSS · Framer Motion |
| **Python UI** | Streamlit |
| **Прокси** | Express (TypeScript) → FastAPI |
| **Инфраструктура** | pnpm monorepo · Replit |

---

## Архитектура проекта

```
churn_prediction/
├── configs/config.py          # Все настройки и пути
├── data/
│   ├── raw/                   # Сгенерированные исходные данные
│   └── processed/             # Обработанные данные (после FE + scaling)
├── models/
│   ├── catboost_churn_model.cbm
│   ├── scaler.pkl
│   └── feature_names.json
├── logs/                      # Графики оценки модели
├── src/
│   ├── data/
│   │   ├── generate_data.py   # Генерация 10 000 синтетических клиентов
│   │   ├── preprocess.py      # Очистка, feature engineering, split, scaler
│   │   └── eda.py             # Разведочный анализ данных
│   ├── training/
│   │   ├── train.py           # CatBoost + Optuna + baseline LR
│   │   └── evaluate.py        # Метрики, кривые ROC/PR, матрица ошибок, SHAP
│   ├── api/
│   │   ├── app.py             # FastAPI приложение
│   │   ├── predictor.py       # Инференс модели
│   │   └── schemas.py         # Pydantic-схемы
│   └── ui/
│       └── streamlit_app.py   # Streamlit интерфейс
└── pipeline.py                # Единая точка запуска полного пайплайна
```

---

## Признаки модели (23 штуки)

### Числовые (17)

| Признак | Описание |
|---------|----------|
| `age` | Возраст клиента |
| `days_since_registration` | Дней с момента регистрации |
| `total_orders` | Всего заказов за всё время |
| `total_spent` | Суммарные траты (руб) |
| `avg_order_value` | Средний чек |
| `last_order_days_ago` | Дней с последнего заказа |
| `num_categories_bought` | Количество различных категорий |
| `num_returns` | Количество возвратов |
| `support_tickets` | Обращений в поддержку |
| `discount_usage_rate` | Доля заказов со скидкой (0–1) |
| `session_count_30d` | Сессий за последние 30 дней |
| `page_views_30d` | Просмотров страниц за 30 дней |
| `spent_per_day` | Трат в день *(инженерный)* |
| `orders_per_month` | Заказов в месяц *(инженерный)* |
| `return_rate` | Доля возвратов от заказов *(инженерный)* |
| `pages_per_session` | Страниц за сессию *(инженерный)* |
| `ticket_rate` | Тикетов на заказ *(инженерный)* |

### Категориальные (6)

`gender` · `region` · `preferred_category` · `device_type` · `payment_method` · `subscription_tier`

---

## Метрики модели

Тестовая выборка: **2 000 клиентов** (80/20 стратифицированный сплит), churn rate 18.9%.

### Сравнение Baseline vs CatBoost

| Метрика | Baseline (LogReg) | **CatBoost + Optuna** |
|---------|:-----------------:|:---------------------:|
| ROC-AUC | ~0.62 | **0.6627** |
| PR-AUC | ~0.25 | **0.3128** |
| F1 (отток) | ~0.32 | **0.38** |

### Детальный отчёт CatBoost

| Класс | Precision | Recall | F1-score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Не ушёл | 0.87 | 0.68 | 0.76 | 1 622 |
| **Ушёл** | 0.29 | **0.56** | **0.38** | 378 |
| Accuracy | | | 0.66 | 2 000 |
| Macro avg | 0.58 | 0.62 | 0.57 | |
| Weighted avg | 0.76 | 0.66 | 0.69 | |

> **Почему Recall важнее Precision для задачи удержания:**
> Пропустить реально уходящего клиента (False Negative) обходится дороже, чем
> отправить лишнее предложение лояльному (False Positive). Модель с
> `auto_class_weights='Balanced'` обнаруживает **56% реальных оттоков** (Recall = 0.56),
> что на 75% выше baseline. F1 = 0.38 отражает реальный баланс на сильно
> несбалансированной выборке (1:4.3).

---

## Интерпретация факторов оттока (SHAP)

Анализ SHAP values (TreeExplainer, 500 клиентов из тестовой выборки) выявил следующую иерархию факторов.

### Топ факторов по силе влияния

**1. Дней с последнего заказа** — главный предиктор.
Клиенты, не делавшие заказов более 60–90 дней, резко увеличивают вероятность оттока.
Высокое значение признака сдвигает SHAP-вклад вправо (в сторону оттока).

**2. Всего заказов / Сессий за 30 дней** — индикаторы активности.
Покупатели с высокой исторической и текущей активностью устойчивы к оттоку.
Отсутствие сессий за последний месяц при ненулевом числе заказов — тревожный сигнал.

**3. Сумма покупок и Дней с регистрации** — лояльность во времени.
Долгосрочные клиенты с высокими тратами значительно реже уходят. Новые
покупатели с единственной покупкой (< 3 мес) — зона максимального риска.

**4. Подписка (subscription_tier)** — Premium снижает отток.
Клиенты на Premium-подписке показывают устойчиво отрицательный SHAP-вклад.
Free-пользователи — самая уязвимая группа для оттока.

**5. Обращения в поддержку** — двойной сигнал.
Умеренное число тикетов нейтрально. Высокое количество (> 4) коррелирует
с неудовлетворённостью и ростом риска оттока.

### Бизнес-выводы

```
Приоритеты для retention-команды:
  • Триггер «нет заказов 60+ дней» → автоматическое письмо / SMS / звонок
  • Новые клиенты (< 3 мес) без второй покупки → онбординг-кампания
  • Free-подписчики с высокой активностью → апселл до Standard / Premium
  • Клиенты с 3+ тикетами в поддержку → проактивный outreach менеджера
```

---

## Запуск

### Требования

- Python 3.10+
- Node.js 18+ и pnpm 8+ (только для React UI)

### Установка зависимостей

```bash
# Python-пакеты
pip install -r churn_prediction/requirements.txt

# Node.js (монорепо)
pnpm install
```

### Полный пайплайн (данные → обучение → оценка)

```bash
cd churn_prediction

# С дефолтным числом Optuna-попыток (50)
python pipeline.py

# Или задать число попыток вручную (быстрее для теста)
python pipeline.py 10
```

Пайплайн последовательно выполняет:
1. Генерацию 10 000 синтетических клиентов
2. EDA — разведочный анализ с сохранением графиков в `logs/`
3. Предобработку и feature engineering
4. Обучение baseline (Logistic Regression) и сравнение
5. Подбор гиперпараметров CatBoost через Optuna
6. Обучение финальной модели и сохранение `models/`
7. Полную оценку на тестовой выборке: ROC, PR, Confusion Matrix, SHAP

### Запуск сервисов по отдельности

```bash
# FastAPI Backend (порт 8000)
cd churn_prediction && python run_api.py
# Swagger UI: http://localhost:8000/docs

# Streamlit UI (порт 9000)
cd churn_prediction && python run_streamlit.py

# Express proxy + React UI (pnpm монорепо)
pnpm --filter @workspace/api-server run dev   # порт 8080
pnpm --filter @workspace/churn-ui run dev     # порт 18499
```

### API endpoints

| Метод | Путь | Описание |
|-------|------|----------|
| `GET` | `/health` | Статус сервера и флаг загрузки модели |
| `POST` | `/predict` | Прогноз для одного клиента |
| `POST` | `/predict/batch` | Пакетный прогноз (JSON-список) |
| `GET` | `/model/info` | Тип модели, список признаков |

### Пример запроса

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 28, "gender": "male", "region": "moscow",
    "preferred_category": "electronics", "device_type": "mobile",
    "payment_method": "card", "subscription_tier": "free",
    "days_since_registration": 45, "total_orders": 1,
    "total_spent": 3500, "avg_order_value": 3500,
    "last_order_days_ago": 40, "num_categories_bought": 1,
    "num_returns": 0, "support_tickets": 1,
    "discount_usage_rate": 0.0, "session_count_30d": 2,
    "page_views_30d": 8
  }'
```

Ответ:
```json
{
  "churn_probability": 0.72,
  "churn_prediction": true,
  "risk_level": "high",
  "threshold_used": 0.5
}
```

---

## Структура монорепо

```
/
├── churn_prediction/          # Python ML-проект (этот модуль)
├── artifacts/
│   ├── churn-ui/              # React + Vite интерфейс (порт 18499)
│   └── api-server/            # Express прокси → FastAPI (порт 8080)
└── lib/
    └── api-client-react/      # Сгенерированные React Query хуки (OpenAPI codegen)
```

---

## Дорожная карта (выполнено)

- [x] Шаг 1 — Структура проекта, синтетические данные (10 000 клиентов)
- [x] Шаг 2 — EDA: распределения, Spearman-корреляции, инсайты
- [x] Шаг 3 — Предобработка: пропуски, выбросы, кодирование
- [x] Шаг 4 — Feature Engineering: 5 производных признаков
- [x] Шаг 5 — Baseline (LogReg) + CatBoost + Optuna TPE
- [x] Шаг 6 — Оценка: ROC-AUC 0.663, Recall 0.56, SHAP-интерпретация
- [x] Шаг 7 — FastAPI REST API (predict, batch, health, model info)
- [x] Шаг 8 — Streamlit UI (форма, batch CSV, уровни риска)
- [x] Шаг 9 — React UI (ChurnAI дашборд, gauge, анимации)
