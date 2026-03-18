"""
Streamlit-интерфейс для тестирования модели прогнозирования оттока.
Шаг 8 дорожной карты.
"""
import os
import sys
from pathlib import Path

import requests
import streamlit as st
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import API_PORT

API_URL = os.getenv("API_BASE_URL", f"http://localhost:{API_PORT}")

st.set_page_config(
    page_title="Churn Prediction — E-commerce",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 Прогнозирование оттока клиентов E-commerce")
st.caption("Модель: CatBoost + Optuna | FastAPI Backend")

with st.sidebar:
    st.header("ℹ️ О проекте")
    st.markdown(
        """
        Эта система прогнозирует, уйдёт ли клиент в течение следующего периода,
        основываясь на его поведении и характеристиках.

        **Уровни риска:**
        - 🟢 **Низкий** (< 35%)
        - 🟡 **Средний** (35–65%)
        - 🔴 **Высокий** (> 65%)
        """
    )
    st.divider()

    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        data = r.json()
        if data.get("model_loaded"):
            st.success("✅ API и модель готовы")
        else:
            st.warning("⚠️ Модель не обучена")
    except Exception:
        st.error("❌ API недоступен. Запустите FastAPI сервер.")

    st.divider()
    st.caption(f"API: `{API_URL}`")

tab1, tab2, tab3 = st.tabs(["🔍 Один клиент", "📦 Пакетное предсказание", "📈 Инфо о модели"])

with tab1:
    st.subheader("Введите данные клиента")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Демография**")
        age = st.slider("Возраст", 18, 80, 35)
        gender = st.selectbox("Пол", ["male", "female", "other"],
                              format_func=lambda x: {"male": "Мужской", "female": "Женский", "other": "Другой"}[x])
        region = st.selectbox(
            "Регион",
            ["moscow", "spb", "novosibirsk", "ekaterinburg", "other"],
            format_func=lambda x: {
                "moscow": "Москва", "spb": "Санкт-Петербург",
                "novosibirsk": "Новосибирск", "ekaterinburg": "Екатеринбург", "other": "Другой",
            }[x],
        )
        subscription_tier = st.selectbox(
            "Подписка", ["free", "standard", "premium"],
            format_func=lambda x: {"free": "Бесплатная", "standard": "Стандарт", "premium": "Премиум"}[x],
        )

    with col2:
        st.markdown("**Поведение**")
        preferred_category = st.selectbox(
            "Категория товаров",
            ["electronics", "clothing", "food", "home", "sports", "beauty"],
            format_func=lambda x: {
                "electronics": "Электроника", "clothing": "Одежда", "food": "Еда",
                "home": "Дом", "sports": "Спорт", "beauty": "Красота",
            }[x],
        )
        device_type = st.selectbox(
            "Устройство", ["mobile", "desktop", "tablet"],
            format_func=lambda x: {"mobile": "Смартфон", "desktop": "ПК", "tablet": "Планшет"}[x],
        )
        payment_method = st.selectbox(
            "Способ оплаты",
            ["card", "sbp", "wallet", "cash_on_delivery"],
            format_func=lambda x: {
                "card": "Карта", "sbp": "СБП", "wallet": "Кошелёк", "cash_on_delivery": "Наличные",
            }[x],
        )
        days_since_registration = st.number_input("Дней с регистрации", 1, 1825, 365)

    with col3:
        st.markdown("**Активность**")
        total_orders = st.number_input("Всего заказов", 0, 500, 12)
        total_spent = st.number_input("Сумма покупок (₽)", 0.0, 1_000_000.0, 45000.0, step=1000.0)
        avg_order_value = st.number_input("Средний чек (₽)", 0.0, 100_000.0,
                                          total_spent / max(total_orders, 1), step=100.0)
        last_order_days_ago = st.slider("Дней с последнего заказа", 1, 365, 90)

    col4, col5 = st.columns(2)
    with col4:
        num_categories_bought = st.slider("Купленных категорий", 1, 6, 3)
        num_returns = st.number_input("Количество возвратов", 0, 50, 1)
        support_tickets = st.number_input("Обращений в поддержку", 0, 30, 2)
    with col5:
        discount_usage_rate = st.slider("Доля скидок", 0.0, 1.0, 0.3, step=0.05)
        session_count_30d = st.number_input("Сессий за 30 дней", 0, 200, 8)
        page_views_30d = st.number_input("Просмотров за 30 дней", 0, 1000, 45)

    st.divider()
    predict_btn = st.button("🔮 Предсказать отток", type="primary", use_container_width=True)

    if predict_btn:
        payload = {
            "age": age,
            "gender": gender,
            "region": region,
            "preferred_category": preferred_category,
            "device_type": device_type,
            "payment_method": payment_method,
            "subscription_tier": subscription_tier,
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
        }

        with st.spinner("Запрашиваем предсказание..."):
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                if resp.status_code == 200:
                    result = resp.json()
                    prob = result["churn_probability"]
                    risk = result["risk_level"]
                    churns = result["churn_prediction"]

                    risk_map = {
                        "low": ("🟢 Низкий", "success"),
                        "medium": ("🟡 Средний", "warning"),
                        "high": ("🔴 Высокий", "error"),
                    }
                    risk_label, risk_color = risk_map[risk]

                    st.divider()
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Вероятность оттока", f"{prob:.1%}")
                    c2.metric("Уровень риска", risk_label)
                    c3.metric("Прогноз", "Уйдёт ❌" if churns else "Останется ✅")

                    st.progress(prob)

                    if risk == "high":
                        st.error("⚠️ **Высокий риск оттока!** Рекомендуется персональное предложение.")
                    elif risk == "medium":
                        st.warning("⚡ **Средний риск.** Стоит направить retention-кампанию.")
                    else:
                        st.success("✅ **Клиент доволен.** Риск оттока низкий.")
                else:
                    st.error(f"Ошибка API {resp.status_code}: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Не удалось подключиться к API. Убедитесь, что FastAPI сервер запущен.")

with tab2:
    st.subheader("Пакетное предсказание")
    st.info("Загрузите CSV-файл с данными клиентов (те же поля, что и в форме выше).")

    uploaded = st.file_uploader("Загрузите CSV", type=["csv"])
    if uploaded is not None:
        df_upload = pd.read_csv(uploaded)
        st.dataframe(df_upload.head(5), use_container_width=True)
        st.caption(f"Загружено строк: {len(df_upload)}")

        if st.button("Запустить пакетное предсказание", type="primary"):
            records = df_upload.to_dict(orient="records")
            payload = {"customers": records}
            with st.spinner("Обрабатываем..."):
                try:
                    resp = requests.post(f"{API_URL}/predict/batch", json=payload, timeout=30)
                    if resp.status_code == 200:
                        result = resp.json()
                        preds = result["predictions"]
                        df_result = df_upload.copy()
                        df_result["churn_probability"] = [p["churn_probability"] for p in preds]
                        df_result["churn_prediction"] = [p["churn_prediction"] for p in preds]
                        df_result["risk_level"] = [p["risk_level"] for p in preds]

                        c1, c2, c3 = st.columns(3)
                        c1.metric("Всего клиентов", result["total_customers"])
                        c2.metric("Уйдут", result["predicted_churners"])
                        c3.metric("Churn Rate", f"{result['churn_rate']:.1%}")

                        st.dataframe(df_result, use_container_width=True)

                        csv = df_result.to_csv(index=False).encode("utf-8")
                        st.download_button("📥 Скачать результаты", csv, "churn_predictions.csv", "text/csv")
                    else:
                        st.error(f"Ошибка: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ API недоступен.")

with tab3:
    st.subheader("Информация о модели")
    if st.button("Получить информацию о модели"):
        try:
            resp = requests.get(f"{API_URL}/model/info", timeout=5)
            if resp.status_code == 200:
                info = resp.json()
                st.json(info)
            else:
                st.error(resp.text)
        except requests.exceptions.ConnectionError:
            st.error("❌ API недоступен.")
