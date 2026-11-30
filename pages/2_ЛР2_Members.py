import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import utils

st.title("🤖 ЛР 2: Предсказание популярности (Members)")

# Загружаем данные
df = utils.load_and_clean_data()

# Создаем вкладки
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 ИАД", "💡 Факторы и гипотезы", "⚙️ Модель", "🎯 Оценка", "🧠 Интерпретация"])

# --- ВКЛАДКА 1: ИАД ---
with tab1:
    st.header("Исследовательский анализ данных (ИАД)")
    st.write("Анализ распределения целевой переменной (Members) и её зависимости от ключевых факторов.")
    
    col1, col2 = st.columns(2)
    with col1:
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        sns.histplot(df['Members'], bins=50, log_scale=True, color='crimson', ax=ax1)
        ax1.set_title("Распределение Members (лог-шкала)")
        st.pyplot(fig1)
    with col2:
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.scatterplot(data=df, x='Score', y='Members', alpha=0.4, color='royalblue', ax=ax2)
        ax2.set_yscale('log')
        ax2.set_title("Зависимость Members от Score")
        st.pyplot(fig2)

    st.subheader("Сравнение по категориям (Swarmplot)")
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    top_types = df['Type'].value_counts().nlargest(4).index
    sns.swarmplot(data=df[df['Type'].isin(top_types)].sample(1000), x='Type', y='Members', ax=ax3)
    ax3.set_yscale('log')
    st.pyplot(fig3)

# --- ВКЛАДКА 2: ФАКТОРЫ И ГИПОТЕЗЫ ---
with tab2:
    st.header("Факторы и гипотезы")
    st.markdown("""
    **Целевая переменная (Y):** `Members` — количество пользователей.
    
    **Выбранные признаки (X):**
    *   `Score` (оценка) — *Гипотеза: чем лучше аниме, тем больше людей его посмотрят.*
    *   `Scored By` (кол-во проголосовавших) — *Гипотеза: сильная корреляция, так как оценивают только те, кто посмотрел.*
    *   `Favorites` (в избранном) — *Гипотеза: прямое следствие популярности.*
    *   `Type` (тип) — *Гипотеза: TV-сериалы смотрят охотнее, чем OVA.*
    *   `Episodes` (серии), `Main_Genre` (главный жанр), `Main_Studio` (студия), `Year` (год).
    
    **Исключенные признаки:** `Popularity` и `Rank`, так как они математически вычисляются на основе `Members`. Оставлять их в модели — это "утечка данных" (Data Leakage).
    """)

# --- ПОДГОТОВКА МОДЕЛИ ---
features = ['Score', 'Scored By', 'Favorites', 'Episodes', 'Year', 'Type', 'Source', 'Rating', 'Main_Genre', 'Main_Studio']
target = 'Members'

X = df[features]
y = df[target]
y_log = np.log1p(y) # Логарифмируем, так как разброс огромный

X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)

cat_features = ['Type', 'Source', 'Rating', 'Main_Genre', 'Main_Studio']
num_features = ['Score', 'Scored By', 'Favorites', 'Episodes', 'Year']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])

with st.spinner("Обучение модели (Random Forest)..."):
    model.fit(X_train, y_train)
    y_pred_log = model.predict(X_test)

y_pred = np.expm1(y_pred_log)
y_test_real = np.expm1(y_test)

# --- ВКЛАДКА 3: МОДЕЛЬ ---
with tab3:
    st.header("Выбор и обучение модели")
    st.write("""
    Выбран **Random Forest Regressor**. Он отлично улавливает нелинейные зависимости, устойчив к выбросам и не требует сложного масштабирования.
    Так как `Members` меняется от 10 до миллионов, мы применили **логарифмирование** к целевой переменной.
    """)
    
    st.subheader("Попробуй предсказать сам! 🎮")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        in_score = st.slider("Оценка (Score):", 1.0, 10.0, 7.5)
        in_scored = st.number_input("Сколько человек оценило (Scored By):", 100, 500000, 10000)
    with col_b:
        in_favs = st.number_input("В избранном (Favorites):", 10, 100000, 500)
        in_eps = st.number_input("Количество серий:", 1, 1000, 12)
    with col_c:
        in_type = st.selectbox("Тип:", df['Type'].unique())
        in_studio = st.selectbox("Студия:", df['Main_Studio'].unique())
        
    if st.button("Предсказать популярность 🚀"):
        input_df = pd.DataFrame({
            'Score': [in_score], 'Scored By': [in_scored], 'Favorites': [in_favs],
            'Episodes': [in_eps], 'Year': [2024], 'Type': [in_type],
            'Source': ['Original'], 'Rating': ['PG-13'], 'Main_Genre': ['Action'],
            'Main_Studio': [in_studio]
        })
        pred_log = model.predict(input_df)[0]
        pred_members = int(np.expm1(pred_log))
        st.success(f"🎉 Прогнозируемое количество зрителей: **{pred_members:,} человек**")

# --- ВКЛАДКА 4: ОЦЕНКА ---
with tab4:
    st.header("Метрики оценки качества модели")
    mae = mean_absolute_error(y_test_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_real, y_pred))
    r2 = r2_score(y_test_real, y_pred)
    
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("MAE (Средняя абс. ошибка)", f"{mae:,.0f}")
    col_m2.metric("RMSE (Квадратичная ошибка)", f"{rmse:,.0f}")
    col_m3.metric("R² (Коэффициент детерминации)", f"{r2:.3f}")
    
    st.info("**MAE** показывает, на сколько человек в среднем ошибается модель. **R²** показывает, какой процент вариации данных объясняет модель (чем ближе к 1, тем лучше).")

# --- ВКЛАДКА 5: ИНТЕРПРЕТАЦИЯ ---
with tab5:
    st.header("Интерпретация модели")
    
    rf_model = model.named_steps['regressor']
    ohe = model.named_steps['preprocessor'].named_transformers_['cat']
    cat_feature_names = ohe.get_feature_names_out(cat_features)
    all_feature_names = num_features + list(cat_feature_names)
    
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[-15:]
    
    fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
    ax_imp.barh(range(len(indices)), importances[indices], color='teal', align='center')
    ax_imp.set_yticks(range(len(indices)))
    ax_imp.set_yticklabels([all_feature_names[i] for i in indices])
    ax_imp.set_xlabel('Относительная важность')
    ax_imp.set_title('Топ-15 факторов, влияющих на Members')
    st.pyplot(fig_imp)
