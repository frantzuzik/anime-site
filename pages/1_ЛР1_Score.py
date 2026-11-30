import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import utils
from scipy.stats import pearsonr, spearmanr

st.title("📊 ЛР 1: Предсказание рейтинга (Score)")

# Загружаем данные
df = utils.load_raw_data()

# Подготавливаем данные для исследования Score
df_score = utils.prepare_score_data(df)

st.write("Размер исходного датасета:", df.shape)
st.write("Размер выборки Score:", df_score.shape)

st.write("Статистика Score:")
st.write(df_score['Score'].describe())

# Создаём вкладки
tab_iad, tab_factors, tab_model, tab_evaluation, tab_interpretation = st.tabs([
    "ИАД",
    "Факторы и гипотезы",
    "Модель",
    "Оценка",
    "Интерпретация"
])
plt.figure(figsize=(10, 5))

sns.histplot(
    data=df_score,
    x='Score',
    bins=30,
    kde=True
)

plt.title('Распределение оценок аниме')
plt.xlabel('Оценка (Score)')
plt.ylabel('Количество аниме')

plt.grid(axis='y', alpha=0.3)
plt.show()

with tab_iad:
    st.header("Интеллектуальный анализ данных")
    
    st.subheader("Целевая переменная Score")
    
    # Строим график
    fig, ax = plt.subplots(figsize=(10, 5))
    
    sns.histplot(
        data=df_score,
        x='Score',
        bins=30,
        kde=True,
        ax=ax
    )
    
    ax.set_title('Распределение оценок аниме')
    ax.set_xlabel('Оценка (Score)')
    ax.set_ylabel('Количество аниме')
    
    ax.grid(axis='y', alpha=0.3)
    
    # Выводим график в Streamlit
    st.pyplot(fig)
    
    plt.close(fig)
    
    # Интерпретация графика
    st.markdown("""
    Наибольшая частота наблюдается примерно в диапазоне 6,2–6,5 балла.

    Основная масса оценок сосредоточена в диапазоне примерно 5,5–7,5.

    Оценки ниже 4 встречаются крайне редко.
    """)
    
    with st.expander("Фактор Episodes"):
        st.subheader("Количество эпизодов")
        
        # Преобразуем количество эпизодов в числовой формат
        episodes_numeric = pd.to_numeric(
            df_score['Episodes'].replace(
                ['UNKNOWN', 'Unknown', 'Not available'],
                np.nan
            ),
            errors='coerce'
        )
        
        # Создаём выборку с новым числовым столбцом
        df_episodes = df_score.assign(
            Episodes_num=episodes_numeric
        )
        
        # Статистика
        st.write("Количество пропусков:",
                 df_episodes['Episodes_num'].isna().sum())
        
        st.write(
            df_episodes['Episodes_num'].describe()
        )
        
        # Убираем записи без количества эпизодов
        df_episodes = df_episodes.dropna(
            subset=['Episodes_num', 'Score']
        ).copy()

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Средний рейтинг",
        f"{df_score['Score'].mean():.2f}"
    )

with col2:
    st.metric(
        "Медианный рейтинг",
        f"{df_score['Score'].median():.2f}"
    )