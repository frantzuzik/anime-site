import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path

# ==========================================
# ФУНКЦИИ УЧАСТНИКА 1 (Для предсказания Score)
# ==========================================

# Загрузка исходного датасета
@st.cache_data
def load_raw_data(filepath=None):
    if filepath is None:
        project_dir = Path(__file__).resolve().parent
        candidates = [
            project_dir / 'data' / 'anime-dataset-2026.csv',
            project_dir / 'anime-dataset-2026.csv',
        ]
        filepath = next((path for path in candidates if path.exists()), candidates[0])
    return pd.read_csv(filepath)

# Подготовка данных для анализа Score
def prepare_score_data(df):
    df_score = df.copy()

    # Убираем некорректные значения Score
    df_score['Score'] = pd.to_numeric(
        df_score['Score'].replace(
            ['UNKNOWN', 'Unknown'],
            np.nan
        ),
        errors='coerce'
    )

    # Удаляем записи без рейтинга
    df_score = df_score.dropna(subset=['Score']).copy()
    return df_score

# ==========================================
# ФУНКЦИИ УЧАСТНИКА 2 (Твои, для предсказания Members)
# ==========================================

@st.cache_data # Кэшируем данные, чтобы сайт работал быстро
def load_and_clean_data(filepath='data/anime-dataset-2026.csv'):
    df = pd.read_csv(filepath)
    
    # Очистка (исправлено, чтобы не было ошибки median)
    df['Members'] = pd.to_numeric(df['Members'], errors='coerce')
    df['Score'] = pd.to_numeric(df['Score'], errors='coerce')
    df = df.dropna(subset=['Members', 'Score', 'Type'])
    df = df[df['Type'] != 'UNKNOWN']
    
    # Извлечение признаков (ИСПРАВЛЕНО ЗДЕСЬ)
    df['Episodes'] = pd.to_numeric(df['Episodes'], errors='coerce')
    df['Episodes'] = df['Episodes'].fillna(df['Episodes'].median())
    
    df['Year'] = df['Premiered'].str.extract(r'(\d{4})').astype(float).fillna(2010)
    
    # Главные категории
    df['Main_Genre'] = df['Genres'].astype(str).apply(lambda x: x.split(',')[0].strip())
    df['Main_Studio'] = df['Studios'].astype(str).apply(lambda x: x.split(',')[0].strip())
    
    # Убираем жесткие выбросы для обучения
    df = df[df['Members'] < 1500000]
    return df
