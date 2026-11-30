import pandas as pd
import numpy as np
import streamlit as st

@st.cache_data # Кэшируем данные, чтобы сайт работал быстро
def load_and_clean_data(filepath='data/anime-dataset-2026.csv'):
    df = pd.read_csv(filepath)
    
    # Очистка
    df['Members'] = pd.to_numeric(df['Members'], errors='coerce')
    df['Score'] = pd.to_numeric(df['Score'], errors='coerce')
    df = df.dropna(subset=['Members', 'Score', 'Type'])
    df = df[df['Type'] != 'UNKNOWN']
    
    # Извлечение признаков
    df['Episodes'] = pd.to_numeric(df['Episodes'], errors='coerce').fillna(df['Episodes'].median())
    df['Year'] = df['Premiered'].str.extract(r'(\d{4})').astype(float).fillna(2010)
    
    # Главные категории
    df['Main_Genre'] = df['Genres'].astype(str).apply(lambda x: x.split(',')[0].strip())
    df['Main_Studio'] = df['Studios'].astype(str).apply(lambda x: x.split(',')[0].strip())
    
    # Убираем жесткие выбросы для обучения
    df = df[df['Members'] < 1500000]
    return df
