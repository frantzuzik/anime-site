
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path


# ==========================================
# ПОИСК И ЗАГРУЗКА ДАТАСЕТА
# ==========================================

def get_dataset_path():
    project_dir = Path(__file__).resolve().parent

    possible_names = [
        "anime-dataset2026.csv",
        "anime-dataset-2026.csv"
    ]

    for name in possible_names:
        path = project_dir / "data" / name

        if path.exists():
            return path

    raise FileNotFoundError(
        "Не удалось найти CSV-файл в папке data. "
        "Проверьте название датасета."
    )


@st.cache_data
def load_raw_data():
    path = get_dataset_path()
    return pd.read_csv(path)


# ==========================================
# ФУНКЦИИ ЛР1 — SCORE
# ==========================================

def prepare_score_data(df):
    df_score = df.copy()

    df_score["Score"] = pd.to_numeric(
        df_score["Score"].replace(
            ["UNKNOWN", "Unknown"],
            np.nan
        ),
        errors="coerce"
    )

    df_score = df_score.dropna(
        subset=["Score"]
    ).copy()

    return df_score


# ==========================================
# ФУНКЦИИ ЛР2 — MEMBERS
# ==========================================

@st.cache_data
def load_and_clean_data():
    path = get_dataset_path()
    df = pd.read_csv(path)

    df["Members"] = pd.to_numeric(
        df["Members"],
        errors="coerce"
    )

    df["Score"] = pd.to_numeric(
        df["Score"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Members", "Score", "Type"]
    )

    df = df[df["Type"] != "UNKNOWN"].copy()

    df["Episodes"] = pd.to_numeric(
        df["Episodes"],
        errors="coerce"
    )

    df["Episodes"] = df["Episodes"].fillna(
        df["Episodes"].median()
    )

    df["Year"] = (
        df["Premiered"]
        .astype(str)
        .str.extract(r"(\d{4})")
        .astype(float)
        .fillna(2010)
    )

    df["Main_Genre"] = (
        df["Genres"]
        .astype(str)
        .apply(lambda x: x.split(",")[0].strip())
    )

    df["Main_Studio"] = (
        df["Studios"]
        .astype(str)
        .apply(lambda x: x.split(",")[0].strip())
    )

    df = df[df["Members"] < 1500000]

    return df
