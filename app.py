
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="Anime ML Project",
    page_icon="🎌",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent


def home_page():
    st.title("🎌 Предсказание характеристик аниме")

    st.markdown("""
    ### Добро пожаловать в проект по машинному обучению!

    **Датасет:** `anime-dataset2026.csv`

    Информация об аниме: оценки, жанры, студии,
    популярность и другие характеристики.

    **Участники команды:**
    - **Участник 1:** исследование и предсказание рейтинга аниме (Score).
    - **Участник 2:** машинное обучение и предсказание характеристик аниме (Members).

    Используйте меню слева для перехода к лабораторным работам.
    """)

    st.info("Выберите ЛР1 или ЛР2 в меню навигации.")

    st.image(
        "https://cdn.myanimelist.net/images/anime/10/18793.jpg",
        width=300,
        caption="Monster — пример аниме из датасета"
    )


pages = {
    "Главная": [
        st.Page(
            home_page,
            title="Главная",
            icon="🎌",
            default=True
        )
    ],
    "Лабораторные работы": [
        st.Page(
            str(PROJECT_DIR / "pages" / "1_ЛР1_Score.py"),
            title="ЛР1 — Предсказание рейтинга",
            icon="📊"
        ),
        st.Page(
            str(PROJECT_DIR / "pages" / "2_ЛР2_Members.py"),
            title="ЛР2 — Машинное обучение",
            icon="🤖"
        )
    ]
}

st.navigation(pages).run()
