from pathlib import Path

import streamlit as st


st.set_page_config(
    page_title="Anime ML Project",
    page_icon="🎌",
    layout="wide",
)


PROJECT_DIR = Path(__file__).resolve().parent


def home_page():
    st.title("🎌 Предсказание характеристик аниме")
    st.markdown(
        """
        ### Добро пожаловать в проект по машинному обучению!

        **Датасет:** `anime-dataset-2026.csv` — информация об аниме:
        оценки, жанры, студии, аудитория и другие характеристики.

        **Участники команды:**
        - **Участник 1:** исследование и предсказание рейтинга аниме (`Score`).
        - **Участник 2:** машинное обучение и предсказание характеристик аниме (`Members`).

        Выберите лабораторную работу в меню слева.
        """
    )
    st.info("Откройте ЛР1 или ЛР2 через меню навигации слева.")
    st.image(
        "https://cdn.myanimelist.net/images/anime/10/18793.jpg",
        width=300,
        caption="Monster — пример аниме из датасета",
    )


pages = {
    "Проект": [
        st.Page(home_page, title="Главная", icon="🎌", default=True),
    ],
    "Лабораторные работы": [
        st.Page(
            str(PROJECT_DIR / "1_ЛР1_Score.py"),
            title="ЛР1 — Предсказание рейтинга (Score)",
            icon="📊",
        ),
        st.Page(
            str(PROJECT_DIR / "2_ЛР2_Members.py"),
            title="ЛР2 — Машинное обучение (Members)",
            icon="🤖",
        ),
    ],
}

navigation = st.navigation(pages)
navigation.run()
