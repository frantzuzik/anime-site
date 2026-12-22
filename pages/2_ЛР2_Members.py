import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import utils

st.title("ЛР 2: Машинное обучение (Участник 2)")
st.caption("Интерактивный эксперимент: от подготовки данных до проверки обобщающей способности модели")

# -------------------- Данные и настройки --------------------
# Настройки размещены в основной области страницы — боковая панель не используется.
st.subheader("Настройки эксперимента")
load_col, target_col_box, task_col, test_col = st.columns([1.5, 1.5, 1.2, 1.0])
with load_col:
    uploaded_file = st.file_uploader("Датасет CSV (или локальный)", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = utils.load_raw_data()
        st.caption("Используется локальный датасет проекта.")
    except Exception as error:
        st.error(f"Не удалось загрузить локальный датасет: {error}")
        st.stop()

df = df.copy()
for numeric_candidate in ["Score", "Episodes", "Members", "Favorites", "Scored By", "Rank", "Popularity"]:
    if numeric_candidate in df.columns:
        df[numeric_candidate] = pd.to_numeric(df[numeric_candidate], errors="coerce")
if "Premiered" in df.columns:
    df["Year"] = pd.to_numeric(df["Premiered"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
if "Genres" in df.columns:
    df["Main_Genre"] = df["Genres"].fillna("UNKNOWN").astype(str).str.split(",").str[0].str.strip()
if "Studios" in df.columns:
    df["Main_Studio"] = df["Studios"].fillna("UNKNOWN").astype(str).str.split(",").str[0].str.strip()

if not len(df.columns):
    st.error("В загруженном файле нет столбцов.")
    st.stop()
with target_col_box:
    preferred_target = "Members" if "Members" in df.columns else df.columns[-1]
    target_col = st.selectbox("Целевая переменная", list(df.columns), index=list(df.columns).index(preferred_target))
with task_col:
    task_type = st.radio("Тип задачи", ["Регрессия", "Классификация"], horizontal=False)
with test_col:
    test_size = st.selectbox("Тестовая часть", [0.15, 0.20, 0.25, 0.30], index=1, format_func=lambda x: f"{int(x*100)}%")

excluded_default = {target_col, "Synopsis", "Image URL", "Name", "English name", "Other name", "anime_id", "Aired", "Producers", "Licensors", "Status", "Duration"}
feature_candidates = [c for c in df.columns if c not in excluded_default]
feature_candidates = [c for c in feature_candidates if not (df[c].dtype == "object" and df[c].nunique(dropna=True) > max(100, 0.35 * len(df)))]
if not feature_candidates:
    st.error("После исключения целевой переменной и технических полей не осталось признаков.")
    st.stop()
default_features = [c for c in ["Score", "Episodes", "Year", "Type", "Main_Genre", "Main_Studio", "Source", "Rating"] if c in feature_candidates]
if not default_features:
    default_features = feature_candidates[:min(8, len(feature_candidates))]
selected_features = st.multiselect("Признаки для обучения", feature_candidates, default=default_features)
if not selected_features:
    st.warning("Выберите хотя бы один признак.")
    st.stop()
st.caption(f"Объектов в исходной таблице: {len(df):,} · Выбрано признаков: {len(selected_features)}")

# Приведение цели и удаление строк, где ответ неизвестен.
if task_type == "Регрессия":
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).copy()
else:
    df = df.dropna(subset=[target_col]).copy()
    df = df[df[target_col].astype(str) != "UNKNOWN"].copy()
    if pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].nunique() > 10:
        median_val = df[target_col].median()
        df[target_col] = (df[target_col] > median_val).astype(int)
        st.info(f"Числовая цель разделена по медиане: порог {median_val:.2f}.")

# Ограничение размера обучающей выборки ускоряет интерактивные эксперименты.
MAX_ROWS = 12000
if len(df) > MAX_ROWS:
    df = df.sample(n=MAX_ROWS, random_state=42).copy()
    st.info(f"Для быстрого эксперимента использована воспроизводимая выборка из {MAX_ROWS:,} строк.")

X = df[selected_features].copy()
y = df[target_col].copy()
# Категориальные значения приводятся к строкам, чтобы OneHotEncoder работал устойчиво.
num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]
for c in cat_cols:
    X[c] = X[c].astype("string").fillna("UNKNOWN").astype(str)
    # Редкие категории объединяются, чтобы не создавать сотни малочисленных столбцов.
    freq = X[c].value_counts(dropna=False)
    rare_values = freq[freq < 20].index
    if len(rare_values):
        X[c] = X[c].where(~X[c].isin(rare_values), "OTHER")

st.caption(f"Объектов после очистки: {len(df):,}")
st.caption(f"Признаков: {len(selected_features)} ({len(num_cols)} числовых, {len(cat_cols)} категориальных)")

# Разделение до обучения. Импутация и масштабирование находятся внутри Pipeline,
# поэтому статистики предобработки оцениваются только на train.
stratify_param = None
if task_type == "Классификация" and y.nunique() > 1 and y.value_counts().min() >= 2:
    stratify_param = y
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify_param
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
transformers = []
if num_cols:
    transformers.append(("num", numeric_pipe, num_cols))
if cat_cols:
    transformers.append(("cat", categorical_pipe, cat_cols))
preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

# -------------------- Вкладки --------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 ИАД", "💡 Факторы", "⚙️ Модель", "🎯 Оценка", "🧠 Интерпретация", "🧪 Эксперимент"
])

with tab1:
    st.header("Исследовательский анализ данных")
    st.write(f"Целевая переменная: **{target_col}**. Тип задачи: **{task_type.lower()}**.")
    if task_type == "Классификация":
        counts = y.value_counts().sort_index()
        c1, c2 = st.columns([1, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(x=y.astype(str), order=[str(v) for v in counts.index], ax=ax)
            ax.set_xlabel("Класс")
            ax.set_ylabel("Количество объектов")
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            st.dataframe(pd.DataFrame({"Количество": counts, "Доля": y.value_counts(normalize=True).sort_index()}))
            if y.value_counts(normalize=True).min() < 0.2:
                st.warning("Обнаружен дисбаланс классов: дополнительно смотрите Precision, Recall и F1.")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(y, bins=40, kde=True, ax=ax)
        ax.set_title(f"Распределение {target_col}")
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Первые строки используемых данных")
    st.dataframe(df[[target_col] + selected_features].head(10), use_container_width=True)

with tab2:
    st.header("Факторы и гипотезы")
    st.write("**Числовые признаки:**", num_cols)
    st.write("**Категориальные признаки:**", cat_cols)
    st.info("Целевая переменная исключена из X. Свободный текст, URL и высококардинальные поля по умолчанию не включаются, чтобы не раздувать число признаков и не создавать случайные запоминания отдельных объектов.")
    st.markdown("Для Members можно проверить гипотезы о связи популярности с рейтингом, типом, числом эпизодов, годом премьеры, жанром и студией. Важность признака сама по себе не доказывает причинность.")

with tab3:
    st.header("Выбор и обучение модели")
    if task_type == "Регрессия":
        algo = st.selectbox("Алгоритм", ["Random Forest", "Линейная регрессия"])
        if algo == "Random Forest":
            estimator = RandomForestRegressor(n_estimators=60, max_depth=12, random_state=42, min_samples_leaf=3, n_jobs=-1)
        else:
            estimator = LinearRegression()
        model = Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])
    else:
        algo = st.selectbox("Алгоритм", ["Логистическая регрессия", "Дерево решений"])
        if algo == "Логистическая регрессия":
            estimator = LogisticRegression(max_iter=1500, random_state=42)
        else:
            estimator = DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=42)
        model = Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])
        threshold = st.slider("Порог вероятности положительного класса", 0.05, 0.95, 0.50, 0.05)

    if st.button("▶ Обучить выбранную модель", type="primary"):
        with st.spinner("Обучение модели..."):
            model.fit(X_train, y_train)
            if task_type == "Регрессия":
                y_pred = model.predict(X_test)
                y_proba = None
            else:
                y_proba = model.predict_proba(X_test)
                if len(model.classes_) == 2 and set(model.classes_) == {0, 1}:
                    y_pred = (y_proba[:, 1] >= threshold).astype(int)
                else:
                    y_pred = model.classes_[np.argmax(y_proba, axis=1)]
        st.session_state["anime_ml_result"] = (model, y_pred, y_proba, target_col, task_type, algo, test_size, selected_features)
    result = st.session_state.get("anime_ml_result")
    if result and result[3] == target_col and result[4] == task_type and result[6] == test_size and result[7] == selected_features:
        model, y_pred, y_proba, _, _, saved_algo, _, _ = result
        st.success("Модель обучена. Оценка выполняется на отложенной тестовой выборке.")
        st.write(f"Алгоритм: **{saved_algo}**. Обучающих объектов: **{len(X_train):,}**, тестовых: **{len(X_test):,}**.")
    else:
        st.info("Настройте параметры и нажмите «Обучить выбранную модель». После обучения появятся результаты во вкладках «Оценка» и «Интерпретация».")

with tab4:
    result = st.session_state.get("anime_ml_result")
    if not result or result[3] != target_col or result[4] != task_type or result[6] != test_size or result[7] != selected_features:
        st.info("Сначала обучите модель во вкладке «Модель».")
    else:
        model, y_pred, y_proba, _, _, algo, _, _ = result
        st.header("Оценка качества")
        if task_type == "Регрессия":
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE", f"{mae:,.2f}")
            c2.metric("RMSE", f"{rmse:,.2f}")
            c3.metric("R²", f"{r2:.3f}")
            st.caption("MAE и RMSE измеряются в единицах целевой переменной; R² сравнивает модель с базовым прогнозом средним.")
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.scatter(y_test, y_pred, alpha=0.35)
            ax.set_xlabel("Фактическое значение")
            ax.set_ylabel("Прогноз")
            ax.set_title("Фактические значения и прогноз модели")
            st.pyplot(fig)
            plt.close(fig)
        else:
            labels = model.classes_
            avg = "binary" if len(labels) == 2 and set(labels) == {0, 1} else "macro"
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
            rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
            f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{acc:.3f}")
            c2.metric("Precision", f"{prec:.3f}")
            c3.metric("Recall", f"{rec:.3f}")
            c4.metric("F1", f"{f1:.3f}")
            cm = confusion_matrix(y_test, y_pred, labels=labels)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
            ax.set_xlabel("Предсказано")
            ax.set_ylabel("Реально")
            st.pyplot(fig)
            plt.close(fig)
            if len(labels) == 2:
                st.write("Порог влияет на компромисс Precision и Recall: более высокий порог обычно уменьшает число положительных прогнозов.")
            st.dataframe(pd.DataFrame(y_proba[:10], columns=[f"P({c})" for c in labels]))
with tab5:
    result = st.session_state.get("anime_ml_result")
    if not result or result[3] != target_col or result[4] != task_type or result[6] != test_size or result[7] != selected_features:
        st.info("Сначала обучите модель во вкладке «Модель».")
    else:
        model, y_pred, y_proba, _, _, algo, _, _ = result
        st.header("Интерпретация")
        fitted = model.named_steps["regressor"] if task_type == "Регрессия" else model.named_steps["classifier"]
        if hasattr(fitted, "feature_importances_"):
            try:
                names = model.named_steps["preprocessor"].get_feature_names_out()
                importances = fitted.feature_importances_
                order = np.argsort(importances)[-15:]
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.barh(np.array(names)[order], importances[order])
                ax.set_title("Топ признаков по важности")
                st.pyplot(fig)
                plt.close(fig)
                st.caption("Важность показывает вклад в работу конкретной модели, а не причинно-следственное влияние на популярность.")
            except Exception as error:
                st.info(f"Не удалось вывести важность признаков: {error}")
        elif hasattr(fitted, "coef_"):
            st.write("Линейная модель: коэффициенты доступны после обучения. Их знак показывает направление связи при прочих равных, а масштаб зависит от предобработки.")
            names = model.named_steps["preprocessor"].get_feature_names_out()
            coefs = np.ravel(fitted.coef_) if np.asarray(fitted.coef_).ndim == 1 else np.mean(np.abs(fitted.coef_), axis=0)
            coef_df = pd.DataFrame({"Признак": names, "Коэффициент": coefs}).sort_values("Коэффициент", key=lambda s: s.abs(), ascending=False)
            st.dataframe(coef_df.head(15), use_container_width=True)
        else:
            st.info("Для выбранной модели отдельная таблица коэффициентов не предусмотрена.")
with tab6:
    st.header("🧪 Эксперимент: где модель недообучается, а где переобучается?")
    st.markdown("Изменяем сложность дерева решений и сравниваем качество на обучающей и тестовой выборках. Это позволяет увидеть не только итоговую метрику, но и разрыв между запоминанием train и обобщением на новых объектах.")
    st.info("Экспериментальная модель — отдельное дерево решений. Она не заменяет выбранную выше модель, а используется для демонстрации влияния глубины.")
    depth_options = [1, 2, 3, 5, 8, 12, None]
    rows = []
    for depth in depth_options:
        if task_type == "Регрессия":
            exp_estimator = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=42)
            exp_model = Pipeline([("preprocessor", preprocessor), ("tree", exp_estimator)])
            exp_model.fit(X_train, y_train)
            train_score = r2_score(y_train, exp_model.predict(X_train))
            test_score = r2_score(y_test, exp_model.predict(X_test))
            metric_name = "R²"
        else:
            exp_estimator = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=42)
            exp_model = Pipeline([("preprocessor", preprocessor), ("tree", exp_estimator)])
            exp_model.fit(X_train, y_train)
            train_score = f1_score(y_train, exp_model.predict(X_train), average="macro", zero_division=0)
            test_score = f1_score(y_test, exp_model.predict(X_test), average="macro", zero_division=0)
            metric_name = "F1 macro"
        rows.append({"Глубина дерева": "без ограничения" if depth is None else depth, "Train": train_score, "Test": test_score, "Разрыв": train_score - test_score})
    exp_df = pd.DataFrame(rows)
    st.subheader(f"Сравнение по метрике {metric_name}")
    st.dataframe(exp_df.style.format({"Train": "{:.3f}", "Test": "{:.3f}", "Разрыв": "{:.3f}"}), use_container_width=True)
    chart_df = exp_df.copy()
    chart_df["Глубина дерева"] = chart_df["Глубина дерева"].astype(str)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(chart_df["Глубина дерева"], chart_df["Train"], marker="o", label="Train")
    ax.plot(chart_df["Глубина дерева"], chart_df["Test"], marker="o", label="Test")
    ax.set_xlabel("Максимальная глубина дерева")
    ax.set_ylabel(metric_name)
    ax.set_title("Сложность модели и обобщающая способность")
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)
    best_idx = int(exp_df["Test"].idxmax())
    best_row = exp_df.loc[best_idx]
    st.success(f"Лучшее тестовое качество в этом эксперименте: глубина {best_row['Глубина дерева']} — {best_row['Test']:.3f}.")
    st.markdown("**Как читать результат:** если Train и Test оба низкие — модель недообучается; если Train заметно выше Test — модель переобучается. Выбирать нужно не самое сложное дерево, а вариант с лучшим качеством на данных, не участвовавших в обучении.")
    st.caption("Для воспроизводимости используется random_state=42 и одинаковое train/test-разбиение для всех глубин.")
