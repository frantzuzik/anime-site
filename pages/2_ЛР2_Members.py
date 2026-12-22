import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

st.title("🤖 ЛР 2: Машинное обучение (Участник 2)")

# ==========================================
# БОКОВАЯ ПАНЕЛЬ: ЗАГРУЗКА И НАСТРОЙКИ
# ==========================================
st.sidebar.header("📁 Загрузка данных")
uploaded_file = st.sidebar.file_uploader("Загрузите датасет (CSV)", type="csv")

# Если файл загружен - читаем его, иначе пробуем локальный
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        project_dir = Path(__file__).resolve().parent
        candidates = [
            project_dir / 'data' / 'anime-dataset-2026.csv',
            project_dir / 'anime-dataset-2026.csv',
        ]
        dataset_path = next((path for path in candidates if path.exists()), candidates[0])
        df = pd.read_csv(dataset_path)
        st.sidebar.info("Используется локальный датасет.")
    except:
        st.sidebar.error("Файл не найден. Загрузите CSV.")
        st.stop()

st.sidebar.header("⚙️ Настройки задачи")
task_type = st.sidebar.radio("Тип задачи:", ["Регрессия", "Классификация"])

# Выбор целевой переменной
default_target = 'Members' if task_type == "Регрессия" else 'Type'
# Ищем колонку по умолчанию, если её нет - берем первую
idx = df.columns.get_loc(default_target) if default_target in df.columns else 0
target_col = st.sidebar.selectbox("Целевая переменная (Y):", df.columns, index=idx)

# Размер тестовой выборки
test_size = st.sidebar.slider("Размер тестовой выборки (%):", 10, 50, 20) / 100.0


# ==========================================
# ПОДГОТОВКА ДАННЫХ
# ==========================================
df = df.copy()

# Чистим пропуски и 'UNKNOWN' в целевой переменной
df = df.dropna(subset=[target_col])
df = df[df[target_col] != 'UNKNOWN']

# Если выбрана КЛАССИФИКАЦИЯ, а цель числовая (например, Score) -> бинаризуем по медиане
if task_type == "Классификация" and df[target_col].dtype in ['int64', 'float64']:
    median_val = df[target_col].median()
    df[target_col] = (df[target_col] > median_val).astype(int)
    st.sidebar.success(f"Цель {target_col} бинаризована: 0 (<= {median_val:.0f}), 1 (> {median_val:.0f})")

# Автоматическое разделение на числовые и категориальные факторы (X)
X = df.drop(columns=[target_col])
y = df[target_col]

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

st.sidebar.write(f"**Признаки:** {len(num_cols)} числовых, {len(cat_cols)} категориальных")

# Очистка X от мусора (заполняем пропуски, чтобы модели не падали)
X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X[cat_cols] = X[cat_cols].fillna('UNKNOWN')

# Создаем 5 вкладок
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 ИАД", "💡 Факторы", "⚙️ Модель", "🎯 Оценка", "🧠 Интерпретация"])

# ==========================================
# ВКЛАДКА 1: ИАД
# ==========================================
with tab1:
    st.header("Исследовательский анализ данных (ИАД)")
    
    if task_type == "Классификация":
        class_counts = y.value_counts(normalize=True)
        st.subheader("Распределение классов")
        
        col1, col2 = st.columns(2)
        with col1:
            fig_cls, ax_cls = plt.subplots(figsize=(6, 4))
            sns.countplot(x=y, ax=ax_cls)
            st.pyplot(fig_cls)
            
        with col2:
            if len(class_counts) == 2:
                st.info("**Тип задачи:** Бинарная классификация")
            else:
                st.info(f"**Тип задачи:** Многоклассовая классификация ({len(class_counts)} классов)")
                
            if min(class_counts) < 0.2:
                st.warning("⚠️ **Обнаружен дисбаланс классов!** Accuracy не будет объективной метрикой. Смотрите на F1-score, Precision и Recall.")
            else:
                st.success("✅ Дисбаланса классов не обнаружено (все классы > 20%).")
    else:
        st.subheader("Распределение целевой переменной")
        fig_reg, ax_reg = plt.subplots(figsize=(8, 4))
        sns.histplot(y, bins=50, kde=True, color='crimson', ax=ax_reg)
        ax_reg.set_title(f"Распределение {target_col}")
        st.pyplot(fig_reg)

# ==========================================
# ВКЛАДКА 2: ФАКТОРЫ
# ==========================================
with tab2:
    st.header("Факторы и гипотезы")
    st.write("Приложение автоматически определило типы данных:")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Числовые факторы (X):**")
        st.write(num_cols)
    with col_b:
        st.write("**Категориальные факторы (X):**")
        st.write(cat_cols)
        
    st.markdown("""
    **Исключенные признаки:** Целевая переменная исключена из списка X. 
    Остальные признаки участвуют в обучении. Категориальные признаки будут закодированы через One-Hot Encoding.
    """)

# ==========================================
# ПОДГОТОВКА МОДЕЛИ И РАЗДЕЛЕНИЕ ВЫБОРКИ
# ==========================================
# Стратификация (чтобы в тестовой выборке были все классы)
stratify_param = y if task_type == "Классификация" else None
try:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify_param)
    st.toast("Выборки разделены со стратификацией (все классы сохранены).")
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    st.toast("Внимание: Стратификация невозможна (мало данных), разделено случайно.")

# Препроцессор (Масштабирование чисел и One-Hot для категорий)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ], remainder='passthrough')

# ==========================================
# ВКЛАДКА 3: МОДЕЛЬ
# ==========================================
with tab3:
    st.header("Выбор и обучение модели")
    
    if task_type == "Регрессия":
        algo = st.selectbox("Алгоритм:", ["Random Forest (Случайный лес)", "Линейная регрессия"])
        if algo == "Random Forest (Случайный лес)":
            model = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])
        else:
            model = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())])
            
    else:
        algo = st.selectbox("Алгоритм:", ["Логистическая регрессия", "Дерево решений"])
        if algo == "Логистическая регрессия":
            model = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
        else:
            model = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', DecisionTreeClassifier(max_depth=5, random_state=42))])
            
        # Ползунок порога
        threshold = st.slider("Порог вероятности (Threshold):", 0.0, 1.0, 0.5, help="Если вероятность больше порога, объект относится к классу 1 (или основному).")

    # Обучение
    with st.spinner("Обучение модели..."):
        model.fit(X_train, y_train)
        
        if task_type == "Регрессия":
            y_pred = model.predict(X_test)
        else:
            y_proba = model.predict_proba(X_test)
            # Бинарная или многоклассовая классификация?
            if len(np.unique(y)) == 2:
                # Используем порог для бинарной
                y_pred = (y_proba[:, 1] >= threshold).astype(int)
            else:
                # Для мультикласса порог не применяется, берем максимальную вероятность
                y_pred = np.argmax(y_proba, axis=1)
        st.success("Модель успешно обучена!")

# ==========================================
# ВКЛАДКА 4: ОЦЕНКА
# ==========================================
with tab4:
    st.header("Метрики оценки качества")
    
    if task_type == "Регрессия":
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("MAE (Средняя абс. ошибка)", f"{mae:,.2f}")
        col_m2.metric("RMSE (Квадратичная ошибка)", f"{rmse:,.2f}")
        col_m3.metric("R² (Детерминация)", f"{r2:.3f}")
        
    else:
        # Выбор метрики
        metric_choice = st.selectbox("Выберите метрику для просмотра:", 
                                     ["Accuracy (Точность)", "Precision", "Recall", "F1-мера"])
        
        # Расчет метрик
        acc = accuracy_score(y_test, y_pred)
        is_binary = len(np.unique(y)) == 2
        avg_type = 'binary' if is_binary else 'macro'
        
        prec = precision_score(y_test, y_pred, average=avg_type, zero_division=0)
        rec = recall_score(y_test, y_pred, average=avg_type, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=avg_type, zero_division=0)
        
        # Доверительный интервал для Accuracy (95%)
        n = len(y_test)
        margin = 1.96 * np.sqrt((acc * (1 - acc)) / n)
        ci_lower = max(0, acc - margin)
        ci_upper = min(1, acc + margin)
        
        # Вывод выбранной метрики
        st.subheader("Результат:")
        if metric_choice == "Accuracy (Точность)":
            st.metric("Accuracy", f"{acc:.3f}")
            st.write(f"**95% Доверительный интервал:** [{ci_lower:.3f}, {ci_upper:.3f}]")
        elif metric_choice == "Precision":
            st.metric("Precision (Точность предсказания)", f"{prec:.3f}")
        elif metric_choice == "Recall":
            st.metric("Recall (Полнота)", f"{rec:.3f}")
        elif metric_choice == "F1-мера":
            st.metric("F1-Score", f"{f1:.3f}")
            
        st.divider()
        
        # Матрица ошибок
        st.subheader("Матрица ошибок (Confusion Matrix)")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        ax_cm.set_xlabel('Предсказано')
        ax_cm.set_ylabel('Реально')
        st.pyplot(fig_cm)
        
        # Вывод TP, FP и т.д. для бинарной
        if is_binary:
            tn, fp, fn, tp = cm.ravel()
            st.write(f"**TP (True Positives):** {tp} | **TN (True Negatives):** {tn}")
            st.write(f"**FP (False Positives):** {fp} | **FN (False Negatives):** {fn}")
            
        # Вероятности
        st.subheader("Вероятности принадлежности к классам (первые 10 объектов)")
        proba_df = pd.DataFrame(y_proba[:10], columns=[f"Класс {i}" for i in range(y_proba.shape[1])])
        st.dataframe(proba_df)

# ==========================================
# ВКЛАДКА 5: ИНТЕРПРЕТАЦИЯ
# ==========================================
with tab5:
    st.header("Интерпретация")
    
    if task_type == "Регрессия" and hasattr(model.named_steps['regressor'], 'feature_importances_'):
        st.write("Важность признаков (Random Forest):")
        rf_model = model.named_steps['regressor']
        ohe = model.named_steps['preprocessor'].named_transformers_['cat']
        
        try:
            cat_names = ohe.get_feature_names_out(cat_cols)
            all_names = num_cols + list(cat_names)
            importances = rf_model.feature_importances_
            
            # Топ-15
            indices = np.argsort(importances)[-15:]
            fig_imp, ax_imp = plt.subplots(figsize=(8, 5))
            ax_imp.barh(range(len(indices)), importances[indices], color='teal')
            ax_imp.set_yticks(range(len(indices)))
            ax_imp.set_yticklabels([all_names[i] for i in indices])
            st.pyplot(fig_imp)
        except:
            st.info("Не удалось извлечь важность признаков.")
            
    elif task_type == "Классификация":
        st.write("Модель классификации обучена. Интерпретацию весов можно посмотреть в матрице ошибок.")
        if hasattr(model.named_steps['classifier'], 'feature_importances_'):
             st.write("Модель (Дерево) имеет атрибут feature_importances_ (можно вывести аналогично регрессии).")
    else:
        st.info("Для линейной регрессии важность признаков можно посмотреть через абсолютные значения коэффициентов, но в данной лабораторной мы сфокусировались на матрице ошибок.")
