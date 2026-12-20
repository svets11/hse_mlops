from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "sample_predictions"
DEFAULT_BASELINE_PATH = SAMPLE_DIR / "baseline_predictions.csv"
DEFAULT_NEW_PATH = SAMPLE_DIR / "new_predictions.csv"
TARGET_COL = "predicted_price"

st.set_page_config(page_title="Анализ предсказаний Airbnb", layout="wide")
st.title("Анализ предсказаний модели Airbnb")
st.caption("Сравнение базовой и новой выборок предсказанных цен на жильё")


@st.cache_data
def load_local_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def read_predictions(uploaded_file, default_path: Path, label: str) -> pd.DataFrame:
    try:
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
        else:
            if not default_path.exists():
                st.error(f"Файл по умолчанию для «{label}» не найден: {default_path.name}")
                st.stop()
            df = load_local_csv(str(default_path))
    except (ValueError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        st.error(f"Не удалось прочитать CSV ({label}): {error}")
        st.stop()

    if df.empty:
        st.warning(f"В таблице «{label}» нет строк.")
        st.stop()

    if TARGET_COL not in df.columns:
        st.error(f"В таблице «{label}» отсутствует обязательный столбец `{TARGET_COL}`.")
        st.stop()

    df = df.copy()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL])
    if df.empty:
        st.warning(f"В таблице «{label}» нет корректных числовых значений `{TARGET_COL}`.")
        st.stop()

    return df


def build_summary_table(base_series: pd.Series, new_series: pd.Series) -> pd.DataFrame:
    def stats_dict(series: pd.Series) -> dict:
        return {
            "count": float(series.count()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "min": float(series.min()),
            "25%": float(series.quantile(0.25)),
            "50%": float(series.median()),
            "75%": float(series.quantile(0.75)),
            "95%": float(series.quantile(0.95)),
            "max": float(series.max()),
        }

    summary = pd.DataFrame(
        {
            "Базовая выборка": stats_dict(base_series),
            "Новая выборка": stats_dict(new_series),
        }
    )
    summary["Изменение"] = summary["Новая выборка"] - summary["Базовая выборка"]
    return summary.round(2)


st.sidebar.header("Загрузка данных")
baseline_file = st.sidebar.file_uploader(
    "Базовая выборка (CSV)",
    type=["csv"],
    key="baseline_csv",
)
new_file = st.sidebar.file_uploader(
    "Новая выборка (CSV)",
    type=["csv"],
    key="new_csv",
)

base_df = read_predictions(baseline_file, DEFAULT_BASELINE_PATH, "Базовая выборка")
new_df = read_predictions(new_file, DEFAULT_NEW_PATH, "Новая выборка")

if "room_type" in new_df.columns or "room_type" in base_df.columns:
    st.sidebar.header("Фильтры")
    room_values = set()
    if "room_type" in base_df.columns:
        room_values.update(base_df["room_type"].dropna().astype(str).unique().tolist())
    if "room_type" in new_df.columns:
        room_values.update(new_df["room_type"].dropna().astype(str).unique().tolist())
    all_room_types = sorted(room_values)
    selected_rooms = st.sidebar.multiselect(
        "Тип жилья (room_type)",
        options=all_room_types,
        default=all_room_types,
    )
    if not selected_rooms:
        st.warning("Выберите хотя бы один тип жилья в боковой панели.")
        st.stop()
    if "room_type" in base_df.columns:
        base_df = base_df[base_df["room_type"].astype(str).isin(selected_rooms)]
    if "room_type" in new_df.columns:
        new_df = new_df[new_df["room_type"].astype(str).isin(selected_rooms)]

if base_df.empty or new_df.empty:
    st.warning("После применения фильтров в одной из выборок не осталось строк.")
    st.stop()

base_pred = base_df[TARGET_COL]
new_pred = new_df[TARGET_COL]

st.subheader("Ключевые показатели и статистики")
c1, c2, c3, c4 = st.columns(4)

count_delta = len(new_pred) - len(base_pred)
mean_delta = float(new_pred.mean() - base_pred.mean())
median_delta = float(new_pred.median() - base_pred.median())
base_std = float(base_pred.std(ddof=1)) if len(base_pred) > 1 else 0.0
new_std = float(new_pred.std(ddof=1)) if len(new_pred) > 1 else 0.0
std_delta = new_std - base_std

c1.metric("Число объектов", f"{len(new_pred)}", f"{count_delta:+d}")
c2.metric("Средняя цена", f"${new_pred.mean():.2f}", f"{mean_delta:+.2f}")
c3.metric("Медианная цена", f"${new_pred.median():.2f}", f"{median_delta:+.2f}")
c4.metric("Стандартное отклонение", f"${new_std:.2f}", f"{std_delta:+.2f}")

summary_df = build_summary_table(base_pred, new_pred)
st.dataframe(summary_df, width="stretch")

st.subheader("Визуализация предсказаний")
tab_dist, tab_room, tab_extra = st.tabs(
    [
        "Распределение предсказаний",
        "Средняя цена по типу жилья",
        "Районы и вместимость",
    ]
)

with tab_dist:
    combined_min = float(min(base_pred.min(), new_pred.min()))
    combined_max = float(max(base_pred.max(), new_pred.max()))
    if combined_min == combined_max:
        bins = [combined_min - 1.0, combined_max + 1.0]
    else:
        bins = np.linspace(combined_min, combined_max, 11).round(1).tolist()
        bins[0] = combined_min - 0.01
        bins[-1] = combined_max + 0.01

    hist = pd.DataFrame(
        {
            "Базовая выборка": pd.cut(
                base_pred, bins=bins, include_lowest=True
            ).value_counts(normalize=True, sort=False),
            "Новая выборка": pd.cut(
                new_pred, bins=bins, include_lowest=True
            ).value_counts(normalize=True, sort=False),
        }
    )
    hist.index = hist.index.astype(str)
    st.caption("Доля объектов в каждом ценовом интервале (общие бины)")
    st.bar_chart(hist, stack=False)

with tab_room:
    if "room_type" in base_df.columns and "room_type" in new_df.columns:
        room_comparison = pd.DataFrame(
            {
                "Базовая выборка": base_df.groupby("room_type")[TARGET_COL].mean(),
                "Новая выборка": new_df.groupby("room_type")[TARGET_COL].mean(),
            }
        ).round(2)
        st.caption("Средняя предсказанная цена по типу жилья")
        st.bar_chart(room_comparison, stack=False)
    else:
        st.info("Для сравнения по типам жилья в обеих таблицах нужен столбец `room_type`.")

with tab_extra:
    has_neighbourhood = "neighbourhood_cleansed" in new_df.columns
    has_accommodates = "accommodates" in new_df.columns

    if has_neighbourhood:
        top_neighbourhoods = (
            new_df.groupby("neighbourhood_cleansed")[TARGET_COL]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .index
        )
        neighbourhood_chart = pd.DataFrame(
            {
                "Новая выборка": new_df[
                    new_df["neighbourhood_cleansed"].isin(top_neighbourhoods)
                ]
                .groupby("neighbourhood_cleansed")[TARGET_COL]
                .mean(),
            }
        )
        if "neighbourhood_cleansed" in base_df.columns:
            neighbourhood_chart["Базовая выборка"] = (
                base_df[base_df["neighbourhood_cleansed"].isin(top_neighbourhoods)]
                .groupby("neighbourhood_cleansed")[TARGET_COL]
                .mean()
            )
        neighbourhood_chart = neighbourhood_chart.reindex(top_neighbourhoods).round(2)
        st.caption("Топ-10 районов новой выборки по средней предсказанной цене")
        st.bar_chart(neighbourhood_chart, stack=False)

    if has_accommodates:
        st.caption("Зависимость предсказанной цены от вместимости (новая выборка)")
        scatter_color = "room_type" if "room_type" in new_df.columns else None
        st.scatter_chart(
            new_df,
            x="accommodates",
            y=TARGET_COL,
            color=scatter_color,
        )

    if not has_neighbourhood and not has_accommodates:
        st.info(
            "Добавьте столбцы `neighbourhood_cleansed` или `accommodates` для дополнительных графиков."
        )

st.subheader("Предпросмотр новой выборки и экспорт")
st.dataframe(new_df.head(50), width="stretch")
st.download_button(
    label="Скачать отфильтрованную новую выборку (CSV)",
    data=new_df.to_csv(index=False).encode("utf-8"),
    file_name="filtered_predictions.csv",
    mime="text/csv",
)
