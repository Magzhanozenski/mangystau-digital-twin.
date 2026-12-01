"""Страницы приложения (шаг 5.1). Главный файл — app/streamlit_app.py; расчёт — twin/day.py через app/compute.py.
Каждая страница — функция без аргументов; параметры суток — в st.session_state["ctx"] (боковая панель)."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute as C  # noqa: E402
from compute import D  # noqa: E402

VARS = {"T_c": ("Температура", "°C"), "wind_ms": ("Ветер", "м/с"), "solar_wm2": ("Солнечная радиация", "Вт/м²")}
SRC = "🟢 источник"
ASM = "🟠 допущение"


# ---------------- общие элементы ----------------
def sidebar() -> dict:
    st.sidebar.title("⚡ Мангистау")
    st.sidebar.caption("Прототип цифрового двойника сети 110–220 кВ. Данные сети — по открытым источникам, "
                       "многое — допущения (страница «О модели»).")
    src = st.sidebar.radio("Прогноз погоды", ["archive", "live"], key="source",
                           format_func=lambda s: "Архив (любые сутки)" if s == "archive" else "Завтра (Open-Meteo)",
                           help="Архив — прогноз, выпущенный накануне (20.01.2024–31.12.2025); для него есть и "
                                "фактическая погода ERA5, с которой можно сравнить. «Завтра» — текущий прогноз, нужен "
                                "интернет.")
    if src == "archive":
        d = st.sidebar.date_input("Сутки", value=date(2025, 7, 12), min_value=D.ARCHIVE_FIRST,
                                  max_value=D.ARCHIVE_LAST, format="DD.MM.YYYY", key="day")
    else:
        d = D.tomorrow()
        st.sidebar.write(f"Сутки: **{d:%d.%m.%Y}** (завтра)")
    comp = st.sidebar.selectbox("Состав генерации", list(D.COMPOSITIONS), format_func=D.COMPOSITIONS.get,
                                key="comp")
    stress = st.sidebar.select_slider("Нагрузка × (утяжеление)", options=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
                                      value=1.0, key="stress",
                                      help="Условное утяжеление для «что если»: 1,0 — модель нагрузки как есть.")
    return {"day": d, "iso": d.isoformat(), "source": src, "comp": comp, "stress": float(stress)}


def get_inputs(ctx):
    try:
        return C.inputs(ctx["iso"], ctx["source"])
    except Exception as e:  # noqa: BLE001 — показываем пользователю причину (нет сети, нет данных)
        st.error(f"Не удалось получить прогноз: {e}")
        if ctx["source"] == "live":
            st.info("Выберите «Архив» в боковой панели — архивные сутки считаются без интернета.")
        st.stop()


def chart(where, title: str, df: pd.DataFrame, unit: str, lines: dict, band=("p10", "p90"),
          band_title="P10–P90"):
    """Заголовок (текстом, не внутри графика — иначе в узкой колонке графику не остаётся высоты) и график."""
    note = f" · область — {band_title}" if band else ""
    where.markdown(f"**{title}**{note}")
    # высота — явно: с height="content" Streamlit 1.67 сжимал область многослойного графика до нескольких пикселей
    where.altair_chart(band_chart(df, unit, lines, band), width="stretch", height=300)


def band_chart(df: pd.DataFrame, y_title: str, lines: dict, band=("p10", "p90")):
    """Интервал (область) и линии. lines: {колонка: (подпись, цвет, пунктир)}; y_title — короткая (единица)."""
    xs = alt.X("time:T", title="час", axis=alt.Axis(format="%H"))
    base = alt.Chart(df).encode(x=xs)
    ys = alt.Scale(zero=False)   # одна шкала Y на все слои — иначе область и линии могут разойтись
    layers = []
    if band:
        layers.append(base.mark_area(opacity=0.25, color="#4c78a8").encode(
            y=alt.Y(f"{band[0]}:Q", title=y_title, scale=ys), y2=f"{band[1]}:Q",
            tooltip=[alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip(f"{band[0]}:Q", format=".1f"),
                     alt.Tooltip(f"{band[1]}:Q", format=".1f")]))
    long = df.melt(id_vars="time", value_vars=[c for c in lines if c in df], var_name="ряд", value_name="v")
    long["ряд"] = long["ряд"].map(lambda c: lines[c][0])
    order = [lines[c][0] for c in lines if c in df]
    colors = [lines[c][1] for c in lines if c in df]
    dash = [[5, 3] if lines[c][2] else [1, 0] for c in lines if c in df]
    layers.append(alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=18)).encode(
        x=xs, y=alt.Y("v:Q", title=y_title, scale=ys),
        color=alt.Color("ряд:N", scale=alt.Scale(domain=order, range=colors),
                        legend=alt.Legend(orient="top", title=None, columns=3)),
        strokeDash=alt.StrokeDash("ряд:N", scale=alt.Scale(domain=order, range=dash), legend=None),
        tooltip=["ряд", alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("v:Q", format=".2f")]))
    return alt.layer(*layers).resolve_scale(y="shared").properties(height=230)


def tag(text: str, kind: str) -> str:
    return f"{SRC if kind == 'src' else ASM}: {text}"


# ---------------- 1. Погода ----------------
def page_weather():
    ctx = st.session_state["ctx"]
    x = get_inputs(ctx)
    st.header(f"1 · Погода на {ctx['day']:%d.%m.%Y}")
    st.caption(" · ".join([tag("прогноз Open-Meteo (выпуск накануне)", "src"),
                           tag("интервалы P10–P90 — калибровка шага 3.2 по ERA5 2023–2024", "src"),
                           tag("для текущего прогноза используются квантили, полученные на архиве выпусков", "asm")]))
    p = st.segmented_control("Точка", D.POINTS, format_func=D.POINT_NAMES.get, default="aktau", key="wx_point") \
        or "aktau"
    cols = st.columns(3)
    for col, (v, (name, unit)) in zip(cols, VARS.items()):
        df = x["b"][p][v].copy()
        lines = {"fc": ("прогноз", "#888888", True), "p50": ("P50", "#1f77b4", False)}
        if x["tr"] is not None:
            df["truth"] = x["tr"][p][v].to_numpy()
            lines["truth"] = ("факт ERA5", "#d62728", False)
        chart(col, name, df, unit, lines)
    rows = []
    for q in D.POINTS:
        T = x["b"][q]["T_c"]
        Vw = x["b"][q]["wind_ms"]
        r = {"точка": D.POINT_NAMES[q], "T мин…макс (P50), °C": f"{T.p50.min():.1f} … {T.p50.max():.1f}",
             "ветер мин (P10), м/с": round(float(Vw.p10.min()), 1),
             "радиация макс (P90), Вт/м²": round(float(x["b"][q]["solar_wm2"].p90.max()))}
        if x["tr"] is not None:
            inside = ((x["tr"][q]["T_c"].to_numpy() >= T.p10) & (x["tr"][q]["T_c"].to_numpy() <= T.p90)).mean()
            r["факт T внутри P10–P90"] = f"{inside:.0%}"
        rows.append(r)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Цель калибровки — 80 % часов внутри P10–P90 в среднем за год; в отдельные сутки доля может быть любой. "
               "Ветер для допустимого тока дополнительно приводится к станциям (шаг 3.3).")


# ---------------- 2. Нагрузка ----------------
def page_load():
    ctx = st.session_state["ctx"]
    x = get_inputs(ctx)
    st.header(f"2 · Нагрузка сети на {ctx['day']:%d.%m.%Y}")
    st.warning("Почасовых данных нагрузки нет. Нагрузка — **модель** эксперимента A: суточный профиль × зависимость "
               "от жары и холода; среднее за год 392 МВт и максимум 546 МВт — по МРЭК 2023 (источник), всё остальное — "
               "допущение. Диапазон отражает только неопределённость прогноза температуры, но не ошибку модели.",
               icon="⚠️")
    ld = x["ld"].copy()
    k = ctx["stress"]
    for c in ("load_p50", "load_lo", "load_hi", "load_truth"):
        if c in ld:
            ld[c] = ld[c] * k
    lines = {"load_p50": ("по P50 температуры", "#1f77b4", False)}
    if "load_truth" in ld:
        lines["load_truth"] = ("по факту ERA5", "#d62728", False)
    chart(st, "Нагрузка сети" + (f" (× {k:g})" if k != 1 else ""), ld, "МВт", lines,
          band=("load_lo", "load_hi"), band_title="по P10 и P90 температуры")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Максимум", f"{ld.load_p50.max():.0f} МВт", help=f"в {ld.time[ld.load_p50.idxmax()]:%H} ч")
    c2.metric("Минимум", f"{ld.load_p50.min():.0f} МВт", help=f"в {ld.time[ld.load_p50.idxmin()]:%H} ч")
    c3.metric("Энергия за сутки", f"{ld.load_p50.sum() / 1000:.2f} ГВт·ч")
    c4.metric("T региона макс (P50)", f"{ld.t_p50.max():.1f} °C")


# ---------------- 3. Допустимые токи ----------------
def page_ratings():
    ctx = st.session_state["ctx"]
    x = get_inputs(ctx)
    rat, info = x["rat"], x["info"]
    st.header("3 · Допустимый ток линий: справочник ПУЭ против DLR")
    st.caption(" · ".join([tag("ПУЭ табл. 1.3.29 и 1.3.3, ГОСТ 839-80", "src"),
                           tag("трассы и азимуты пролётов — OSM", "src"),
                           tag("марки проводов, ε = α = 0,5, погода по ближайшей из трёх точек", "asm")]))
    rows = []
    for r, i in info.items():
        pue = rat["M1"][r]
        row = {"маршрут": r, "название": i["name"].replace(" (цепь 1)", ""), "провод": i["conductor"],
               "км": round(i["km"], 1), "погода": f"{D.POINT_NAMES[i['point']]} ({i['dist_km']:.0f} км)",
               "ПУЭ, А": round(float(pue[0])),
               "DLR P50 мин, А": round(float(rat["M3"][r].min())),
               "осторожный DLR мин, А": round(float(rat["M4"][r].min())),
               "часов DLR P50 < ПУЭ": int((rat["M3"][r] < pue).sum())}
        if "truth" in rat:
            row["часов факт < ПУЭ"] = int((rat["truth"][r] < pue).sum())
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values("осторожный DLR мин, А")
    n_low = int((tab["часов DLR P50 < ПУЭ"] > 0).sum())
    st.markdown(f"Маршрутов: **{len(tab)}**. DLR по медиане прогноза хотя бы в один час ниже справочного тока — "
                f"у **{n_low}**. Справочный ток не учитывает ветер и солнце; в штиль и жару он переоценивает запас "
                f"(эксперимент A).")
    sel = st.selectbox("Маршрут", tab["маршрут"], format_func=lambda r: f"{r} — {info[r]['name'][:60]}",
                       key="rt_route")
    df = pd.DataFrame({"time": x["ld"]["time"], **{m: rat[m][sel] for m in rat}})
    lines = {"M1": ("ПУЭ", "#7f7f7f", True), "M2": ("ПУЭ с поправкой на T", "#bcbd22", True),
             "M3": ("DLR P50", "#1f77b4", False), "M4": ("осторожный DLR", "#ff7f0e", False),
             "truth": ("«правда»: DLR по ERA5", "#d62728", False)}
    chart(st, f"Допустимый ток маршрута {sel}", df, "А", lines, band=None)
    st.dataframe(tab, hide_index=True, height=320)


# ---------------- 7. О модели ----------------
def page_about():
    st.header("О модели: что реальное, а что условное")
    st.markdown(
        "**Цепочка.** Прогноз погоды на сутки (Open-Meteo) → калиброванные интервалы P10–P90 → нагрузка (модель) → "
        "допустимый ток линий (ПУЭ и DLR по IEEE 738) → режим сети по часам (AC, Ньютон–Рафсон) → N-1 → "
        "превентивные меры (жадный поиск прототипа).\n\n"
        "**Проверки.** Ядро режима совпадает с pandapower до 1e-8 о.е. на 368 сценариях; расчёт приложения совпадает "
        "с экспериментами A и C (`validation/check_app_report.md`).")
    ms = D.marks_summary()
    names = {"lengths_km": "длины линий (по км)", "lengths_220_km": "длины линий 220 кВ (по км)",
             "circuits_by_km": "число цепей (по км)", "conductors_by_km": "марки проводов (по км)",
             "transformer_ratings_by_mva": "мощности трансформаторов (по МВА)",
             "transformer_params_by_count": "параметры трансформаторов (по шт.)",
             "load_energy_by_mw": "нагрузка: опора на годовое потребление (по МВт)",
             "loads_by_bus": "раскладка нагрузки по ПС (по шт.)", "generation_by_mw": "мощность генерации (по МВт)",
             "generation_location_by_count": "места подключения генерации (по шт.)"}
    rows = [{"данные": names[k], "из источников": f"{v['share']:.0%}", "всего": v["total"]}
            for k, v in ms["summary"].items() if k in names]
    st.subheader("Данные сети `network_real.yaml`: доля из источников")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Остальное — допущения; у каждого значения в YAML есть пометка «источник» (со ссылкой) или «допущение».")
    nm = ms["not_modelled"]
    st.subheader("Чего в модели нет")
    st.markdown(
        f"- линии без тега напряжения в OSM: {nm['unknown_voltage']['segments']} участков, "
        f"{nm['unknown_voltage']['km']:.0f} км — **сети Актау, Жетыбая, Жанаозена не моделируются**;\n"
        f"- ВЛ 110 кВ в OSM — {nm['osm_110kv_total_km']:.0f} км против {nm['mrek_110kv_total_km']['value']:.0f} км "
        f"у МРЭК (источник);\n"
        "- реакторов, БСК, РПН — нет; динамики и релейной защиты — нет;\n"
        "- почасовой нагрузки — нет (модель).")
    st.subheader("Результаты экспериментов (этап 4)")
    st.markdown(
        "- **A** — справочный ток против DLR: справочный ток почти вдвое переоценивает запас; осторожный DLR находит "
        "большинство перегрузок ценой ложных тревог (`experiments/exp_a_report.md`).\n"
        "- **B** — нейросеть против линейной модели: выигрыш нейросети 4–5 %, в жару — нет (`experiments/exp_b_report.md`).\n"
        "- **C** — превентивная оптимизация: нарушения устраняются уставками напряжения; ограничение потребителей "
        "в прототипе — артефакт весов цели; после оптимизации напряжение почти всегда в зоне предупреждения "
        "(`experiments/exp_c_report.md`).")
