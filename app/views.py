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
    st.sidebar.warning("**Прототип для научной работы, не для оперативного управления.** Данные сети — открытые "
                       "источники и допущения; нагрузка — модель (страница «О модели»).", icon="🔬")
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


REPO = "https://github.com/Magzhanozenski/mangystau-digital-twin."


def footer():
    """Указание источников внизу каждой страницы — его требуют лицензии OSM (ODbL) и Open-Meteo (CC BY 4.0)."""
    st.divider()
    st.caption(
        "Схема сети: © участники [OpenStreetMap](https://www.openstreetmap.org/copyright), "
        "[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). "
        "Погода: [Open-Meteo](https://open-meteo.com/) — прогнозы и реанализ ERA5, "
        "[CC BY 4.0](https://open-meteo.com/en/licence). "
        "Подложка карты: © [CARTO](https://carto.com/attributions), © OpenStreetMap. "
        "Документы о сети — годовые отчёты МРЭК, KEGOC и др. (список — в репозитории). "
        f"Код и данные: [GitHub]({REPO}). Прототип для научной работы; не для оперативного управления.")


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


# ---------------- 4. Режим по часам ----------------
LIM = D.network().model["voltage_limits_pu"]


def method_choice(rat: dict, key: str) -> str:
    opts = [m for m in ("M4", "M3", "M2", "M1", "truth") if m in rat]
    return st.segmented_control("Загрузка линий — относительно допустимого тока", opts, default="M4",
                                format_func=lambda m: D.METHODS[m], key=key) or "M4"


def loadings(reg_h: dict, rat_m: dict, h: int) -> dict:
    """Загрузка линий по выбранному методу (I / допустимый ток) и трансформаторов (по номиналу)."""
    out = {lid: I / float(rat_m[D.route(lid)][h]) for lid, I in reg_h["I"].items()}
    out.update(reg_h["trafo"])
    return out


def hour_table(reg: list, rat_m: dict, times) -> pd.DataFrame:
    rows = []
    for h, x in enumerate(reg):
        m = x["m"]
        ld = loadings(x, rat_m, h)
        over = sum(v > 1 for v in ld.values())
        rows.append({"час": f"{times[h]:%H}:00", "нагрузка, МВт": round(x["load"]), "статус": m["status"],
                     "max U": m["maxV"], "min U": m["minV"], "max загрузка": max(ld.values()) if ld else np.nan,
                     "потери, МВт": m["losses"], "шин U > 1,10": m["v_high"], "шин U < 0,90": m["v_low"],
                     "перегружено": over})
    return pd.DataFrame(rows)


def v_color(v):
    if v is None or np.isnan(v):
        return [150, 150, 150]
    if v > LIM["crit_high"] or v < LIM["crit_low"]:
        return [214, 39, 40]
    if v > LIM["warn_high"] or v < LIM["warn_low"]:
        return [255, 127, 14]
    return [44, 160, 44]


def l_color(x):
    return [214, 39, 40] if x > 1 else [255, 127, 14] if x > 0.8 else [227, 207, 52] if x > 0.5 else [44, 160, 44]


def network_map(V: dict, ld: dict):
    """Карта: трассы маршрутов (цвет — наибольшая загрузка цепей) и шины (цвет — напряжение)."""
    import pydeck as pdk
    g = D.geometry()
    net = D.network()
    names = {l["id"]: l["name"] for l in net.lines}
    paths = []
    for r, segs in g["paths"].items():
        load = max([v for k, v in ld.items() if D.route(k) == r] or [0.0])
        for s in segs:
            paths.append({"path": s, "color": l_color(load), "name": f"{r}: {names.get(r + '-1', r)}",
                          "info": f"загрузка {load:.0%}"})
    buses = [{"lon": lon, "lat": lat, "color": v_color(V.get(b)), "name": b_["name"],
              "info": f"U = {V[b]:.3f} о.е." if b in V else "обесточена"}
             for b_ in net.raw["buses"] for b in [b_["id"]] if b in g["buses"] for lat, lon in [g["buses"][b]]]
    layers = [pdk.Layer("PathLayer", paths, get_path="path", get_color="color", width_min_pixels=3, pickable=True),
              pdk.Layer("ScatterplotLayer", buses, get_position="[lon, lat]", get_fill_color="color",
                        get_radius=3500, radius_min_pixels=4, pickable=True)]
    pts = [p for segs in g["paths"].values() for s in segs for p in s]
    lon0, lat0 = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2, (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2
    view = pdk.ViewState(latitude=lat0, longitude=lon0, zoom=5.4)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=None,
                             tooltip={"text": "{name}\n{info}"}), height=480)
    st.caption("Линии: 🟢 ≤ 50 % · 🟡 ≤ 80 % · 🟠 ≤ 100 % · 🔴 перегрузка. Шины: 🟢 0,95…1,05 · 🟠 зона предупреждения · "
               "🔴 < 0,90 или > 1,10 о.е. Трассы — OSM; шины НН показаны в точке своей ПС; внешняя сеть Атырау — "
               "эквивалент без координат.")


def page_regime():
    ctx = st.session_state["ctx"]
    x = get_inputs(ctx)
    st.header("4 · Режим сети по часам (нормальная схема)")
    st.caption(" · ".join([tag("сеть network_real: трассы OSM, длины", "src"),
                           tag("провода, нагрузки по ПС, параметры агрегатов, пороги 0,90/0,95/1,05/1,10", "asm"),
                           "нагрузка — по P50 прогноза температуры"]))
    reg = C.regime(ctx["iso"], ctx["source"], ctx["comp"], ctx["stress"])
    meth = method_choice(x["rat"], "reg_method")
    times = list(x["ld"]["time"])
    tab = hour_table(reg, x["rat"][meth], times)
    n_bad = int(((tab["шин U > 1,10"] + tab["шин U < 0,90"] + tab["перегружено"]) > 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Часов с нарушениями", f"{n_bad} из 24")
    c2.metric("max U за сутки", f"{tab['max U'].max():.3f} о.е.")
    c3.metric("min U за сутки", f"{tab['min U'].min():.3f} о.е.")
    c4.metric("Наибольшая загрузка", f"{tab['max загрузка'].max():.0%}", help=f"относительно: {D.METHODS[meth]}")
    vdf = pd.DataFrame({"time": times, "maxU": tab["max U"], "minU": tab["min U"]})
    chart(st, "Наибольшее и наименьшее напряжение шин", vdf, "о.е.",
          {"maxU": ("max U", "#d62728", False), "minU": ("min U", "#1f77b4", False)}, band=None)
    st.caption("Допустимо 0,90…1,10 о.е. (зона предупреждения — вне 0,95…1,05); пороги — допущение прототипа. "
               "Перенапряжение в часы малой нагрузки — следствие ёмкости длинных ВЛ 220 кВ и отсутствия реакторов в "
               "модели (эксперимент C).")
    h = st.select_slider("Час для карты", options=list(range(24)), value=int(tab["max загрузка"].idxmax()),
                         format_func=lambda i: f"{i:02d}:00", key="reg_hour")
    network_map(reg[h]["V"], loadings(reg[h], x["rat"][meth], h))
    st.dataframe(tab.style.format({"max U": "{:.3f}", "min U": "{:.3f}", "max загрузка": "{:.0%}",
                                   "потери, МВт": "{:.2f}"}), hide_index=True)


# ---------------- 5. N-1 ----------------
def n1_all(ctx) -> list[dict]:
    """N-1 по всем часам с ходом расчёта (кэш — по часам)."""
    bar = st.progress(0.0, text="N-1: 24 часа × 69 схем…")
    out = []
    for h in range(24):
        out.append(C.n1_hour(ctx["iso"], ctx["source"], ctx["comp"], ctx["stress"], h))
        bar.progress((h + 1) / 24, text=f"N-1: час {h:02d}:00 готов")
    bar.empty()
    return out


def page_n1():
    ctx = st.session_state["ctx"]
    x = get_inputs(ctx)
    st.header("5 · Карта риска N-1: час × отключение цепи")
    st.caption("Для каждого часа — нормальная схема и отключение каждой из 68 цепей по очереди (1656 расчётов режима). "
               "Загрузка — относительно осторожного DLR (M4). Решение, допустим ли режим, — по тем же порогам.")
    key = ("n1", ctx["iso"], ctx["source"], ctx["comp"], ctx["stress"])
    if not st.session_state.get(key):
        box = st.empty()
        with box.container():
            st.info("Расчёт занимает около 25–40 с; результат запоминается.")
            go = st.button("Рассчитать N-1", type="primary")
        if not go:
            return
        box.empty()
    res = n1_all(ctx)
    st.session_state[key] = True
    conts = res[0]["conts"]
    net = D.network()
    names = {l["id"]: l["name"] for l in net.lines}
    rows = []
    for h, r in enumerate(res):
        for j, c in enumerate(conts):
            if r["status"][j] != "ok":
                kind = "нет решения / обесточение"
            elif r["n_viol"][j] > r["n_viol"][0] or r["max_loading"][j] > max(1.0, r["max_loading"][0]) + 1e-9:
                kind = "хуже нормальной схемы"
            elif r["bad"][j]:
                kind = "нарушения как в нормальной схеме"
            else:
                kind = "норма"
            rows.append({"час": h, "схема": c, "оценка": kind, "нарушений": int(r["n_viol"][j]),
                         "max загрузка": r["max_loading"][j], "min U": r["minV"][j], "max U": r["maxV"][j]})
    df = pd.DataFrame(rows)
    worse = df[df["оценка"].isin(["хуже нормальной схемы", "нет решения / обесточение"])]
    c1, c2, c3 = st.columns(3)
    c1.metric("Часов с нарушениями в нормальной схеме", int(df[(df.схема == conts[0]) & (df.оценка != "норма")].shape[0]))
    c2.metric("Сочетаний «час × отключение» хуже нормальной схемы", len(worse[worse.оценка == "хуже нормальной схемы"]))
    c3.metric("Нет решения / обесточение", len(worse[worse.оценка != "хуже нормальной схемы"]))
    show = [conts[0]] + sorted(set(worse["схема"]) - {conts[0]})
    if len(show) > 1:
        sub = df[df["схема"].isin(show)].copy()
        sub["час "] = sub["час"].map(lambda i: f"{i:02d}")
        colors = alt.Scale(domain=["норма", "нарушения как в нормальной схеме", "хуже нормальной схемы",
                                   "нет решения / обесточение"], range=["#2ca02c", "#ffbf80", "#d62728", "#4d4d4d"])
        heat = alt.Chart(sub).mark_rect().encode(
            x=alt.X("час :O", title="час"), y=alt.Y("схема:N", sort=show, title=None),
            color=alt.Color("оценка:N", scale=colors,
                            legend=alt.Legend(orient="top", title=None, labelLimit=0, columns=2)),
            tooltip=["схема", "час", "оценка", "нарушений", alt.Tooltip("max загрузка:Q", format=".0%"),
                     alt.Tooltip("min U:Q", format=".3f"), alt.Tooltip("max U:Q", format=".3f")])
        st.markdown("**Схемы, которые хоть в один час хуже нормальной** (первая строка — нормальная схема)")
        st.altair_chart(heat, width="stretch", height=max(160, 22 * len(show) + 60))
        top = (worse.groupby("схема").agg(часов=("час", "nunique"), max_загрузка=("max загрузка", "max"),
                                          min_U=("min U", "min"), max_U=("max U", "max"))
               .reset_index().sort_values(["часов", "max_загрузка"], ascending=False))
        top.insert(1, "цепь", top["схема"].map(lambda c: names.get(c, "")))
        st.dataframe(top.style.format({"max_загрузка": "{:.0%}", "min_U": "{:.3f}", "max_U": "{:.3f}"}),
                     hide_index=True)
    else:
        st.success("Ни одно отключение цепи не ухудшает режим по сравнению с нормальной схемой.")
    st.caption("«Как в нормальной схеме» — нарушения есть, но они уже есть без отключений (обычно перенапряжение "
               "ночью). Красным — отключения, после которых нарушений больше или растёт перегрузка.")


# ---------------- 6. Превентивные меры ----------------
def page_preventive():
    ctx = st.session_state["ctx"]
    x = get_inputs(ctx)
    st.header("6 · Превентивные меры")
    variant = st.segmented_control(
        "Набор действий", ["B", "A"], default="B", key="prev_variant",
        format_func=lambda v: "уставки и P генераторов (рекомендуется)" if v == "B"
        else "+ ограничение потребителей (как в прототипе)") or "B"
    if variant == "A":
        st.warning("Вариант прототипа ограничивает потребителей ради штрафа за зону предупреждения 0,95…1,05 о.е., "
                   "а не ради нарушений: веса цели — допущение (эксперимент C). Для выводов о сети — вариант B.")
    st.caption("Решение принимается по прогнозу и осторожному DLR (M4); для архивных суток режим после мер "
               "проверяется по «правде» — DLR по фактической погоде. Оптимизатор — жадный поиск прототипа, не оптимум.")
    reg = C.regime(ctx["iso"], ctx["source"], ctx["comp"], ctx["stress"])
    hours = [h for h in range(24) if D.violated(reg[h]["m"])]
    if not hours:
        st.success("В нормальной схеме нарушений нет — превентивные меры не нужны.")
        return
    key = ("prev", ctx["iso"], ctx["source"], ctx["comp"], ctx["stress"], variant)
    st.markdown(f"Часов с нарушениями (по M4): **{len(hours)}**.")
    if not st.session_state.get(key):
        box = st.empty()
        if not box.button("Рассчитать меры", type="primary"):
            return
        box.empty()
    bar = st.progress(0.0)
    res = {}
    for i, h in enumerate(hours):
        res[h] = C.prevent(ctx["iso"], ctx["source"], ctx["comp"], ctx["stress"], h, variant == "B")
        bar.progress((i + 1) / len(hours), text=f"час {h:02d}:00")
    bar.empty()
    st.session_state[key] = True
    names = {"vset": "уставка U", "gen": "P", "shed": "ограничение"}
    rows, fail_fc, fail_tr = [], 0, 0
    for h, p in res.items():
        b, a = p["before"], p["after_decision"]
        bad_fc = D.violated(a)
        bad_tr = D.violated(p["after"]) if "after" in p else None
        fail_fc += bad_fc
        fail_tr += bool(bad_tr)
        verdict = ("не справился (по прогнозу)" if bad_fc else
                   "не справился (по факту)" if bad_tr else "устранено")
        acts = ", ".join(f"{names[k.split(':')[0]]} {k.split(':')[1]} {v:+g}" for k, v in p["steps"].items()) or "—"
        row = {"час": f"{h:02d}:00", "итог": verdict, "нарушений до": b["v_high"] + b["v_low"] + b["overload"],
               "после (прогноз)": a["v_high"] + a["v_low"] + a["overload"],
               "max U": f"{b['maxV']:.3f} → {a['maxV']:.3f}", "min U": f"{b['minV']:.3f} → {a['minV']:.3f}",
               "max загрузка": f"{b['max_loading']:.0%} → {a['max_loading']:.0%}",
               "потери, МВт": f"{b['losses']:.2f} → {a['losses']:.2f}", "ограничение, МВт": round(a["shed"], 1),
               "действия": acts}
        if bad_tr is not None:
            row["после (факт)"] = p["after"]["v_high"] + p["after"]["v_low"] + p["after"]["overload"]
        rows.append(row)
    c1, c2, c3 = st.columns(3)
    c1.metric("Устранено по прогнозу", f"{len(hours) - fail_fc} из {len(hours)}")
    if "after" in next(iter(res.values())):
        c2.metric("Устранено по факту", f"{len(hours) - fail_tr} из {len(hours)}")
    c3.metric("Ограничение потребителей", f"{sum(p['after_decision']['shed'] for p in res.values()):.1f} МВт·ч")
    if fail_fc or fail_tr:
        st.error("Есть часы, где оптимизатор не справился, — они в таблице с пометкой «не справился».")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Шаги: уставка напряжения генераторов шины (±0,01 о.е., 0,95…1,07), P генераторов (±5 МВт), "
               "ограничение (+5 % нагрузки шины, только вариант A). БСК и реакторов в данных нет.")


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
