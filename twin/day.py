"""Сутки вперёд для приложения (шаг 5.1): погода → нагрузка → допустимые токи → режим по часам → N-1 → превентивные меры.

Только расчёт, без интерфейса (интерфейс — app/streamlit_app.py). Методы — те же, что в экспериментах A и C, чтобы
результаты сверялись один в один (validation/check_app.py):
  * погода — прогноз на сутки Open-Meteo: «архив» — выпуск накануне (data/weather/day_ahead, 20.01.2024–31.12.2025,
    раньше в архиве прогноза нет ветра и радиации) или «завтра» — текущий прогноз (twin.weather.tomorrow);
    «правда» — ERA5 (data/weather/archive), есть только для архивных суток;
  * интервалы P10–P50–P90 — калибровка шага 3.2 (twin.uncertainty). Для текущего прогноза применяются те же квантили,
    хотя калибровались они на архиве выпусков накануне — ДОПУЩЕНИЕ;
  * нагрузка — температурная модель эксперимента A (experiments/exp_a_load.py), ДОПУЩЕНИЕ: почасовых данных нет;
    коэффициенты подобраны на 2025 г. и применяются к любым суткам;
  * допустимые токи — M1 (ПУЭ), M2 (ПУЭ × поправка по T прогноза), M3 (DLR по P50), M4 (осторожный DLR: ветер P10,
    T и солнце P90), «правда» (DLR по ERA5) — как в experiments/exp_a_ratings.py;
  * режим, N-1 и превентивные меры — сеть network_real, ядро twin.powerflow, оптимизатор twin.preventive (режим
    "real"); по умолчанию — без ограничения потребителей (вариант B эксперимента C).
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq

from . import dlr as L
from . import uncertainty as U
from . import weather as W
from .network import Network, load_network
from .powerflow import run_power_flow
from .preventive import Optimizer, score

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data" / "network_real.yaml"
WX = ROOT / "data" / "weather"
POINTS = U.POINTS
POINT_NAMES = {"aktau": "Актау", "zhanaozen": "Жанаозен", "beyneu": "Бейнеу"}
ARCHIVE_FIRST, ARCHIVE_LAST = date(2024, 1, 20), date(2025, 12, 31)
COMPOSITIONS = {"2023": "состав 2023 (без ГПЭС Жанаозен)", "2026": "состав 2026 (с ГПЭС Жанаозен, сценарий)"}
METHODS = {"M1": "ПУЭ без поправки", "M2": "ПУЭ с поправкой на T прогноза", "M3": "DLR по прогнозу (P50)",
           "M4": "осторожный DLR (ветер P10, T и солнце P90)", "truth": "«правда»: DLR по ERA5"}
DECISION = "M4"          # по какому допустимому току принимаются решения (как в эксперименте C)
LIVE_TIMEOUT_S = 15      # тайм-аут одного запроса текущего прогноза (×2 попытки)
WX_COLS = ("T_c", "wind_ms", "wind_dir_deg", "solar_wm2")

# модель нагрузки — те же числа, что в experiments/exp_a_load.py (ДОПУЩЕНИЕ, см. там)
MEAN_MW, PEAK_MW = 392.1, 546.0
T_HOT, T_COLD, COLD_RATIO = 30.0, 10.0, 0.42
LOAD_YEAR = 2025


# ---------------- сеть ----------------
@lru_cache(maxsize=1)
def network() -> Network:
    return load_network(REAL)


def route(line_id: str) -> str:
    """Маршрут линии (без номера цепи): R01-1 → R01."""
    return line_id.rsplit("-", 1)[0]


# ---------------- погода ----------------
def _slice_day(df: pd.DataFrame, day: date) -> pd.DataFrame:
    d = pd.Timestamp(day)
    return df[(df["time"] >= d) & (df["time"] < d + pd.Timedelta(days=1))].reset_index(drop=True)


def _complete(df: pd.DataFrame) -> bool:
    return len(df) == 24 and not df[list(WX_COLS)].isna().any().any()


def forecast(day: date, source: str = "archive") -> dict[str, pd.DataFrame]:
    """Прогноз на сутки по трём точкам (24 часа). source: "archive" — выпуск накануне из архива, "live" — текущий
    прогноз Open-Meteo на завтра (нужен интернет; без него — последний сохранённый, см. twin.weather.forecast)."""
    out = {}
    for p in POINTS:
        if source == "archive":
            if not ARCHIVE_FIRST <= day <= ARCHIVE_LAST:
                raise ValueError(f"архив прогноза — с {ARCHIVE_FIRST:%d.%m.%Y} по {ARCHIVE_LAST:%d.%m.%Y}")
            df = _slice_day(pd.read_csv(WX / "day_ahead" / f"{p}_{day.year}.csv", parse_dates=["time"]), day)
        elif source == "live":
            # короткий тайм-аут: в приложении лучше быстро сказать «нет сети», чем ждать до 3 минут
            df = W.tomorrow(p, timeout=LIVE_TIMEOUT_S, retries=2)
            df["time"] = pd.to_datetime(df["time"])
        else:
            raise ValueError(f"неизвестный источник прогноза: {source}")
        if not _complete(df):
            raise ValueError(f"прогноз для точки {p} на {day} неполный")
        out[p] = df
    return out


def truth(day: date) -> dict[str, pd.DataFrame] | None:
    """Фактическая погода (ERA5) за сутки; None, если её нет (например, для завтрашнего дня)."""
    out = {}
    for p in POINTS:
        f = WX / "archive" / f"{p}_{day.year}.csv"
        if not f.exists():
            return None
        df = _slice_day(pd.read_csv(f, parse_dates=["time"]), day)
        if not _complete(df):
            return None
        out[p] = df
    return out


@lru_cache(maxsize=1)
def _quantiles() -> pd.DataFrame:
    return pd.read_csv(U.OUT)


def bands(fc: dict[str, pd.DataFrame]) -> dict[str, dict[str, pd.DataFrame]]:
    """P10–P50–P90 по точкам и величинам: {точка: {величина: DataFrame(time, fc, p10, p50, p90)}}."""
    table = _quantiles()
    out = {}
    for p, w in fc.items():
        tab = table[table["point"] == p]
        out[p] = {v: U.apply(pd.DataFrame({"time": w["time"], "var": v, "fc": w[v]}), tab)
                  [["time", "fc", "p10", "p50", "p90"]] for v in U.VARS}
    return out


# ---------------- нагрузка ----------------
def _region_T(year: int) -> pd.DataFrame:
    parts = [pd.read_csv(WX / "archive" / f"{p}_{year}.csv", parse_dates=["time"])[["time", "T_c"]]
             .set_index("time")["T_c"].rename(p) for p in POINTS]
    t = pd.concat(parts, axis=1)
    return pd.DataFrame({"time": t.index, "t_c": t.mean(axis=1).to_numpy()})


def _x(times: pd.Series, t: np.ndarray) -> np.ndarray:
    """Температурный фактор модели: жара по Tmax суток, холод по Tmean суток."""
    s = pd.Series(np.asarray(t, float))
    day = pd.Series(pd.to_datetime(times)).dt.normalize()
    tmax = s.groupby(day.to_numpy()).transform("max").to_numpy()
    tmean = s.groupby(day.to_numpy()).transform("mean").to_numpy()
    return np.maximum(0, tmax - T_HOT) + COLD_RATIO * np.maximum(0, T_COLD - tmean)


@lru_cache(maxsize=1)
def load_model() -> dict:
    """Коэффициенты a, b и суточный профиль — подбор как в exp_a_load.hourly_load(2025)."""
    w = _region_T(LOAD_YEAR)
    shape = np.array(yaml.safe_load((ROOT / "data" / "network_sources" / "load_estimates.yaml")
                                    .read_text(encoding="utf-8"))["daily_profile"]["shape"])
    x = _x(w["time"], w["t_c"].to_numpy())
    s = shape[w["time"].dt.hour.to_numpy()]

    def load(b):
        a = (MEAN_MW - b * np.mean(x * s)) / np.mean(s)
        return (a + b * x) * s, a

    b = brentq(lambda b: load(b)[0].max() - PEAK_MW, 0.0, 200.0)
    return {"a": load(b)[1], "b": b, "shape": shape}


def load_mw(times, t_region) -> np.ndarray:
    """Почасовая нагрузка, МВт, по средней температуре региона (модель эксперимента A)."""
    m = load_model()
    times = pd.Series(pd.to_datetime(times))
    return (m["a"] + m["b"] * _x(times, t_region)) * m["shape"][times.dt.hour.to_numpy()]


def region_T(b: dict[str, dict[str, pd.DataFrame]], q: str = "p50") -> np.ndarray:
    """Средняя по трём точкам температура (квантиль q) — вход модели нагрузки."""
    return np.mean([b[p]["T_c"][q].to_numpy() for p in POINTS], axis=0)


def day_load(b: dict, tr: dict | None = None) -> pd.DataFrame:
    """Нагрузка суток: по P50 температуры; диапазон — по P10 и P90 температуры (только неопределённость погоды,
    без ошибки самой модели нагрузки); «по факту» — по температуре ERA5, если она есть."""
    times = b[POINTS[0]]["T_c"]["time"]
    out = pd.DataFrame({"time": times, "t_p50": region_T(b), "load_p50": load_mw(times, region_T(b))})
    l10, l90 = load_mw(times, region_T(b, "p10")), load_mw(times, region_T(b, "p90"))
    out["load_lo"], out["load_hi"] = np.minimum(l10, l90), np.maximum(l10, l90)
    if tr is not None:
        t = np.mean([tr[p]["T_c"].to_numpy() for p in POINTS], axis=0)
        out["t_truth"], out["load_truth"] = t, load_mw(times, t)
    return out


# ---------------- допустимые токи ----------------
@lru_cache(maxsize=1)
def _geometries() -> dict:
    return L.line_geometries(network().raw)


@lru_cache(maxsize=1)
def _wind_map() -> dict:
    return L.load_wind_mapping()


def _wx_inputs(w: pd.DataFrame, kind: str, point: str, b: dict | None) -> dict:
    """Как exp_a_ratings.weather: kind truth (ERA5), p50 (прогноз + медиана ошибки), cons (T, солнце — P90; ветер — P10).
    Ветер приводится к станции (поправка шага 3.3)."""
    out = {"dir": w["wind_dir_deg"].to_numpy(), "elev": float(w["grid_elevation"].iloc[0])}
    if kind == "truth":
        T, V, S = w["T_c"].to_numpy(), w["wind_ms"].to_numpy(), w["solar_wm2"].to_numpy()
    elif kind == "p50":
        T, V, S = (b[v]["p50"].to_numpy() for v in ("T_c", "wind_ms", "solar_wm2"))
    else:
        T, V, S = b["T_c"]["p90"].to_numpy(), b["wind_ms"]["p10"].to_numpy(), b["solar_wm2"]["p90"].to_numpy()
    out.update(T=T, V=L.map_wind(V, *_wind_map()[point]), S=S)
    return out


def ratings(fc: dict, b: dict, tr: dict | None = None) -> tuple[dict, dict]:
    """Допустимые токи по маршрутам: {метод: {маршрут: ряд 24 ч, А}} и сведения о маршрутах."""
    res = {m: {} for m in METHODS if m != "truth" or tr is not None}
    info, cache = {}, {}
    for key, g in _geometries().items():
        pt, dist = L.nearest_point(*g["mid"])
        if pt not in cache:
            cache[pt] = {"p50": _wx_inputs(fc[pt], "p50", pt, b[pt]), "cons": _wx_inputs(fc[pt], "cons", pt, b[pt])}
            if tr is not None:
                cache[pt]["truth"] = _wx_inputs(tr[pt], "truth", pt, None)
        p5, cs, c = cache[pt]["p50"], cache[pt]["cons"], g["conductor"]
        res["M1"][key] = np.full(24, float(L.CONDUCTORS[c]["I_pue"]))
        res["M2"][key] = L.static_pue(c, fc[pt]["T_c"].to_numpy())
        res["M3"][key] = L.line_rating(c, g["az"], p5["T"], p5["V"], p5["dir"], p5["S"], p5["elev"])
        res["M4"][key] = L.line_rating(c, g["az"], cs["T"], cs["V"], cs["dir"], cs["S"], cs["elev"])
        if tr is not None:
            t = cache[pt]["truth"]
            res["truth"][key] = L.line_rating(c, g["az"], t["T"], t["V"], t["dir"], t["S"], t["elev"])
        info[key] = {"point": pt, "dist_km": round(dist, 1), "conductor": c, "name": g["name"], "km": g["km"]}
    return res, info


def line_ratings(rat_method: dict, hour: int) -> dict:
    """Допустимый ток по линиям (цепям) для часа: {id линии: А}."""
    return {l["id"]: float(rat_method[route(l["id"])][hour]) for l in network().lines}


# ---------------- режим ----------------
def scenario(load: float, T: float, rating_a: dict, comp: str = "2023", stress: float = 1.0,
             lines_out: list | None = None) -> dict:
    """Сценарий часа, как в эксперименте C: генерация масштабируется под нагрузку, состав 2023 — без ГПЭС."""
    net = network()
    Lmw = float(load) * stress
    base = net.raw["meta"]["load_scenarios"]["base"]
    ctrl = net.default_ctrl()
    ctrl["gP"] = {g: p * Lmw / base for g, p in ctrl["gP"].items()}
    ctrl["bsk"], ctrl["shed"] = {}, {}
    gens_out = [g["id"] for g in net.gens if g.get("scenario")] if comp == "2023" else []
    return {"T": float(T), "load": Lmw, "gensOut": gens_out, "linesOut": list(lines_out or []), "ctrl": ctrl,
            "ratingA": rating_a}


def metrics(r: dict) -> dict:
    """Метрики режима — те же, что в exp_c_run.metrics."""
    net = network()
    lim = net.model["voltage_limits_pu"]
    V = [r["V"][b] for b in r["live"]]
    over = [f for f in r["flows"].values() if not f.get("out") and not f.get("dead") and f["loading"] > 1]
    return {"status": r["status"], "score": score(r, net),
            "v_high": sum(v > lim["crit_high"] for v in V), "v_low": sum(v < lim["crit_low"] for v in V),
            "overload": len(over),
            "max_loading": max([0.0] + [f["loading"] for f in r["flows"].values() if not f.get("out")]),
            "minV": min(V) if V else None, "maxV": max(V) if V else None, "losses": r.get("losses"),
            "shed": r["shedMW"], "unserved": r["unserved"] + r["achr"]}


def violated(m: dict) -> bool:
    return m["status"] != "ok" or m["v_high"] + m["v_low"] + m["overload"] > 0 or m["unserved"] > 0


def day_regime(loads, temps, rat: dict, comp: str = "2023", stress: float = 1.0, method: str = DECISION) -> list:
    """Нормальная схема по часам: [(сценарий, результат, метрики)]; загрузка — относительно тока метода."""
    out = []
    for h in range(len(loads)):
        scn = scenario(loads[h], temps[h], line_ratings(rat[method], h), comp, stress)
        r = run_power_flow(scn, network())
        out.append((scn, r, metrics(r)))
    return out


def contingencies() -> list:
    """Нормальная схема и отключение каждой цепи (как в эксперименте A)."""
    return [[]] + [[l["id"]] for l in network().lines]


def n1(loads, temps, rat: dict, comp: str = "2023", stress: float = 1.0, method: str = DECISION,
       hours: list | None = None, progress: Callable[[float], None] | None = None) -> dict:
    """Карта риска N-1: для каждого часа и схемы — статус, нарушения, наибольшая загрузка, min/max U."""
    net = network()
    hours = list(range(len(loads))) if hours is None else list(hours)
    conts = contingencies()
    shape = (len(hours), len(conts))
    res = {k: np.zeros(shape, dtype=float) for k in ("max_loading", "minV", "maxV", "score", "unserved")}
    res.update(status=np.empty(shape, dtype=object), n_viol=np.zeros(shape, dtype=int),
               bad=np.zeros(shape, dtype=bool))
    for i, h in enumerate(hours):
        ra = line_ratings(rat[method], h)
        for j, out in enumerate(conts):
            r = run_power_flow(scenario(loads[h], temps[h], ra, comp, stress, out), net)
            m = metrics(r)
            res["status"][i, j] = m["status"]
            res["n_viol"][i, j] = m["v_high"] + m["v_low"] + m["overload"]
            res["bad"][i, j] = violated(m)
            for k in ("max_loading", "score", "unserved"):
                res[k][i, j] = m[k]
            res["minV"][i, j] = np.nan if m["minV"] is None else m["minV"]
            res["maxV"][i, j] = np.nan if m["maxV"] is None else m["maxV"]
        if progress:
            progress((i + 1) / len(hours))
    res["hours"], res["conts"] = hours, ["нормальная схема"] + [l["id"] for l in net.lines]
    return res


# ---------------- превентивные меры ----------------
def optimizer(no_shed: bool = True) -> Optimizer:
    """Оптимизатор эксперимента C; по умолчанию — вариант B (без ограничения потребителей)."""
    opt = Optimizer(network(), mode="real")
    if no_shed:
        opt.shed_buses = []
    return opt


def steps_summary(steps: list) -> dict:
    """Суммарные действия: {"vset:генератор": Δ, "gen:генератор": ΔP, "shed:шина": доля} — как в exp_c_run."""
    out = {}
    for a in steps:
        key = a[0] + (":" + (a[1][0] if isinstance(a[1], tuple) else str(a[1])))
        out[key] = round(out.get(key, 0) + a[2], 3)
    return out


def preventive(scn: dict, rating_truth: dict | None = None, no_shed: bool = True) -> dict:
    """Превентивные меры для часа: решение по току сценария (scn["ratingA"]), оценка «после» по нему же и,
    если задан, по «правде»."""
    net = network()
    opt = optimizer(no_shed).optimize(scn)
    out = {"ctrl": opt["ctrl"], "steps": steps_summary(opt["steps"]), "n_steps": len(opt["steps"]),
           "after_decision": metrics(opt["result"]), "objective": opt["objective"],
           "start_objective": opt["start_objective"]}
    if rating_truth is not None:
        r = run_power_flow({**scn, "ctrl": opt["ctrl"], "ratingA": rating_truth}, net)
        out["after"] = metrics(r)
    return out


# ---------------- карта ----------------
@lru_cache(maxsize=1)
def geometry() -> dict:
    """Координаты для карты: трассы маршрутов (по участкам OSM) и положение шин.
    Шины-узлы OSM — по координатам узла; шины НН — в точке своей ПС; внешняя сеть (Атырау) — без координат."""
    net = network()
    snap = json.loads(sorted((ROOT / "data" / "osm").glob("power_*.json"))[-1].read_text(encoding="utf-8"))
    ways, nodes = {}, {}
    for e in snap["elements"]:
        if e.get("tags", {}).get("power") in ("line", "cable"):
            ways[e["id"]] = [[p["lon"], p["lat"]] for p in e["geometry"]]
            for nid, p in zip(e.get("nodes", []), e["geometry"]):
                nodes[nid] = (p["lat"], p["lon"])
    paths = {}
    for l in net.raw["lines"]:
        paths.setdefault(route(l["id"]), [ways[int(w)] for w in l["osm_ways"].split(";")])
    by_osm = {b["osm"]: (b["lat"], b["lon"]) for b in net.raw["buses"] if "lat" in b}
    pos = {}
    for b in net.raw["buses"]:
        kind, _, oid = b["osm"].partition("/")
        if "lat" in b:
            pos[b["id"]] = (b["lat"], b["lon"])
        elif kind == "node" and int(oid) in nodes:
            pos[b["id"]] = nodes[int(oid)]
        elif b["osm"] in by_osm:
            pos[b["id"]] = by_osm[b["osm"]]
    return {"paths": paths, "buses": pos}


# ---------------- пометки «источник / допущение» ----------------
def marks_summary() -> dict:
    """Доли данных сети из источников (раздел summary в network_real.yaml) и что не моделируется."""
    raw = network().raw
    return {"summary": raw.get("summary", {}), "not_modelled": raw.get("not_modelled", {})}


def tomorrow() -> date:
    """Завтра по местному времени (UTC+5), а не по часам сервера."""
    return W.local_today() + timedelta(days=1)
