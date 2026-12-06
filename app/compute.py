"""Расчёты приложения с кэшем Streamlit — тонкая обёртка над twin/day.py (вся логика и её проверка — там)."""
from __future__ import annotations

import sys
import warnings
from datetime import date
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from twin import day as D  # noqa: E402

TTL = 3600   # текущий прогноз обновляется; архивные сутки от ttl не зависят
# Размер кэша ограничен, чтобы память на сервере (Community Cloud — от 690 МБ) не росла от разных суток и параметров:
# одни сутки с N-1 — около 15 МБ сверх импорта (замер 02.12.2026).
DAYS = 16


@st.cache_data(show_spinner="Погода, нагрузка и допустимые токи…", ttl=TTL, max_entries=DAYS)
def inputs(day_iso: str, source: str) -> dict:
    d = date.fromisoformat(day_iso)
    fc = D.forecast(d, source)
    tr = D.truth(d) if source == "archive" else None
    b = D.bands(fc)
    rat, info = D.ratings(fc, b, tr)
    return {"fc": fc, "tr": tr, "b": b, "ld": D.day_load(b, tr), "rat": rat, "info": info}


def _hour_inputs(day_iso, source, comp, stress, h):
    x = inputs(day_iso, source)
    ld = x["ld"]
    scn = D.scenario(ld["load_p50"].iloc[h], ld["t_p50"].iloc[h], D.line_ratings(x["rat"][D.DECISION], h), comp, stress)
    return x, scn


@st.cache_data(show_spinner="Режим по часам…", ttl=TTL, max_entries=DAYS)
def regime(day_iso: str, source: str, comp: str, stress: float) -> list[dict]:
    """Нормальная схема по часам: метрики (загрузка — по осторожному DLR M4), напряжения шин, токи линий."""
    out = []
    for h in range(24):
        _, scn = _hour_inputs(day_iso, source, comp, stress, h)
        r = D.run_power_flow(scn, D.network())
        out.append({"m": D.metrics(r), "V": dict(r["V"]) if r["status"] == "ok" else {},
                    "I": {k: f["I"] for k, f in r["flows"].items() if f.get("kind") != "trafo" and not f.get("out")},
                    "trafo": {k: f["loading"] for k, f in r["flows"].items() if f.get("kind") == "trafo"},
                    "live": list(r["live"]), "load": scn["load"]})
    return out


@st.cache_data(show_spinner=False, ttl=TTL, max_entries=24 * DAYS)
def n1_hour(day_iso: str, source: str, comp: str, stress: float, h: int) -> dict:
    """N-1 для одного часа (кэш по часам — чтобы показывать ход расчёта)."""
    x = inputs(day_iso, source)
    ld = x["ld"]
    r = D.n1(ld["load_p50"].to_numpy(), ld["t_p50"].to_numpy(), x["rat"], comp, stress, hours=[h])
    return {k: (v[0] if hasattr(v, "shape") else v) for k, v in r.items()}


@st.cache_data(show_spinner=False, ttl=TTL, max_entries=24 * DAYS)
def prevent(day_iso: str, source: str, comp: str, stress: float, h: int, no_shed: bool) -> dict:
    """Превентивные меры для часа: решение по M4, оценка по M4 и (для архивных суток) по «правде»."""
    x, scn = _hour_inputs(day_iso, source, comp, stress, h)
    truth = D.line_ratings(x["rat"]["truth"], h) if "truth" in x["rat"] else None
    p = D.preventive(scn, truth, no_shed=no_shed)
    r = D.run_power_flow(scn, D.network())
    p["before"] = D.metrics(r)
    if truth is not None:
        p["before_truth"] = D.metrics(D.run_power_flow({**scn, "ratingA": truth}, D.network()))
    p.pop("ctrl", None)
    return p
