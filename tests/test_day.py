"""Расчёт суток для приложения (twin/day.py, шаг 5.1). Полная сверка с экспериментами — validation/check_app.py."""
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from twin import day as D  # noqa: E402

warnings.filterwarnings("ignore")
DAY = date(2025, 1, 25)


@pytest.fixture(scope="module")
def inputs():
    fc, tr = D.forecast(DAY), D.truth(DAY)
    b = D.bands(fc)
    rat, info = D.ratings(fc, b, tr)
    return fc, tr, b, D.day_load(b, tr), rat, info


def test_archive_bounds():
    with pytest.raises(ValueError):
        D.forecast(date(2023, 6, 1))          # в архиве прогноза 2023 г. нет ветра и радиации
    with pytest.raises(ValueError):
        D.forecast(DAY, source="nowhere")
    assert D.truth(date(2030, 1, 1)) is None


def test_weather_and_bands(inputs):
    fc, tr, b, *_ = inputs
    for p in D.POINTS:
        assert len(fc[p]) == 24 and len(tr[p]) == 24
        for v, q in b[p].items():
            assert (q["p10"] <= q["p50"]).all() and (q["p50"] <= q["p90"]).all()
            if v != "T_c":
                assert (q["p10"] >= 0).all()


def test_load_band(inputs):
    ld = inputs[3]
    assert len(ld) == 24
    assert (ld["load_lo"] <= ld["load_hi"]).all()
    assert ld["load_p50"].between(250, 600).all()


def test_ratings_shape_and_order(inputs):
    rat, info = inputs[4], inputs[5]
    assert set(rat) == set(D.METHODS)
    for m in rat:
        assert set(rat[m]) == set(info)
        assert all(a.shape == (24,) and (a > 0).all() for a in rat[m].values())
    # осторожный DLR не выше DLR по медиане прогноза
    assert all((rat["M4"][r] <= rat["M3"][r] + 1e-9).all() for r in info)


def test_scenario_composition():
    s23 = D.scenario(400, 20, {}, "2023")
    s26 = D.scenario(400, 20, {}, "2026")
    gpes = {g["id"] for g in D.network().gens if g.get("scenario")}
    assert gpes and set(s23["gensOut"]) == gpes and s26["gensOut"] == []
    assert D.scenario(400, 20, {}, stress=1.5)["load"] == pytest.approx(600)


def test_n1_two_hours(inputs):
    ld, rat = inputs[3], inputs[4]
    loads, temps = ld["load_p50"].to_numpy(), ld["t_p50"].to_numpy()
    n = D.n1(loads, temps, rat, hours=[3, 18])
    assert n["bad"].shape == (2, len(D.network().lines) + 1)
    reg = D.day_regime(loads, temps, rat)
    assert n["max_loading"][1, 0] == pytest.approx(reg[18][2]["max_loading"])


def test_preventive_without_shed(inputs):
    ld, rat = inputs[3], inputs[4]
    reg = D.day_regime(ld["load_p50"].to_numpy(), ld["t_p50"].to_numpy(), rat)
    scn, _, m = reg[3]
    assert m["v_high"] > 0                    # ночью зимой — перенапряжение (эксперимент C)
    p = D.preventive(scn, D.line_ratings(rat["truth"], 3))
    assert not any(k.startswith("shed") for k in p["steps"])
    assert not D.violated(p["after"]) and p["after"]["shed"] == 0


def test_geometry():
    g = D.geometry()
    assert set(g["paths"]) == {D.route(l["id"]) for l in D.network().lines}
    assert len(g["buses"]) >= len(D.network().buses) - 1      # без координат — только внешняя сеть Атырау
    lat, lon = np.array(list(g["buses"].values())).T
    assert (lat > 40).all() and (lat < 48).all() and (lon > 49).all() and (lon < 58).all()


def test_tomorrow_is_local_utc5():
    """«Завтра» — по местному времени UTC+5, а не по часам сервера (на Community Cloud они в UTC)."""
    from datetime import datetime, timedelta, timezone
    from twin import weather as W
    utc5 = (datetime.now(timezone.utc) + timedelta(hours=5)).replace(tzinfo=None)
    assert abs((W.local_now() - utc5).total_seconds()) < 60
    assert D.tomorrow() == W.local_today() + timedelta(days=1)


def test_forecast_survives_readonly_disk(tmp_path, monkeypatch):
    """Если сохранить прогноз нельзя (диск только для чтения), прогноз всё равно возвращается. Сеть не нужна."""
    import pandas as pd
    from twin import weather as W
    df = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=3, freq="h"), "T_c": [1.0, 2.0, 3.0],
                       "issued": "2026-01-01T00:00"})
    monkeypatch.setattr(W, "fetch", lambda *a, **k: df)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("файл на месте папки — mkdir упадёт")
    monkeypatch.setattr(W, "CACHE_DIR", blocker)
    assert W.forecast("aktau").equals(df)
