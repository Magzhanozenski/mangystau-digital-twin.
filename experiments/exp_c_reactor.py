"""Эксперимент C, «что если» (пункт 3): какой шунтирующий реактор нужен против перенапряжения в районе Бейнеу.

Это не действие диспетчера (реакторов в данных нет), а ориентир: для часов минимума нагрузки каждого дня 2025 г.
(×1,0, состав 2023, уставки по умолчанию) ищется наименьшая мощность реактора Q (Мвар), при которой наибольшее
напряжение в сети ≤ 1,10 о.е. (и отдельно ≤ 1,05). Место — шины 220 кВ или 110 кВ ПС «Бейнеу» (ДОПУЩЕНИЕ: там
сходятся длинные ВЛ 220 кВ и сеть 110 кВ острова Бейнеу). Реактор моделируется отрицательной БСК (ctrl.bsk < 0).
Результат — experiments/exp_c_reactor.json.

Запуск из корня:  .venv\\Scripts\\python experiments\\exp_c_reactor.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import exp_a_load  # noqa: E402
from twin import load_network, run_power_flow  # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_c_reactor.json"
QMAX = 400.0


def max_v(net, scn, bus, q):
    ctrl = json.loads(json.dumps(scn["ctrl"]))
    ctrl["bsk"] = {bus: -q}
    r = run_power_flow({**scn, "ctrl": ctrl}, net)
    return max(r["V"][b] for b in r["live"]) if r["status"] == "ok" else np.nan, r


def needed_q(net, scn, bus, target):
    """Наименьшая Q (бисекция по 1 Мвар), при которой max U ≤ target; None — если не хватает и QMAX."""
    v0, _ = max_v(net, scn, bus, 0.0)
    if v0 <= target:
        return 0.0
    vq, _ = max_v(net, scn, bus, QMAX)
    if not vq <= target:
        return None
    lo, hi = 0.0, QMAX
    while hi - lo > 1.0:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if max_v(net, scn, bus, mid)[0] <= target else (mid, hi)
    return hi


def main() -> int:
    warnings.filterwarnings("ignore")
    net = load_network(ROOT / "data" / "network_real.yaml")
    buses = {b["vn_kv"]: b["id"] for b in net.buses if b["osm"] == "way/181270259" and b["vn_kv"] in (220, 110)}
    load = exp_a_load.hourly_load(2025)
    base = net.raw["meta"]["load_scenarios"]["base"]
    gens_out = [g["id"] for g in net.gens if g.get("scenario")]
    res = {"buses": buses, "days": []}
    for _, g in load.groupby(load["time"].dt.normalize()):
        h = int(g["load_mw"].idxmin())
        L, T = float(load["load_mw"].iloc[h]), float(load["t_c"].iloc[h])
        ctrl = net.default_ctrl()
        ctrl["gP"] = {k: p * L / base for k, p in ctrl["gP"].items()}
        scn = {"T": T, "load": L, "gensOut": gens_out, "ctrl": ctrl}
        row = {"time": str(load["time"].iloc[h]), "load": L, "v0": max_v(net, scn, buses[220], 0)[0]}
        for kv, b in buses.items():
            for target in (1.10, 1.05):
                row[f"q_{kv}_{target}"] = needed_q(net, scn, b, target)
        res["days"].append(row)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8")
    for kv in buses:
        for target in (1.10, 1.05):
            q = [d[f"q_{kv}_{target}"] for d in res["days"]]
            qq = [x for x in q if x is not None]
            print(f"{kv} кВ, U ≤ {target}: нужно (макс по дням) {max(qq) if qq else None} Мвар, медиана {np.median(qq):.0f}; "
                  f"не хватает {QMAX:.0f} Мвар: {sum(x is None for x in q)} дн.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
