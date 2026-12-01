"""Эксперимент C: сеть до и после превентивной оптимизации (пункт 2).

network_real, 2025 г.: для каждого выбранного дня — час минимума и час максимума нагрузки (модель exp_a_load);
нагрузка ×1,0 и ×1,5; состав генерации 2023 (без ГПЭС Жанаозен) и 2026 (с ГПЭС). Решения оптимизатора
(twin.preventive, режим "real": уставки напряжения, ГПЭС, ограничение потребителей) — по осторожному DLR прогноза
(M4 эксперимента A); оценка «до» и «после» — по «правде» (DLR по фактической погоде). Нормальная схема.
Результаты по случаям — experiments/exp_c_results.json.

Вариант --no-shed: тот же оптимизатор без действия «ограничение потребителей» (остаются уставки и P генераторов);
результаты — experiments/exp_c_results_noshed.json. Нужен, потому что в основном варианте ограничение выбирается
ради штрафа за зону предупреждения 0,95…1,05 (веса цели прототипа — допущение), а не ради устранения нарушений.

Запуск из корня:  .venv\\Scripts\\python experiments\\exp_c_run.py [--day-step 3] [--workers 10] [--no-shed]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = Path(__file__).resolve().parent / "exp_c_results.json"
OUT_NOSHED = Path(__file__).resolve().parent / "exp_c_results_noshed.json"
STRESS = (1.0, 1.5)
COMPOSITIONS = ("2023", "2026")
_G = {}


def _init():
    """Данные процесса-работника: сеть, допустимые токи по маршрутам, нагрузка."""
    warnings.filterwarnings("ignore")
    import yaml
    import exp_a_load
    import exp_a_ratings as A
    from twin import load_network
    net = load_network(ROOT / "data" / "network_real.yaml")
    raw = yaml.safe_load((ROOT / "data" / "network_real.yaml").read_text(encoding="utf-8"))
    rat, _, _ = A.ratings(raw)
    _G.update(net=net, rat=rat, load=exp_a_load.hourly_load(2025))


def metrics(r: dict, net) -> dict:
    lim = net.model["voltage_limits_pu"]
    from twin.preventive import score
    live = r["live"]
    V = [r["V"][b] for b in live]
    over = [f for f in r["flows"].values() if not f.get("out") and not f.get("dead") and f["loading"] > 1]
    return {"status": r["status"], "score": score(r, net),
            "v_high": sum(v > lim["crit_high"] for v in V), "v_low": sum(v < lim["crit_low"] for v in V),
            "overload": len(over), "max_loading": max([0.0] + [f["loading"] for f in r["flows"].values() if not f.get("out")]),
            "minV": min(V) if V else None, "maxV": max(V) if V else None, "losses": r.get("losses"),
            "shed": r["shedMW"], "unserved": r["unserved"] + r["achr"]}


def optimizer(net, no_shed: bool = False):
    """Оптимизатор эксперимента C; no_shed — без ограничения потребителей."""
    from twin.preventive import Optimizer
    opt = Optimizer(net, mode="real")
    if no_shed:
        opt.shed_buses = []
    return opt


def case(args):
    hour, stress, comp, no_shed = (*args, False)[:4]
    from twin import run_power_flow
    net, rat, load = _G["net"], _G["rat"], _G["load"]
    L = float(load["load_mw"].iloc[hour]) * stress
    T = float(load["t_c"].iloc[hour])
    base = net.raw["meta"]["load_scenarios"]["base"]
    ctrl = net.default_ctrl()
    ctrl["gP"] = {g: p * L / base for g, p in ctrl["gP"].items()}
    gens_out = [g["id"] for g in net.gens if g.get("scenario")] if comp == "2023" else []
    rating = {m: {l["id"]: float(rat[m][l["id"].rsplit("-", 1)[0]][hour]) for l in net.lines} for m in ("truth", "M4")}
    scn = {"T": T, "load": L, "gensOut": gens_out, "ctrl": ctrl}
    before = run_power_flow({**scn, "ratingA": rating["truth"]}, net)
    t0 = time.time()
    opt = optimizer(net, no_shed).optimize({**scn, "ratingA": rating["M4"]})
    after = run_power_flow({**scn, "ctrl": opt["ctrl"], "ratingA": rating["truth"]}, net)
    steps = {}
    for a in opt["steps"]:
        key = a[0] + (":" + (a[1][0] if isinstance(a[1], tuple) else str(a[1])))
        steps[key] = round(steps.get(key, 0) + a[2], 3)
    return {"hour": hour, "time": str(load["time"].iloc[hour]), "stress": stress, "comp": comp, "load": L, "T": T,
            "before": metrics(before, net), "after": metrics(after, net), "after_decision": metrics(opt["result"], net),
            "steps": steps, "n_steps": len(opt["steps"]), "seconds": round(time.time() - t0, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day-step", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no-shed", action="store_true", help="без ограничения потребителей")
    args = ap.parse_args(argv)
    out = OUT_NOSHED if args.no_shed else OUT
    import exp_a_load
    load = exp_a_load.hourly_load(2025)
    day = load["time"].dt.normalize()
    hours = []
    for i, (_, g) in enumerate(load.groupby(day)):
        if i % args.day_step:
            continue
        hours += [int(g["load_mw"].idxmin()), int(g["load_mw"].idxmax())]
    tasks = [(h, s, c, args.no_shed) for h in hours for s in STRESS for c in COMPOSITIONS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex:
        res = list(ex.map(case, tasks, chunksize=4))
    out.write_text(json.dumps({"day_step": args.day_step, "no_shed": args.no_shed, "cases": res, "seconds": round(time.time() - t0, 1)},
                              ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"случаев {len(res)}, время {time.time() - t0:.0f} с")
    for s in STRESS:
        for c in COMPOSITIONS:
            x = [r for r in res if r["stress"] == s and r["comp"] == c]
            b = sum(r["before"]["v_high"] + r["before"]["v_low"] + r["before"]["overload"] > 0 for r in x)
            a = sum(r["after"]["v_high"] + r["after"]["v_low"] + r["after"]["overload"] > 0 for r in x)
            print(f"×{s} {c}: случаев {len(x)}; с нарушениями до {b}, после {a}; ограничение после "
                  f"{np.mean([r['after']['shed'] for r in x]):.2f} МВт в среднем")
    return 0


if __name__ == "__main__":
    sys.exit(main())
