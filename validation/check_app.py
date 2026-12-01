"""Сверка расчёта приложения (twin/day.py, шаг 5.1) с экспериментами A и C и с pandapower.

  1) нагрузка: twin.day.load_mw на всём 2025 г. = experiments/exp_a_load.hourly_load(2025);
  2) допустимые токи M1–M4 и «правда»: twin.day.ratings на выборке суток 2025 г. = exp_a_ratings.ratings (по часам);
  3) режим и превентивные меры: на выборке случаев эксперимента C (оба варианта) twin.day.scenario/metrics/preventive
     дают те же метрики «до», те же шаги оптимизатора и те же метрики «после» (по M4 и по «правде»);
  4) N-1: столбец «нормальная схема» = day_regime; отключённая цепь действительно отключена; выборка схем N-1
     в pandapower — |ΔU| < 1e-4 о.е.;
  5) время: сутки целиком (погода → нагрузка → токи → режим → N-1) и превентивные меры на все часы.
Отчёт — validation/check_app_report.md; код выхода 1 при любом расхождении.

Запуск из корня:  .venv\\Scripts\\python validation\\check_app.py
"""
import json
import random
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from twin import day as D  # noqa: E402
from twin import run_power_flow  # noqa: E402
from twin.pp_model import run_pp  # noqa: E402
import exp_a_load  # noqa: E402
import exp_a_ratings as A  # noqa: E402

REPORT = HERE / "check_app_report.md"
TOL = 1e-9
N_DAYS, N_CASES, N_PP = 8, 8, 12
DAY = date(2025, 7, 12)        # сутки для N-1 и замера времени (жара, есть перегрузки в эксперименте A)


def rel(a, b):
    return abs(a - b) / max(1.0, abs(b))


def main() -> int:
    warnings.filterwarnings("ignore")
    fails, out = [], ["# Сверка расчёта приложения (twin/day.py)", ""]
    rnd = random.Random(51)

    # 1) нагрузка
    ref = exp_a_load.hourly_load(2025)
    mine = D.load_mw(ref["time"], ref["t_c"].to_numpy())
    d_load = float(np.max(np.abs(mine - ref["load_mw"].to_numpy())))
    m = D.load_model()
    out.append(f"1. Нагрузка 2025 г. ({len(ref)} ч): наибольшее |Δ| {d_load:.2e} МВт; a = {m['a']:.3f} "
               f"(эксп. A {ref.attrs['a']:.3f}), b = {m['b']:.4f} ({ref.attrs['b']:.4f})")
    if d_load > TOL * 1000:
        fails.append(f"нагрузка: |Δ| {d_load:.2e} МВт")

    # 2) допустимые токи
    raw = yaml.safe_load((ROOT / "data" / "network_real.yaml").read_text(encoding="utf-8"))
    rat_a, _, _ = A.ratings(raw)
    days = sorted(rnd.sample(range(365), N_DAYS))
    d_rat = 0.0
    for k in days:
        d = date(2025, 1, 1) + (date(2025, 1, 2) - date(2025, 1, 1)) * k
        fc, tr = D.forecast(d), D.truth(d)
        rat, _ = D.ratings(fc, D.bands(fc), tr)
        h0 = k * 24
        for meth in rat:
            for r, arr in rat[meth].items():
                d_rat = max(d_rat, float(np.max(np.abs(arr - rat_a[meth][r][h0:h0 + 24]))))
    out.append(f"2. Допустимые токи: {N_DAYS} суток × 5 методов × {len(rat['M1'])} маршрутов × 24 ч — "
               f"наибольшее |Δ| {d_rat:.2e} А")
    if d_rat > 1e-6:
        fails.append(f"допустимые токи: |Δ| {d_rat:.2e} А")

    # 3) режим и превентивные меры против эксперимента C
    load = ref
    worst = 0.0
    n_checked = steps_ok = 0
    for fname, no_shed in (("exp_c_results.json", False), ("exp_c_results_noshed.json", True)):
        cases = json.loads((ROOT / "experiments" / fname).read_text(encoding="utf-8"))["cases"]
        for c in rnd.sample(cases, N_CASES):
            h = c["hour"]
            rt = {l["id"]: float(rat_a["truth"][D.route(l["id"])][h]) for l in D.network().lines}
            r4 = {l["id"]: float(rat_a["M4"][D.route(l["id"])][h]) for l in D.network().lines}
            T = float(load["t_c"].iloc[h])
            scn = D.scenario(float(load["load_mw"].iloc[h]), T, r4, c["comp"], c["stress"])
            before = D.metrics(run_power_flow({**scn, "ratingA": rt}, D.network()))
            p = D.preventive(scn, rt, no_shed=no_shed)
            tag = f"{fname} {c['time']} ×{c['stress']} {c['comp']}"
            if p["steps"] != c["steps"]:
                fails.append(f"{tag}: шаги {p['steps']} ≠ {c['steps']}")
            else:
                steps_ok += 1
            for name, mine_m, ref_m in (("до", before, c["before"]), ("после по M4", p["after_decision"],
                                        c["after_decision"]), ("после", p["after"], c["after"])):
                for k2, v in ref_m.items():
                    if isinstance(v, (int, float)) and v is not None:
                        e = rel(mine_m[k2], v)
                        worst = max(worst, e)
                        if e > TOL:
                            fails.append(f"{tag}: {name} {k2} {mine_m[k2]} ≠ {v}")
                    elif mine_m[k2] != v:
                        fails.append(f"{tag}: {name} {k2} {mine_m[k2]} ≠ {v}")
            n_checked += 1
    out.append(f"3. Эксперимент C: {n_checked} случаев (по {N_CASES} из вариантов A и B) — шаги оптимизатора "
               f"совпали в {steps_ok} из {n_checked}; наибольшее относительное расхождение метрик {worst:.2e}")

    # 4) N-1 и pandapower
    t0 = time.time()
    fc, tr = D.forecast(DAY), D.truth(DAY)
    b = D.bands(fc)
    ld = D.day_load(b, tr)
    rat, _ = D.ratings(fc, b, tr)
    loads, temps = ld["load_p50"].to_numpy(), ld["t_p50"].to_numpy()
    reg = D.day_regime(loads, temps, rat)
    t_reg = time.time() - t0
    t1 = time.time()
    n = D.n1(loads, temps, rat)
    t_n1 = time.time() - t1
    d_base = max(abs(n["max_loading"][h, 0] - reg[h][2]["max_loading"]) + abs(n["minV"][h, 0] - reg[h][2]["minV"])
                 for h in range(24))
    if d_base > TOL:
        fails.append(f"N-1: нормальная схема ≠ day_regime ({d_base:.2e})")
    conts = D.contingencies()
    worst_pp, n_pp = 0.0, 0
    for _ in range(N_PP):
        h, j = rnd.randrange(24), rnd.randrange(1, len(conts))
        scn = D.scenario(loads[h], temps[h], D.line_ratings(rat["M4"], h), "2023", 1.0, conts[j])
        r = run_power_flow(scn, D.network())
        if not r["flows"][conts[j][0]].get("out"):
            fails.append(f"N-1: цепь {conts[j][0]} не отключена")
        if r["status"] == "ok":
            p = run_pp(scn, D.network(), r["islands"])
            worst_pp = max(worst_pp, max(abs(p["V"][x] - r["V"][x]) for x in r["live"]))
            n_pp += 1
    if worst_pp > 1e-4:
        fails.append(f"N-1: pandapower |ΔU| {worst_pp:.2e}")
    out.append(f"4. N-1 ({DAY:%d.%m.%Y}, 24 ч × {len(conts)} схем): нормальная схема = режим по часам "
               f"(|Δ| {d_base:.1e}); схем с нарушениями {int(n['bad'].sum())}; pandapower на {n_pp} схемах — "
               f"наибольшее |ΔU| {worst_pp:.2e} о.е.")

    # 5) время
    t2 = time.time()
    bad_h = [h for h in range(24) if D.violated(reg[h][2])]
    for h in bad_h:
        D.preventive(reg[h][0], D.line_ratings(rat["truth"], h))
    t_opt = time.time() - t2
    total = t_reg + t_n1
    out.append(f"5. Время ({DAY:%d.%m.%Y}): погода, нагрузка, токи и режим — {t_reg:.1f} с; N-1 — {t_n1:.1f} с; "
               f"итого {total:.1f} с (цель ≤ 60 с); превентивные меры для {len(bad_h)} часов с нарушениями — "
               f"{t_opt:.1f} с")
    if total > 60:
        fails.append(f"время суток с N-1 {total:.0f} с > 60 с")

    out += ["", f"- расхождений: {len(fails)}"] + [f"  - {f}" for f in fails[:30]]
    out.append(f"- итог: {'совпадает' if not fails else 'РАСХОЖДЕНИЕ'}")
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
