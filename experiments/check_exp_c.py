"""Независимая перепроверка результатов эксперимента C (пункт 4).

Для выборки случаев из experiments/exp_c_results.json:
  1) управление «после» восстанавливается из записанных шагов (уставки — на всех генераторах шины, P, ограничение);
  2) режим пересчитывается ядром заново с «правдой» DLR — метрики должны совпасть с записанными;
  3) тот же режим считается в pandapower — |ΔU| < 1e-4 о.е. по всем живым шинам;
  4) ограничение потребителей = Σ (нагрузка шины × доля ограничения); ни одна уставка не вышла за 0,95…1,07,
     ни один генератор — за 0…Pmax.
Отчёт — experiments/check_exp_c_report.md (с --no-shed — check_exp_c_noshed_report.md); код выхода 1 при любом расхождении.

Запуск из корня:  .venv\\Scripts\\python experiments\\check_exp_c.py [--no-shed]
"""
import json
import random
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import exp_c_run as C  # noqa: E402
from twin import run_power_flow  # noqa: E402
from twin.pp_model import run_pp  # noqa: E402

N = 40
TOL_V = 1e-4


def rebuild(case, net):
    """Сценарий «после» (с «правдой» DLR) по записанным шагам."""
    load, rat = C._G["load"], C._G["rat"]
    h, L = case["hour"], case["load"]
    base = net.raw["meta"]["load_scenarios"]["base"]
    ctrl = net.default_ctrl()
    ctrl["gP"] = {g: p * L / base for g, p in ctrl["gP"].items()}
    ctrl["bsk"], ctrl["shed"] = {}, {}
    bus_of = {g["id"]: g["bus"] for g in net.gens}
    for key, d in case["steps"].items():
        kind, k = key.split(":", 1)
        if kind == "vset":
            for g in net.gens:
                if g["bus"] == bus_of[k]:
                    ctrl["vset"][g["id"]] = round(ctrl["vset"][g["id"]] + d, 3)
        elif kind == "gen":
            ctrl["gP"][k] = ctrl["gP"].get(k, 0) + d
        elif kind == "shed":
            ctrl["shed"][k] = round(d, 2)
    gens_out = [g["id"] for g in net.gens if g.get("scenario")] if case["comp"] == "2023" else []
    rating = {l["id"]: float(rat["truth"][l["id"].rsplit("-", 1)[0]][h]) for l in net.lines}
    return {"T": float(load["t_c"].iloc[h]), "load": L, "gensOut": gens_out, "ctrl": ctrl, "ratingA": rating}


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    no_shed = "--no-shed" in (sys.argv[1:] if argv is None else argv)
    src = C.OUT_NOSHED if no_shed else C.OUT
    report = HERE / ("check_exp_c_noshed_report.md" if no_shed else "check_exp_c_report.md")
    C._init()
    net = C._G["net"]
    cases = json.loads(src.read_text(encoding="utf-8"))["cases"]
    rnd = random.Random(2025)
    acted = [c for c in cases if c["n_steps"] > 0]
    sample = rnd.sample(acted, min(N, len(acted)))
    # плюс все случаи с наибольшим ограничением и с перегрузкой после
    sample += sorted(cases, key=lambda c: -c["after"]["shed"])[:5]
    sample += [c for c in cases if c["after"]["overload"] > 0][:5]
    fails, worst_dv, worst_m = [], 0.0, 0.0
    gmax = {g["id"]: g["p_max_mw"] for g in net.gens}
    for c in sample:
        scn = rebuild(c, net)
        r = run_power_flow(scn, net)
        m = C.metrics(r, net)
        for k in ("v_high", "v_low", "overload"):
            if m[k] != c["after"][k]:
                fails.append(f"{c['time']} ×{c['stress']} {c['comp']}: {k} {m[k]} ≠ {c['after'][k]}")
        for k in ("maxV", "minV", "max_loading", "losses", "shed", "score"):
            dv = abs(m[k] - c["after"][k])
            worst_m = max(worst_m, dv)
            if dv > 1e-6 * max(1, abs(c["after"][k])):
                fails.append(f"{c['time']} ×{c['stress']} {c['comp']}: {k} {m[k]:.6g} ≠ {c['after'][k]:.6g}")
        shed = sum(scn["load"] * b["share"] * float(scn["ctrl"]["shed"].get(str(b["id"]), 0)) for b in net.buses)
        if abs(shed - c["after"]["shed"]) > 1e-6:
            fails.append(f"{c['time']}: ограничение {shed:.4f} ≠ {c['after']['shed']:.4f}")
        if any(not 0.95 - 1e-9 <= v <= 1.07 + 1e-9 for v in scn["ctrl"]["vset"].values()):
            fails.append(f"{c['time']}: уставка вне 0,95…1,07")
        if any(not -1e-9 <= p <= gmax[g] + 1e-9 for g, p in scn["ctrl"]["gP"].items()):
            fails.append(f"{c['time']}: P генератора вне 0…Pmax")
        if r["status"] == "ok":
            p = run_pp(scn, net, r["islands"])
            dv = max(abs(p["V"][b] - r["V"][b]) for b in r["live"])
            worst_dv = max(worst_dv, dv)
            if dv > TOL_V:
                fails.append(f"{c['time']} ×{c['stress']} {c['comp']}: pandapower ΔU {dv:.2e}")
    if no_shed and any(c["after"]["shed"] > 1e-9 or any(k.startswith("shed:") for k in c["steps"]) for c in cases):
        fails.append("вариант без ограничения: в результатах есть ограничение потребителей")
    out = ["# Перепроверка результатов эксперимента C" + (" (вариант без ограничения потребителей)" if no_shed else ""),
           "", f"- файл: `{src.name}`",
           f"- случаев: {len(sample)} ({min(N, len(acted))} случайных с действиями + 5 с наибольшим ограничением + "
           f"до 5 с перегрузкой после)",
           f"- пересчёт ядром по восстановленному управлению: наибольшее расхождение метрик {worst_m:.2e}",
           f"- pandapower: наибольшее |ΔU| {worst_dv:.2e} о.е. (допуск {TOL_V})",
           f"- расхождений: {len(fails)}"]
    out += [f"  - {f}" for f in fails[:20]]
    out.append(f"- итог: {'совпадает' if not fails else 'РАСХОЖДЕНИЕ'}")
    report.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
