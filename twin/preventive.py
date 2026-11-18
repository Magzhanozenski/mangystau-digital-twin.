"""Превентивная оптимизация режима (перенос optimize() из core_js/engine2.js) — этап 4, эксперимент C.

Оценка режима score — как в прототипе: обесточение 50/МВт, АЧР 50/МВт, предел P–V 1e4·(1 − λ) + 1e3, несходимость 5e3;
при сошедшемся режиме — напряжения 400·max(0, 0,95 − U) + 2000·max(0, 0,90 − U) + 400·max(0, U − 1,05) по живым
шинам, загрузка 50·max(0, k − 0,9) + 600·max(0, k − 1) по включённым элементам, превышение Pmax балансирующего 10/МВт.
Цель = 100·score + 60·ограничение (МВт) + потери + 0,15·Σ БСК (Мвар) + стоимость загрузки местной генерации.
Поиск — жадный: на каждом шаге — лучшее из возможных действий, если оно снижает цель больше чем на 1e-6.

Наборы действий (mode):
  "js"   — как в прототипе для network.yaml: P местных станций ±5 МВт (стоимость 0,3/МВт мощности), уставки
           напряжения +0,01 до 1,07, БСК +5 Мвар на шинах 4, 5, 6, 7, 8, 3 (до 20), ограничение +5 % на шинах 2–8 (до 50 %);
  "real" — для network_real (эксперимент C): уставка напряжения шины генераторов ±0,01 в пределах 0,95…1,07 (все
           генераторы шины вместе), P генераторов не на шине балансирующего ±5 МВт (стоимость 0,3/МВт отклонения от
           базовой загрузки), ограничение +5 % на шинах с нагрузкой (до 50 %); БСК и реакторов нет.
"""
from __future__ import annotations

import copy

from .network import Network
from .powerflow import run_power_flow

JS_BSK_BUSES = [4, 5, 6, 7, 8, 3]
JS_SHED_BUSES = [2, 3, 4, 5, 6, 7, 8]


def score(r: dict, net: Network, include_trafos: bool = True) -> float:
    """Штрафная оценка режима, как score в runPowerFlow прототипа."""
    lim = net.model["voltage_limits_pu"]
    s = 50 * r["unserved"] + 50 * r["achr"]
    for kind, _, val in r["violations"]:
        if kind == "pv_limit":
            s += 1e4 * (1 - val) + 1e3
    s += 5e3 * sum(1 for isl in r["islands"] if isl.get("method") == "numerical")
    if r["status"] == "ok":
        for b in r["live"]:
            v = r["V"][b]
            s += 400 * max(0, lim["warn_low"] - v) + 2000 * max(0, lim["crit_low"] - v) + 400 * max(0, v - lim["warn_high"])
        for f in r["flows"].values():
            if f.get("out") or f.get("dead") or (f.get("kind") == "trafo" and not include_trafos):
                continue
            s += 50 * max(0, f["loading"] - 0.9) + 600 * max(0, f["loading"] - 1)
        for g in r["gen"].values():
            if not g.get("out") and g.get("slack") and g["P"] > g["Pmax"] + 0.5:
                s += 10 * (g["P"] - g["Pmax"])
    return s


class Optimizer:
    def __init__(self, net: Network, mode: str = "js", include_trafos: bool = True):
        self.net, self.mode, self.include_trafos = net, mode, include_trafos
        slack_bus = {g["bus"] for g in net.gens if g["slack"]}
        if mode == "js":
            self.p_gens = [g["id"] for g in net.gens if not g["slack"]]
            self.v_groups = [[g["id"]] for g in net.gens]
            self.bsk_buses, self.shed_buses = JS_BSK_BUSES, JS_SHED_BUSES
        else:
            self.p_gens = [g["id"] for g in net.gens if not g["slack"] and g["bus"] not in slack_bus and not g.get("fixed_p")]
            by_bus = {}
            for g in net.gens:
                by_bus.setdefault(g["bus"], []).append(g["id"])
            self.v_groups = list(by_bus.values())
            self.bsk_buses = []
            self.shed_buses = [b["id"] for b in net.buses if b["share"] > 0]

    def evaluate(self, scn: dict, ctrl: dict, base_gp: dict) -> tuple[float, dict]:
        r = run_power_flow({**scn, "ctrl": ctrl}, self.net)
        sc = score(r, self.net, self.include_trafos)
        r["score"] = sc
        # как objective() прототипа: режим на пределе P–V и несошедшийся — отдельные большие цели
        if r["status"] == "pv_limit":
            return 1e6 * (2 - (r["lambdaMax"] or 0)) + r["shedMW"] * 100, r
        if r["status"] == "numerical":
            return 1.5e6 + r["shedMW"] * 100, r
        obj = sc * 100 + r["shedMW"] * 60 + r["losses"] + sum(ctrl["bsk"].values()) * 0.15
        if self.mode == "js":
            obj += sum(r["gen"][g]["P"] for g in ("G2", "G3") if g in r["gen"] and not r["gen"][g].get("out"))  * 0.3
        else:
            obj += sum(abs(ctrl["gP"].get(g, 0) - base_gp.get(g, 0)) for g in self.p_gens) * 0.3
        return obj, r

    def actions(self, scn: dict, ctrl: dict) -> list:
        gmax = {g["id"]: g["p_max_mw"] for g in self.net.gens}
        out = set(scn.get("gensOut", []))
        acts = []
        for g in self.p_gens:
            if g in out:
                continue
            p = ctrl["gP"].get(g, 0)
            if p < gmax[g]:
                acts.append(("gen", g, 5))
            if p > 0:
                acts.append(("gen", g, -5))
        for grp in self.v_groups:
            live = [g for g in grp if g not in out]
            if not live:
                continue
            v = ctrl["vset"][live[0]]
            if v < 1.07:
                acts.append(("vset", tuple(live), 0.01))
            if self.mode == "real" and v > 0.95:
                acts.append(("vset", tuple(live), -0.01))
        for b in self.bsk_buses:
            if ctrl["bsk"].get(str(b), 0) < 20:
                acts.append(("bsk", b, 5))
        for b in self.shed_buses:
            if ctrl["shed"].get(str(b), 0) < 0.5:
                acts.append(("shed", b, 0.05))
        return acts

    def apply(self, ctrl: dict, a) -> dict:
        c = copy.deepcopy(ctrl)
        kind, key, d = a
        if kind == "gen":
            pmax = next(g["p_max_mw"] for g in self.net.gens if g["id"] == key)
            c["gP"][key] = max(0, min(pmax, c["gP"].get(key, 0) + d))
        elif kind == "vset":
            for g in key:
                c["vset"][g] = round(c["vset"][g] + d, 3)
        elif kind == "bsk":
            c["bsk"][str(key)] = c["bsk"].get(str(key), 0) + d
        elif kind == "shed":
            c["shed"][str(key)] = round(c["shed"].get(str(key), 0) + d, 2)
        return c

    def optimize(self, scn: dict, max_steps: int = 40) -> dict:
        ctrl = copy.deepcopy(scn.get("ctrl") or self.net.default_ctrl())
        # ключи шин — строками, как в JSON-сценариях (иначе 4 и "4" — разные записи, и расчёт видит только "4")
        ctrl["bsk"] = {str(k): v for k, v in (ctrl.get("bsk") or {}).items()}
        ctrl["shed"] = {str(k): v for k, v in (ctrl.get("shed") or {}).items()}
        base_gp = dict(ctrl["gP"])
        best, cur = self.evaluate(scn, ctrl, base_gp)
        start = (best, cur)
        steps = []
        for _ in range(max_steps):
            pick = None
            for a in self.actions(scn, ctrl):
                c2 = self.apply(ctrl, a)
                o, r = self.evaluate(scn, c2, base_gp)
                if o < (pick[0] if pick else best) - 1e-6:
                    pick = (o, r, c2, a)
            if not pick:
                break
            best, cur, ctrl = pick[0], pick[1], pick[2]
            steps.append(pick[3])
        return {"ctrl": ctrl, "result": cur, "objective": best, "steps": steps, "start_objective": start[0],
                "start": start[1]}
