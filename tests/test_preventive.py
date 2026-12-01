"""Превентивная оптимизация (twin.preventive) — эксперимент C."""
import copy
import json
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from twin import load_network, run_power_flow  # noqa: E402
from twin.preventive import Optimizer, score  # noqa: E402

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def proto():
    return load_network()


@pytest.fixture(scope="module")
def real():
    return load_network(ROOT / "data" / "network_real.yaml")


def _case(k):
    c = json.loads((ROOT / "validation" / "cases.json").read_text(encoding="utf-8"))["cases"][k]
    return {"T": c["T"], "load": c["load"], "linesOut": c["linesOut"], "gensOut": c["gensOut"],
            "ctrl": copy.deepcopy(c["ctrl"])}


def test_bus_keys_int_and_str_equivalent(proto):
    """БСК с ключом-числом и ключом-строкой дают один и тот же режим (ошибка, найденная при сверке с JS)."""
    scn = _case(4)
    a, b = copy.deepcopy(scn), copy.deepcopy(scn)
    a["ctrl"]["bsk"] = {"4": 10}
    b["ctrl"]["bsk"] = {4: 10}
    ra, rb = run_power_flow(a, proto), run_power_flow(b, proto)
    assert ra["V"] == pytest.approx(rb["V"])
    opt = Optimizer(proto, mode="js")
    c = opt.apply({"gP": {}, "vset": {}, "bsk": {"4": 0}, "shed": {}}, ("bsk", 4, 5))
    assert c["bsk"] == {"4": 5}
    # optimize() приводит ключи исходного сценария к строкам
    res = opt.optimize({**scn, "ctrl": {**scn["ctrl"], "bsk": {4: 0}}}, max_steps=0)
    assert res["ctrl"]["bsk"] == {"4": 0}


def test_optimize_never_worsens_objective(proto):
    for k in (0, 4, 7):
        res = Optimizer(proto, mode="js").optimize(_case(k), max_steps=8)
        assert res["objective"] <= res["start_objective"] + 1e-9
        assert res["result"]["score"] == pytest.approx(score(res["result"], proto))


def test_real_mode_action_set(real):
    opt = Optimizer(real, mode="real")
    slack_bus = {g["bus"] for g in real.gens if g["slack"]}
    by_id = {g["id"]: g for g in real.gens}
    assert opt.bsk_buses == []
    for g in opt.p_gens:
        assert by_id[g]["bus"] not in slack_bus and not by_id[g].get("fixed_p")
    # все генераторы одной шины — в одной группе уставки
    for grp in opt.v_groups:
        assert len({by_id[g]["bus"] for g in grp}) == 1
    acts = opt.actions({"gensOut": []}, real.default_ctrl() | {"bsk": {}, "shed": {}})
    assert {a[0] for a in acts} <= {"gen", "vset", "shed"}


def test_real_mode_fixes_overvoltage_at_low_load(real):
    """При малой нагрузке (×0,8 базы) оптимизатор снимает перенапряжения > 1,10 о.е."""
    L = real.raw["meta"]["load_scenarios"]["min"]
    base = real.raw["meta"]["load_scenarios"]["base"]
    ctrl = real.default_ctrl()
    ctrl["gP"] = {g: p * L / base for g, p in ctrl["gP"].items()}
    scn = {"T": 10.0, "load": L, "gensOut": [g["id"] for g in real.gens if g.get("scenario")], "ctrl": ctrl}
    r0 = run_power_flow(scn, real)
    assert max(r0["V"][b] for b in r0["live"]) > 1.10
    res = Optimizer(real, mode="real").optimize(scn)
    r1 = res["result"]
    assert r1["status"] == "ok"
    assert max(r1["V"][b] for b in r1["live"]) <= 1.10 + 1e-9
    assert res["objective"] < res["start_objective"]


def test_real_mode_without_shed_fixes_overvoltage(real):
    """Вариант B эксперимента C: без ограничения потребителей перенапряжение снимается одними уставками."""
    L = real.raw["meta"]["load_scenarios"]["min"]
    base = real.raw["meta"]["load_scenarios"]["base"]
    ctrl = real.default_ctrl()
    ctrl["gP"] = {g: p * L / base for g, p in ctrl["gP"].items()}
    scn = {"T": 10.0, "load": L, "gensOut": [g["id"] for g in real.gens if g.get("scenario")], "ctrl": ctrl}
    opt = Optimizer(real, mode="real")
    opt.shed_buses = []
    res = opt.optimize(scn)
    assert all(a[0] != "shed" for a in res["steps"])
    r1 = res["result"]
    assert r1["status"] == "ok" and r1["shedMW"] == 0
    assert max(r1["V"][b] for b in r1["live"]) <= 1.10 + 1e-9
    assert min(r1["V"][b] for b in r1["live"]) >= 0.90 - 1e-9
