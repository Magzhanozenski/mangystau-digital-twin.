"""Сверка переноса превентивной оптимизации (эксперимент C, пункт 1).

На network.yaml (условная сеть прототипа) JS optimize() и Python twin.preventive (режим "js") запускаются на одних и
тех же сценариях из validation/cases.json; сравниваются последовательность действий и итоговая цель.
Отчёт — experiments/check_exp_c_port_report.md; код выхода 1 — если совпало меньше 95 % сценариев.

Запуск из корня:  .venv\\Scripts\\python experiments\\check_exp_c_port.py   (нужен Node.js и validation/cases.json)
"""
import json
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from twin import load_network  # noqa: E402
from twin.preventive import Optimizer  # noqa: E402

REPORT = Path(__file__).resolve().parent / "check_exp_c_port_report.md"
N = 60
JS = r"""
const E = require('./core_js/engine2.js');
const cases = JSON.parse(require('fs').readFileSync('validation/cases.json', 'utf8')).cases;
const pick = JSON.parse(process.argv[1]);
const out = pick.map(k => {
  const c = cases[k];
  const o = E.optimize({T: c.T, load: c.load, linesOut: c.linesOut, gensOut: c.gensOut, ctrl: c.ctrl});
  const r = o.result;
  return {k, steps: o.steps.map(a => [a.kind, a.id ?? a.bus, a.d]), score: r.score, shed: r.shedMW, losses: r.losses};
});
console.log(JSON.stringify(out));
"""


def main() -> int:
    warnings.filterwarnings("ignore")
    cases = json.loads((ROOT / "validation" / "cases.json").read_text(encoding="utf-8"))["cases"]
    # сценарии с разными статусами: половина — с нарушениями
    bad = [k for k, c in enumerate(cases) if c["status"] != "ok"][:N // 4]
    ok = [k for k, c in enumerate(cases) if c["status"] == "ok"][: N - len(bad)]
    pick = sorted(bad + ok)
    r = subprocess.run(["node", "-e", JS, json.dumps(pick)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        print(r.stderr)
        return 1
    js = {x["k"]: x for x in json.loads(r.stdout.strip().splitlines()[-1])}
    net = load_network()
    opt = Optimizer(net, mode="js")
    same_steps = same_obj = 0
    diffs = []
    nonzero = 0
    for k in pick:
        c = cases[k]
        scn = {"T": c["T"], "load": c["load"], "linesOut": c["linesOut"], "gensOut": c["gensOut"],
               "ctrl": json.loads(json.dumps(c["ctrl"]))}
        res = opt.optimize(scn)
        py_steps = [[a[0], (a[1][0] if isinstance(a[1], tuple) else a[1]), a[2]] for a in res["steps"]]
        js_steps = [[s[0], s[1], s[2]] for s in js[k]["steps"]]
        nonzero += bool(js_steps)
        st = [[s[0], str(s[1]), round(s[2], 6)] for s in py_steps] == [[s[0], str(s[1]), round(s[2], 6)] for s in js_steps]
        rr = res["result"]
        so = abs(rr["score"] - js[k]["score"]) <= 1e-6 * max(1, abs(js[k]["score"])) and abs(rr["shedMW"] - js[k]["shed"]) < 1e-6
        same_steps += st
        same_obj += so
        if not (st and so):
            diffs.append((k, js_steps[:6], py_steps[:6], js[k]["score"], rr["score"]))
    share = same_steps / len(pick)
    out = ["# Сверка переноса превентивной оптимизации (JS → Python)", "",
           f"- сценариев: {len(pick)} (из validation/cases.json; не сошедшихся/на пределе — {len(bad)}); "
           f"с хотя бы одним действием в JS — {nonzero}",
           f"- совпала последовательность действий: {same_steps} из {len(pick)} ({100 * share:.0f} %)",
           f"- совпали итоговые score и ограничение потребителей: {same_obj} из {len(pick)}"]
    for d in diffs[:10]:
        out.append(f"  - сценарий {d[0]}: JS {d[1]} (score {d[3]:.4g}) — Python {d[2]} (score {d[4]:.4g})")
    ok_all = share >= 0.95
    out.append(f"- итог: {'перенос совпадает' if ok_all else 'РАСХОЖДЕНИЕ'}")
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
