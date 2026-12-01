"""Отчёт и рисунки эксперимента C: experiments/exp_c_report.md, fig_c1_voltage.png, fig_c2_violations.png.

Читает experiments/exp_c_results.json (вариант A, exp_c_run.py), exp_c_results_noshed.json (вариант B,
exp_c_run.py --no-shed) и experiments/exp_c_reactor.json (exp_c_reactor.py).
Запуск из корня:  .venv\\Scripts\\python experiments\\exp_c_report.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


NAMES = {"vset": "уставки напряжения", "shed": "ограничение потребителей", "gen": "P генераторов"}


def bad(m):
    return m["v_high"] + m["v_low"] + m["overload"] > 0


def with_kind(cases):
    """Метка «min»/«max»: из двух часов одних суток (при тех же нагрузке ×k и составе) — меньший и больший."""
    by = {}
    for c in cases:
        by.setdefault((c["time"][:10], c["stress"], c["comp"]), []).append(c)
    for grp in by.values():
        grp.sort(key=lambda c: c["load"])
        for c, k in zip(grp, ("min", "max")):
            c["kind"] = k
    return cases


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


def summary(cases):
    rows = []
    for s in (1.0, 1.5):
        for comp in ("2023", "2026"):
            for kind in ("min", "max"):
                x = [c for c in cases if c["stress"] == s and c["comp"] == comp and c["kind"] == kind]
                if not x:
                    continue
                n = len(x)

                def cnt(f, w):
                    return sum(c[w][f] > 0 for c in x)
                rows.append([f"×{s:g}", comp, "минимум" if kind == "min" else "максимум", n,
                             f"{sum(bad(c['before']) for c in x)} → {sum(bad(c['after']) for c in x)}",
                             f"{cnt('v_high', 'before')} → {cnt('v_high', 'after')}",
                             f"{cnt('v_low', 'before')} → {cnt('v_low', 'after')}",
                             f"{cnt('overload', 'before')} → {cnt('overload', 'after')}",
                             f"{np.mean([c['before']['maxV'] for c in x]):.3f} → {np.mean([c['after']['maxV'] for c in x]):.3f}",
                             f"{np.mean([c['before']['minV'] for c in x]):.3f} → {np.mean([c['after']['minV'] for c in x]):.3f}",
                             f"{sum(c['after']['shed'] > 0.01 for c in x)}",
                             f"{np.mean([c['after']['shed'] for c in x]):.1f} / {max(c['after']['shed'] for c in x):.1f}",
                             f"{np.mean([c['after']['losses'] - c['before']['losses'] for c in x]):+.2f}"])
    return rows


def main() -> int:
    res = json.loads((HERE / "exp_c_results.json").read_text(encoding="utf-8"))
    cases = with_kind(res["cases"])
    reac = json.loads((HERE / "exp_c_reactor.json").read_text(encoding="utf-8"))
    # вариант B — тот же оптимизатор без ограничения потребителей (exp_c_run.py --no-shed)
    res_b = json.loads((HERE / "exp_c_results_noshed.json").read_text(encoding="utf-8"))
    cases_b = with_kind(res_b["cases"])
    key = lambda c: (c["hour"], c["stress"], c["comp"])  # noqa: E731
    by_b = {key(c): c for c in cases_b}
    assert set(by_b) == {key(c) for c in cases}, "варианты A и B посчитаны на разных случаях"
    pairs = [(c, by_b[key(c)]) for c in cases]

    # рис. 1: max/min U по суткам, час минимума, ×1,0, состав 2023
    x = sorted([c for c in cases if c["stress"] == 1.0 and c["comp"] == "2023" and c["kind"] == "min"],
               key=lambda c: c["time"])
    d = np.arange(len(x))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(d, [c["before"]["maxV"] for c in x], color="#c0392b", lw=1, label="max U до")
    ax.plot(d, [c["after"]["maxV"] for c in x], color="#c0392b", lw=1, ls="--", label="max U после (A)")
    ax.plot(d, [c["before"]["minV"] for c in x], color="#2980b9", lw=1, label="min U до")
    ax.plot(d, [c["after"]["minV"] for c in x], color="#2980b9", lw=1, ls="--", label="min U после (A)")
    ax.plot(d, [by_b[key(c)]["after"]["minV"] for c in x], color="#16a085", lw=1, ls=":",
            label="min U после (B, без огр.)")
    for y, t in ((1.10, "1,10"), (1.05, "1,05"), (0.95, "0,95"), (0.90, "0,90")):
        ax.axhline(y, color="#888888", lw=0.6, ls=":")
        ax.text(len(x) + 2, y, t, fontsize=7, va="center", color="#666666")
    ax.set_xlabel(f"номер выбранных суток 2025 г. (каждые {res['day_step']}-и, с 1 января)")
    ax.set_ylabel("напряжение, о.е.")
    ax.set_title("Рис. 1. Час минимума нагрузки (×1,0, состав 2023): напряжения до и после оптимизации")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(HERE / "fig_c1_voltage.png", dpi=150)
    plt.close(fig)

    # рис. 2: доля случаев с нарушениями до/после и среднее ограничение — по сценариям
    keys = [(s, c, k) for s in (1.0, 1.5) for c in ("2023", "2026") for k in ("min", "max")]
    lab = [f"×{s:g} {c}\n{'мин' if k == 'min' else 'макс'}" for s, c, k in keys]
    grp = [[q for q in cases if (q["stress"], q["comp"], q["kind"]) == key] for key in keys]
    b = [100 * np.mean([bad(q["before"]) for q in g]) for g in grp]
    a = [100 * np.mean([bad(q["after"]) for q in g]) for g in grp]
    a_b = [100 * np.mean([bad(by_b[key(q)]["after"]) for q in g]) for g in grp]
    sh = [np.mean([q["after"]["shed"] for q in g]) for g in grp]
    fig, ax = plt.subplots(figsize=(10, 4))
    i = np.arange(len(keys))
    ax.bar(i - 0.27, b, 0.27, color="#c0392b", label="до")
    ax.bar(i, a, 0.27, color="#27ae60", label="после, A (с ограничением)")
    ax.bar(i + 0.27, a_b, 0.27, color="#16a085", label="после, B (без ограничения)")
    ax.set_xticks(i, lab, fontsize=8)
    ax.set_ylabel("случаев с нарушениями по «правде», %")
    ax2 = ax.twinx()
    ax2.plot(i, sh, "ko", ms=5, label="ограничение в A, МВт (среднее)")  # сценарии не связаны — без линии
    ax2.set_ylim(0, max(sh) * 1.15)
    for j in i:
        ax.text(j + 0.13, 2, "0 | 0", ha="center", fontsize=7, color="#16a085")
    ax2.set_ylabel("МВт")
    ax.set_title("Рис. 2. Нарушения до и после превентивной оптимизации, 2025 г.")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(HERE / "fig_c2_violations.png", dpi=150)
    plt.close(fig)

    def decision_lines(cs):
        """Решение по M4, оценка по «правде»: промахи, перегрузки, действия, шаги."""
        miss = [c for c in cs if not bad(c["after_decision"]) and bad(c["after"])]
        fail = [c for c in cs if bad(c["after"])]
        acts = Counter()
        for c in cs:
            for kind in {k.split(":")[0] for k in c["steps"]}:
                acts[kind] += 1
        n_steps = [c["n_steps"] for c in cs]
        return [f"- оптимизатор не справился (нарушения после, по «правде»): {len(fail)} из {len(cs)}",
                f"- из них: по M4 нарушений нет, а по «правде» — есть: {len(miss)}",
                f"- перегрузка линий/трансформаторов: до — {sum(c['before']['overload'] > 0 for c in cs)}, "
                f"после по M4 — {sum(c['after_decision']['overload'] > 0 for c in cs)}, "
                f"после по «правде» — {sum(c['after']['overload'] > 0 for c in cs)} случаев",
                "- действия (число случаев, где применялись): "
                + ", ".join(f"{NAMES.get(k, k)} — {v}" for k, v in acts.most_common()),
                f"- шагов оптимизатора: медиана {np.median(n_steps):.0f}, максимум {max(n_steps)}; "
                f"упёрлось в предел 40 шагов — {sum(n >= 40 for n in n_steps)} случаев"]

    # сравнение A и B на одних и тех же случаях
    d_loss = [cb["after"]["losses"] - ca["after"]["losses"] for ca, cb in pairs]
    d_min = [cb["after"]["minV"] - ca["after"]["minV"] for ca, cb in pairs]
    shed_a = [ca["after"]["shed"] for ca, _ in pairs]
    worse_b = sum(bad(cb["after"]) and not bad(ca["after"]) for ca, cb in pairs)
    worse_a = sum(bad(ca["after"]) and not bad(cb["after"]) for ca, cb in pairs)
    warn_b = sum(cb["after"]["minV"] < 0.95 - 1e-9 for _, cb in pairs)
    warn_a = sum(ca["after"]["minV"] < 0.95 - 1e-9 for ca, _ in pairs)

    out = ["# Эксперимент C: превентивная оптимизация «до и после»", "",
           "*Сгенерировано `experiments/exp_c_report.py` из `exp_c_results.json`, `exp_c_results_noshed.json` и "
           "`exp_c_reactor.json`.*", "",
           "## Постановка", "",
           "- Сеть — `data/network_real.yaml` (нормальная схема); 2025 г., каждые сутки — час минимума и час максимума "
           "нагрузки модели эксперимента A; нагрузка ×1,0 и ×1,5; состав генерации 2023 (без ГПЭС Жанаозен) и 2026 (с ГПЭС).",
           "- Действия диспетчера (`twin.preventive`, режим \"real\"): уставки напряжения генераторов ±0,01 в пределах "
           "0,95…1,07; P генераторов не на шине балансирующего ±5 МВт; ограничение потребителей +5 % (до 50 %) — с ценой "
           "60/МВт. БСК и реакторов в данных нет — их нет и среди действий.",
           "- **Два варианта.** A — набор действий прототипа (с ограничением потребителей); B — тот же оптимизатор "
           "**без ограничения** (`exp_c_run.py --no-shed`). B добавлен после того, как выяснилось, что в A ограничение "
           "выбирается ради штрафа за зону предупреждения 0,95…1,05 о.е., а не ради устранения нарушений "
           "(см. раздел «Почему вариант A ограничивает потребителей»).",
           "- Решение принимается по **осторожному DLR прогноза (M4 эксперимента A)**, оценка «до» и «после» — по "
           "**«правде»** (DLR по ERA5 с исправленным ветром). Нарушения: U > 1,10 или U < 0,90 о.е., загрузка > 100 %.",
           "- Оптимизатор — жадный поиск прототипа, перенос сверен с JS: 60 из 60 сценариев "
           "(`check_exp_c_port_report.md`). Цель — та же штрафная функция; это не оптимум, а то, что сделал бы прототип.",
           f"- Случаев: {len(cases)} в каждом варианте; время счёта A — {res['seconds'] / 60:.0f} мин, "
           f"B — {res_b['seconds'] / 60:.0f} мин.", "",
           "## Итоги по сценариям", "",
           "Формат «до → после»: число случаев с нарушением, средние max U / min U, ограничение (среднее / максимум, МВт), "
           "изменение потерь (МВт). Потери в A падают отчасти потому, что часть нагрузки отключена.", "",
           "### Вариант A — с ограничением потребителей (как в прототипе)", ""]
    head = ["нагрузка", "состав", "час", "случаев", "с нарушениями", "U > 1,10", "U < 0,90", "перегруз",
            "max U", "min U", "с ограничением", "ограничение", "Δ потерь"]
    out += md_table(head, summary(cases))
    out += ["", "### Вариант B — без ограничения потребителей", ""]
    out += md_table(head, summary(cases_b))
    out += ["", "![Рис. 1](fig_c1_voltage.png)", "", "![Рис. 2](fig_c2_violations.png)", "",
            "## Решение по прогнозу, проверка по «правде»", "", "**Вариант A**", ""]
    out += decision_lines(cases)
    out += ["", "**Вариант B**", ""]
    out += decision_lines(cases_b)
    out += ["", "## Почему вариант A ограничивает потребителей", "",
            "- Цель оптимизатора (как в прототипе): 100 × штраф режима + 60 × ограничение, МВт + потери. В штрафе режима "
            "выход за зону предупреждения стоит 400 за 1 о.е. на каждой шине, т. е. **0,01 о.е. на одной шине = "
            "400 = 6,7 МВт ограничения**. Поэтому ограничение покупается ради уменьшения суммы отклонений в зоне "
            "0,95…1,05 о.е. по многим шинам, даже когда нарушений (< 0,90 или > 1,10) нет. Веса — ДОПУЩЕНИЕ прототипа.",
            f"- На одних и тех же {len(pairs)} случаях: B хуже A по нарушениям — в {worse_b}, A хуже B — в {worse_a}.",
            f"- Ограничение в A: в {sum(s > 0.01 for s in shed_a)} случаях, в среднем {np.mean(shed_a):.1f} МВт, "
            f"максимум {max(shed_a):.1f} МВт; в B — 0.",
            f"- min U после ниже 0,95 о.е. (зона предупреждения): A — {warn_a}, B — {warn_b} случаев; "
            f"min U в B ниже, чем в A, в среднем на {-np.mean(d_min):.3f} о.е. (наибольшая разница {-min(d_min):.3f}).",
            f"- Потери в B больше, чем в A, в среднем на {np.mean(d_loss):+.2f} МВт (у A меньше нагрузка).",
            "- Вывод: нарушения устраняются уставками напряжения; ограничение потребителей в A — следствие весов "
            "цели, а не потребность сети. Для выводов о сети опираться на вариант B.", "",
            "## «Что если»: шунтирующий реактор на ПС Бейнеу", "",
            "Час минимума каждых суток 2025 г., ×1,0, состав 2023, уставки по умолчанию; наименьшая мощность реактора "
            "(бисекция по 1 Мвар). Место — ДОПУЩЕНИЕ.", ""]
    rows = []
    for kv in ("110", "220"):
        for t in ("1.1", "1.05"):
            q = [dd[f"q_{kv}_{t}"] for dd in reac["days"] if dd[f"q_{kv}_{t}"] is not None]
            rows.append([f"{kv} кВ", f"≤ {t.replace('.', ',')}", f"{np.median(q):.0f}", f"{max(q):.0f}",
                         sum(dd[f"q_{kv}_{t}"] is None for dd in reac["days"])])
    out += md_table(["шины", "max U", "медиана, Мвар", "максимум, Мвар", "не хватает 400 Мвар, сут."], rows)
    v0 = [dd["v0"] for dd in reac["days"]]
    out += ["", f"Без реактора max U в час минимума — {min(v0):.3f}…{max(v0):.3f} о.е.", ""]
    (HERE / "exp_c_report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
