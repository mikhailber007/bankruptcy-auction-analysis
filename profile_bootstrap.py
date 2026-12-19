"""Проверка устойчивости. Читает только данные и прогнозы, не переобучает модели."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
files = here / "results"


def load(n):
    """Прочитать сохраненные прогнозы для выбранной проверки."""
    with (files / (n + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summarize(rows, mode):
    """Сопоставить ошибки методов при повторном отборе и исключении процедур."""
    counts = Counter(r["proc"] for r in rows)
    result = {"n": len(rows), "proc": len(counts)}
    numeric = defaultdict(lambda: np.zeros(5))
    for r in rows:
        w = int(r["sampling"]) / counts[r["proc"]]
        if mode == "later":
            er = [abs(float(r[m]) - float(r["ratio"])) for m in ("baseline", "forest")]
            loss = [100 * v for v in er] + [float(r["start"]) * v for v in er]
        else:
            loss = [
                float(r[f"{m}_err_{u}"])
                for u in ("pp", "rub")
                for m in ("baseline", "forest")
            ]
        numeric[int(r["proc"])] += np.array([*loss, 1]) * w
    mat = np.stack([numeric[p] for p in sorted(numeric)])
    val = mat.sum(axis=0)
    w = val[4]
    val = val[:4] / w
    result["sum_weights"] = w
    result["cluster_98214_weight_pct"] = 100 * numeric[98214][4] / w
    result["point_values"] = dict(
        zip(("ref_pp", "rf_pp", "ref_rub", "rf_rub"), val.tolist())
    )

    # При повторном отборе лоты одной процедуры остаются вместе.
    rng = np.random.default_rng(182026)
    draws = rng.integers(len(mat), size=(10000, len(mat)))
    boot = mat[draws].sum(axis=1)
    for a, k in [(0, "pp"), (2, "rub")]:
        point = val[a] - val[a + 1]
        deleted = (point * w - (mat[:, a] - mat[:, a + 1])) / (w - mat[:, 4])
        result[k] = {
            "difference": point,
            "bootstrap95": np.percentile(
                (boot[:, a] - boot[:, a + 1]) / boot[:, 4], [2.5, 97.5]
            ).tolist(),
            "leave_one_proc_out_range": [min(deleted), max(deleted)],
        }
    return result


Q = load("Проверка по времени")
C = load("Лоты с ценой договора")
three = ["Автомобили", "Нежилая недвижимость", "Земельные участки"]
out = {
    "all": summarize(C, "main"),
    "three": summarize([r for r in C if r["group"] in three], "main"),
    "later": summarize(Q, "later"),
    "later_no_goods": summarize(
        [r for r in Q if r["group"] != "Товары и запасы"], "later"
    ),
    "later_no_1169612": summarize([r for r in Q if r["id"] != "1169612"], "later"),
    "later_supported_groups": summarize(
        [r for r in Q if r["group"] not in ("Товары и запасы", "Доли и ценные бумаги")],
        "later",
    ),
    "later_three": summarize([r for r in Q if r["group"] in three], "later"),
}
for typ in three:
    out[typ] = summarize([r for r in C if r["group"] == typ], "main")
for k, v in out.items():
    print(
        k,
        v["n"],
        v["proc"],
        [round(x, 2) for x in v["point_values"].values()],
        [round(z, 3) for z in v["pp"]["bootstrap95"]],
        [round(z) for z in v["rub"]["bootstrap95"]],
    )
(files / "Устойчивость.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2) + "\n"
)
