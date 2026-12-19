"""Измерение эффекта проверки цены по графику. Запуск после models.py."""

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import models as e
import numpy as np
import pandas as pd

src = Path(__file__).resolve().parent / "inputs"
out = src.parent / "results"
c = pd.read_csv(
    out / "Лоты с ценой договора.csv", float_precision="round_trip"
).set_index("id")
schedule = json.loads((src / "Графики цен.json").read_text(encoding="utf-8"))
assert set(map(int, schedule)) == set(c.index)

# Сверяем до копейки старт, цену договора и нижнюю границу графика.
for lid, r in c.iterrows():
    z = schedule[str(lid)]
    assert (
        abs(float(z["price"]) - r.price) < 0.005
        and abs(float(z["start"]) - r.start) < 0.005
    )
    assert datetime.strptime(z["signed"], "%d.%m.%Y").date().isoformat() == r.signed
    g = z["schedule"]
    assert len(g) > 0, (lid, "no data")
    assert Decimal(g[-1][-1]) == min(Decimal(y[-1]) for y in g)
    assert Decimal(g[0][-1]) == Decimal(z["start"]), (lid, "start")
    assert Decimal(z["price"]) >= Decimal(g[-1][-1]), (lid, "below")
    c.loc[lid, "exact"] = float(g[-1][-1])
    c.loc[lid, "nperiods"] = len(g)
    # Здесь сравниваем конец последнего периода с фактическим окончанием торгов.
    c.loc[lid, "post"] = int(
        datetime.strptime(g[-1][1], "%d.%m.%Y %H:%M").date().isoformat() > r.finish
    )
    c.loc[lid, "msg"] = str(z["msg"])
assert len(c) == 233
print(
    "графики",
    len(c),
    "позднее окончания",
    int(c.post.sum()),
    "без минимума по старому архиву",
    sum(c.floor < 0),
)
corp = set(
    pd.read_csv(src / "Проверка должников.csv").query("actual_type=='организация'").id
)
e.df, e.counts = e.load()
has = e.df.price.notna()
e.df.loc[has, "floor"] = e.df.loc[has, "id"].map(c.exact / c.start)
e.df.loc[has, "periods"] = e.df.loc[has, "id"].map(c.nperiods).astype(int)
s = e.df[has].copy()
full = pd.read_csv(out / "Прогнозы цены.csv", float_precision="round_trip")
late = pd.read_csv(out / "Проверка по времени.csv", float_precision="round_trip")[
    ["id", "proc", "rep", "baseline", "forest"]
]

# Сохраняем исходные разбиения при обучении на уточненных графиках.
for a in [full, late]:
    a["retrained"] = np.nan
    for (rep, k), b in a.groupby(["rep", "fold"] if "fold" in a else ["rep", "rep"]):
        tr = (
            s[~s.proc.isin(b.proc)]
            if "fold" in a
            else s[
                (s.published < "2026-05-01")
                & (s.finish < "2026-05-01")
                & (s.signed < "2026-05-01")
            ]
        )
        te = s[s.id.isin(b.id)]
        assert not set(tr.proc) & set(te.proc)
        pr = e.fit(tr, te, rep - 1, False).set_index("id")
        assert np.max(abs(b.id.map(pr.baseline) - b.baseline)) < 1e-10
        a.loc[b.index, "retrained"] = b.id.map(pr.forest)
    assert not a.retrained.isna().any()
    for k in ["start", "price", "exact", "sampling", "group", "post", "signed", "msg"]:
        a[k] = a.id.map(c[k])
    a["contract_amount"] = a.price
    for key in ["baseline", "forest", "retrained"]:
        a[key] *= a.start
        a["check_" + key] = np.maximum(a[key], a.exact)
methods = [
    "baseline",
    "check_baseline",
    "forest",
    "check_forest",
    "exact",
    "retrained",
    "check_retrained",
]


def score(a):
    """Измерить изменение ошибки после проверки цены и вклад отдельных процедур."""
    n = a.id.nunique()
    rows = a.copy()
    rows["wt"] = rows.sampling / rows.groupby("proc").id.transform("size")
    w = rows.wt
    assert abs(w.sum() - rows.groupby("proc").sampling.first().sum()) < 1e-6
    r = {
        "n": n,
        "proc": rows.proc.nunique(),
        "n_rounds": len(rows),
        "weight": round(w.sum()),
    }
    for k in methods:
        x = rows[k] - rows.price
        ab = x.abs()
        r[k] = {
            "mae": np.average(ab, weights=w),
            "pp": 100 * np.average(ab / rows.start, weights=w),
            "bias": np.average(x, weights=w),
            "mae_equal": ab.mean(),
            "over": int((x > 0.005).sum()),
            "under": int((x < -0.005).sum()),
            "equal": int((ab <= 0.005).sum()),
        }
    for k in ["baseline", "forest", "retrained"]:
        ch = rows[rows[k] < rows.exact - 1e-6]
        better = (rows[k] - rows.price).abs() - (rows["check_" + k] - rows.price).abs()
        assert better.min() > -1e-6
        contr = (better * w).groupby(rows.proc).sum()
        g = r[k]["mae"] - r["check_" + k]["mae"]
        z = rows.groupby("proc").wt.sum()
        loo = (contr.sum() - contr) / (w.sum() - z)
        r[k].update(
            {
                "n_corrections": len(ch),
                "n_lots": ch.id.nunique(),
                "n_proc": ch.proc.nunique(),
                "gain": g,
                "pct": 100 * g / r[k]["mae"],
                "max_proc": int(contr.idxmax()),
                "share_max": 100 * contr.max() / contr.sum() if contr.sum() else 0,
                "loo": [loo.min(), loo.max()],
            }
        )
    mat = pd.DataFrame({k: abs(rows[k] - rows.price) * w for k in methods})
    mat["wt"] = w
    g = mat.groupby(rows.proc).sum().values
    rng = np.random.default_rng(182026)
    boot = g[rng.integers(len(g), size=(10000, len(g)))].sum(axis=1)
    r["ci"] = {}
    for j, k in [(0, 1), (0, 4), (1, 4), (0, 5), (1, 6)]:
        r["ci"][methods[j] + "-" + methods[k]] = np.quantile(
            (boot[:, j] - boot[:, k]) / boot[:, -1], [0.025, 0.975]
        ).tolist()
    return r


sets = {
    "all": full,
    "early_pub": full[full.published < "2026-05-01"]
    if "published" in full
    else full[full.id.map(c.published) < "2026-05-01"],
    "late": late,
    "companies": full[full.id.isin(corp)],
    "no_claims": full[full.group != "Права требования"],
    "three": full[
        full.group.isin(["Автомобили", "Земельные участки", "Нежилая недвижимость"])
    ],
    "old_known": full[full.id.map(c.floor) >= 0],
    "no_top3": full[~full.id.isin(c.start.nlargest(3).index)],
    "long": full[full.post == 1],
}
result = {k: score(f) for k, f in sets.items()}
for k, f in full.groupby("group"):
    if f.proc.nunique() >= 4:
        result[k] = score(f)
for k, z in result.items():
    print(
        k,
        z["n"],
        z["proc"],
        *[round(z[m]["mae"]) for m in methods],
        z["baseline"]["n_lots"],
        z["baseline"]["n_corrections"],
        round(z["baseline"]["pct"], 2),
    )
for frame, fn in [(full, "Проверка минимума"), (late, "Минимум по времени")]:
    frame["company"] = frame.id.isin(corp).astype(int)
    frame.to_csv(out / (fn + ".csv"), index=False)
(out / "Границы.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: x.item()) + "\n",
    encoding="utf-8",
)
