"""Отбор публичных предложений и проверка двух моделей по процедурам."""

import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

# Ограничиваем число потоков до загрузки численных библиотек.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold

here = Path(__file__).resolve().parent
source = here / "inputs"
save = here / "results"
save.mkdir(exist_ok=True, parents=True)


def read(f):
    """Прочитать таблицу с первой строкой заголовков."""
    with f.open(encoding="utf-8-sig", newline="") as s:
        return list(csv.DictReader(s))


def when(date):
    """Преобразовать дату карточки в календарную дату ISO без времени суток."""
    return datetime.strptime(date[:10], "%d.%m.%Y").date().isoformat() if date else ""


def load():
    """Отобрать лоты публичного предложения и подготовить признаки для обеих моделей."""
    classes = {r["first_label"]: r["group"] for r in read(here / "class_map.csv")}
    records = read(source / "cards.csv")
    assert len({r["id"] for r in records}) == len(records) == 7772
    kept = []
    checks = Counter()
    for a in records:
        if a["status"] in ("нет", "ошибка"):
            continue
        checks["cards"] += 1
        pub = when(a["date_pub"])
        if (
            a["status"] not in ("Окончен", "Не состоялся")
            or not pub
            or pub > "2026-09-30"
        ):
            continue
        checks["results"] += 1
        lid = int(a["id"])
        if lid < 1164000 and (lid - 1150000) % 4:
            checks["off_grid"] += 1
            continue
        if a["kind"] not in ["ПП", "аукцион"]:
            checks["other_form"] += 1
            continue
        if a["kind"] == "ПП" and a["repeated"] == "Да":
            checks["relisting"] += 1
            continue
        if a["kind"] != "ПП":
            checks["auction"] += 1
            continue
        checks["public"] += 1
        c = float(a["price_contract"] or 0)
        result = int(
            c > 0 or (a["status"] == "Окончен" and float(a["price_sale"] or 0) > 0)
        )
        lab = a["efrsb_class"].split(" | ")[0].strip()
        g = classes[lab]
        start = float(a["start"])
        assert start > 0
        yr = int(a["year_made"] or 0)
        age = (
            int(pub[:4]) - yr
            if g in ("Автомобили", "Транспорт и спецтехника", "Оборудование")
            and 1950 < yr <= int(pub[:4])
            else -1
        )
        area = float(a["area_m2"] or 0)
        size = (
            np.log10(area)
            if g in ("Земельные участки", "Нежилая недвижимость", "Жилая недвижимость")
            and area > 0
            else -1
        )
        kept.append(
            {
                "id": lid,
                "proc": int(a["proc"]),
                "group": g,
                "start": start,
                "ratio": c / start if c else np.nan,
                "price": c or np.nan,
                "observed": result,
                "published": pub,
                "finish": when(a["date_end"]),
                "signed": when(a["date_contract"]),
                "floor": float(a["pp_floor"] or -1),
                "periods": int(a["pp_nint"] or -1),
                "age": age,
                "log_area": size,
                "pledge": int(a["pledge"] or 0),
                "share": int(a["share"] or 0),
                "multi": int(" | " in a["efrsb_class"]),
                "sampling": 2 if lid < 1164000 else 1,
            }
        )
    df = pd.DataFrame(kept).sort_values(["proc", "id"]).reset_index(drop=True)
    df["log_start"] = np.log10(df.start)
    assert len(df) == 653 and df.price.notna().sum() == 233
    assert (df.loc[df.price.notna(), "signed"] != "").all()
    return df, dict(checks)


def wts(d):
    """Распределить вес каждой процедуры поровну между включенными лотами."""
    return d.sampling / d.groupby("proc")["sampling"].transform("size")


def mid(d, key):
    """Взять первое значение, на котором накоплена хотя бы половина общего веса."""
    a = d.sort_values([key, "id"])
    return float(
        a[key].iloc[
            np.searchsorted(a.weight.cumsum().values, a.weight.sum() * 0.5 - 1e-10)
        ]
    )


def bygroup(train, test, cls):
    """Оценить частоту или медиану по группе, при нехватке аналогов по всей обучающей выборке."""

    def value(g):
        return (
            float(np.average(g.observed, weights=g.weight)) if cls else mid(g, "ratio")
        )

    v = {key: value(g) for key, g in train.groupby("group") if len(g) >= 5}
    return test.group.map(v).fillna(value(train)).to_numpy()


def fit(train, test, rep, cls):
    """Обучить случайный лес и получить прогнозы обоих методов на проверочных данных."""
    train = train.copy()
    train["weight"] = wts(train)
    base = bygroup(train, test, cls)
    cols = ["log_start", "floor", "periods", "age", "log_area", "pledge", "share"]

    def features(a):
        return np.column_stack(
            [
                a[cols].to_numpy(),
                *[a.group.eq(v).to_numpy() for v in sorted(df.group.unique())],
            ]
        )

    typ = RandomForestClassifier if cls else RandomForestRegressor
    forest = typ(
        n_estimators=400,
        max_features=0.5,
        min_samples_leaf=5,
        n_jobs=4,
        random_state=20261129 + rep,
    )
    forest.fit(
        features(train),
        train.observed if cls else train.ratio,
        sample_weight=train.weight,
    )
    pred = (
        forest.predict_proba(features(test))[:, 1]
        if cls
        else forest.predict(features(test))
    )
    return pd.DataFrame(
        {
            "id": test.id,
            "proc": test.proc,
            "rep": rep + 1,
            "baseline": base,
            "forest": pred,
        }
    )


def run():
    """Разделить процедуры на части и получить прогнозы вне обучающей выборки."""
    jobs = [[], []]
    for rep in range(3):
        gen = np.random.RandomState(20261129 + rep)
        perm = dict(zip(sorted(df.proc.unique()), gen.permutation(df.proc.nunique())))
        for fold, (a, b) in enumerate(
            GroupKFold(n_splits=5).split(df, groups=df.proc.map(perm)), 1
        ):
            assert set(df.iloc[a].proc).isdisjoint(df.iloc[b].proc)
            for task in (0, 1):
                tr, te = df.iloc[a], df.iloc[b]
                if task == 1:
                    tr, te = tr.dropna(subset=["price"]), te.dropna(subset=["price"])
                x = fit(tr, te, rep, task == 0)
                x["fold"] = fold
                jobs[task].append(x)
    return [
        pd.concat(t, ignore_index=True)
        .sort_values(["id", "rep"])
        .reset_index(drop=True)
        for t in jobs
    ]


def evaluate(t):
    """Сопоставить ошибки в процентных пунктах и рублях с учетом весов процедур."""
    t = t.copy()
    uniq = t.drop_duplicates("id").copy()
    assert len(t) % len(uniq) == 0
    uniq["weight"] = wts(uniq)
    t["w"] = t.id.map(uniq.set_index("id").weight)
    out = {"n": len(uniq), "proc": uniq.proc.nunique()}
    for key in ["baseline", "forest", "bounded", "forest_floor"]:
        if key not in t:
            continue
        hourly = (t[key] - t.ratio).abs()
        money = (t[key] * t.start - t.price).abs()
        out[key] = {
            "pp": np.average(hourly * 100, weights=t.w),
            "rub": np.average(money, weights=t.w),
            "rub_equal": money.mean(),
            "pp_equal": hourly.mean() * 100,
            "median_rub": money.groupby(t.id).mean().median(),
            "hit10": np.average(hourly <= 0.10, weights=t.w) * 100,
            "below": int((t[key] < t.floor - 0.00001).sum()),
            "bias": np.average(t[key] * t.start - t.price, weights=t.w),
        }
    return out


def guard(t):
    """Ограничить прогнозы снизу по доле начальной цены из карточки."""
    t = t.copy()
    t["bounded"] = np.maximum(t.baseline, t.floor)
    t["forest_floor"] = np.maximum(t.forest, t.floor)
    return t


def boot(t, metric):
    """Оценить разброс разности ошибок при повторном отборе целых процедур."""
    z = t.copy()
    z["weight"] = wts(z)
    z["diff"] = (abs(z.baseline - z.ratio) - abs(z.forest - z.ratio)) * z.weight
    z["diff"] *= z.start if metric == "rub" else 100.0
    by = z.groupby("proc")[["diff", "weight"]].sum().values
    rng = np.random.default_rng(182026)
    ix = rng.integers(len(by), size=(10000, len(by)))
    v = by[ix].sum(axis=1)
    return np.quantile(v[:, 0] / v[:, 1], [0.025, 0.975]).tolist()


def summarize():
    """Сохранить прогнозы и сводные показатели для таблиц и рисунков статьи."""
    cls, reg = run()
    assert cls.id.nunique() == 653 and reg.id.nunique() == 233
    for fr in (cls, reg):
        assert fr.groupby("id").size().eq(3).all()
    cls.to_csv(save / "Прогнозы исхода.csv", index=False)
    reg.to_csv(save / "Прогнозы цены.csv", index=False)
    c = cls.groupby("id")[["baseline", "forest"]].mean().join(df.set_index("id"))
    c["weight"] = wts(c)
    bands = []
    for a, b in [(0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        sub = c[(c.forest >= a) & (c.forest < b)]
        bands.append(
            [
                len(sub),
                int(sub.observed.sum()),
                sub.forest.mean() * 100,
                sub.observed.mean() * 100,
            ]
        )
    brier = {
        name: np.average((c[name] - c.observed) ** 2, weights=c.weight)
        for name in ["baseline", "forest"]
    }
    contracts = df.dropna(subset=["price"]).copy()
    contracts["weight"] = wts(contracts)
    t = guard(reg.merge(contracts, on=["id", "proc"]))
    tg = (
        reg.groupby("id")[["baseline", "forest"]]
        .mean()
        .join(contracts.set_index("id"))
        .reset_index()
    )
    tg = guard(tg)
    for name in ("baseline", "forest", "bounded", "forest_floor"):
        tg[name + "_rub"] = tg.start * tg[name]
        for col, func in [
            ("pp", lambda x, name=name: (x[name] - x.ratio).abs() * 100),
            ("rub", lambda x, name=name: (x[name] * x.start - x.price).abs()),
        ]:
            tg[name + "_err_" + col] = tg.id.map(func(t).groupby(t.id).mean())
    tg.to_csv(save / "Лоты с ценой договора.csv", index=False)
    c.to_csv(save / "Все лоты этапа.csv")
    res = {
        "selection": counts,
        "size": len(df),
        "procs": df.proc.nunique(),
        "priced_procs": contracts.proc.nunique(),
        "observed": int(df.observed.sum()),
        "n_floor": int((df.floor >= 0).sum()),
        "mixed": int(df.multi.sum()),
        "bands": bands,
        "brier": brier,
    }
    res["groups"] = []
    for name, group in [("Все", df), *list(df.groupby("group"))]:
        g = group.dropna(subset=["price"])
        res["groups"].append(
            [
                name,
                len(group),
                int(group.observed.sum()),
                100 * group.observed.mean(),
                len(g),
                g.proc.nunique(),
                g.ratio.median() * 100,
                group.proc.nunique(),
            ]
        )
    table = {
        "all": t,
        "three": t[
            t.group.isin(["Автомобили", "Земельные участки", "Нежилая недвижимость"])
        ],
        "no_claims": t[t.group != "Права требования"],
        "no_goods": t[t.group != "Товары и запасы"],
        "one": t[t.multi == 0],
    }
    res["metrics"] = {k: evaluate(v) for k, v in table.items()}
    res["ci"] = {k: boot(t, k) for k in ["pp", "rub"]}
    top = tg.sort_values("start", ascending=False)
    res["top"] = [int(a) for a in top.id[:10]]
    res["contribution"] = {
        n: sum((top.weight * top[n + "_err_rub"]).iloc[:3])
        / sum(top.weight * top[n + "_err_rub"])
        * 100
        for n in ("baseline", "forest")
    }
    res["exclude"] = []
    for n in (0, 1, 3, 5, 10):
        sub = evaluate(t[~t.id.isin(top.id[:n])])
        res["exclude"].append(
            [
                n,
                sub["n"],
                sub["baseline"]["pp"],
                sub["forest"]["pp"],
                sub["baseline"]["rub"],
                sub["forest"]["rub"],
            ]
        )

    # Для проверки по времени все даты обучающего лота должны предшествовать границе.
    cutoff = "2026-05-01"
    tr = contracts[
        (contracts.published < cutoff)
        & (contracts.finish < cutoff)
        & (contracts.signed < cutoff)
    ]
    te = contracts[(contracts.published >= cutoff) & ~contracts.proc.isin(tr.proc)]
    pred = guard(fit(tr, te, 0, False).merge(contracts, on=["id", "proc"]))
    pred.to_csv(save / "Проверка по времени.csv", index=False)
    res["later"] = evaluate(pred)
    res["train"] = len(tr)
    res["group_error"] = {k: evaluate(v) for k, v in t.groupby("group")}
    res["examples"] = tg.loc[
        tg.id.isin([1168588, 1157388, 1163472, 1160456, 1165200, 1167600]),
        ["id", "start", "price", "published", "signed", "baseline_rub", "forest_rub"],
    ].to_dict("records")

    def conv(val):
        return val.item()

    (save / "Итог.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=conv) + "\n"
    )
    print(
        "Публичное предложение:",
        len(df),
        "с ценой договора:",
        len(contracts),
        "процедур с договором:",
        contracts.proc.nunique(),
    )


if __name__ == "__main__":
    df, counts = load()
    summarize()
