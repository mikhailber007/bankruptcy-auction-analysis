"""Повторный расчёт по подтверждённым организациям и исходным ценам судебных актов."""

import csv
import json
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

base = Path(__file__).resolve().parent / "inputs"
folder = base.parent / "results"


def read(path):
    """Прочитать строки таблицы с именованными полями."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


review = read(base / "Проверка должников.csv")
assert len(review) == 50
confirmed = {int(a["id"]): a for a in review if a["actual_type"] == "организация"}
rows = [
    a for a in read(folder / "Лоты с ценой договора.csv") if int(a["id"]) in confirmed
]
assert len(rows) == len(confirmed) == 41 and len({a["proc"] for a in rows}) == 36
for a in rows:
    r = confirmed[int(a["id"])]
    assert (a["proc"], D(a["price"]), D(a["start"]), a["signed"]) == (
        r["procedure"],
        D(r["price"]),
        D(r["start"]),
        r["date"],
    )


def summarize(sub):
    """Пересчитать веса процедур и ошибки для выделенной группы договоров."""
    numbers = Counter(a["proc"] for a in sub)
    wt = [int(a["sampling"]) / numbers[a["proc"]] for a in sub]
    z = {"n": len(sub), "proc": len(numbers)}
    for method in ["baseline", "forest"]:
        z[method] = {}
        for unit in ["rub", "pp"]:
            z[method][unit] = sum(
                w * float(a[method + "_err_" + unit]) for w, a in zip(wt, sub)
            ) / sum(wt)
    return z


out = {
    "company": summarize(rows),
    "company_nc": summarize([a for a in rows if a["group"] != "Права требования"]),
}

# Расходы из разных дел сверяем отдельно, в рублях и копейках.
x = read(base / "Статьи расходов.csv")
for a in read(base / "Сделки.csv"):
    c = sum(D(row["Сумма, руб."]) for row in x if row["Код"] == a["Код"])
    assert c == D(a["Расходы в расчёте, руб."])
    assert D(a["Цена, руб."]) - c == D(a["После указанных расходов, руб."])
y = read(base / "Четыре лота одного должника.csv")
for name in ["Начальная цена, руб.", "Итог торгов, руб.", "Разность, руб."]:
    assert sum(D(a[name]) for a in y[:-1]) == D(y[-1][name])
for a in y:
    assert D(a["Итог торгов, руб."]) - D(a["Начальная цена, руб."]) == D(
        a["Разность, руб."]
    )
print(json.dumps(out, indent=2, ensure_ascii=False))
(folder / "Организации.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
