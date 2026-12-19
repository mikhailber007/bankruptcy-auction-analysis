"""Проверка таблиц 1–3 по сохранённым прогнозам. Достаточно Python 3."""

import csv
from collections import Counter
from math import fsum, isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def verify(path=ROOT / "predictions.csv"):
    """Проверить структуру выборки, ошибки прогноза и три примера из статьи."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["proc"] for r in rows)
    by_lot = Counter(r["id"] for r in rows)
    assert len(by_lot) == 233 and set(by_lot.values()) == {3}
    assert len(counts) == 129 and len({(r["id"], r["rep"]) for r in rows}) == 699
    weights = [int(r["sampling"]) / counts[r["proc"]] for r in rows]

    def error(method, floor=False, relative=False):
        def loss(row):
            guess = float(row[method])
            if floor:
                guess = max(guess, float(row["exact"]))
            delta = abs(guess - float(row["price"]))
            return 100 * delta / float(row["start"]) if relative else delta

        return fsum(w * loss(r) for w, r in zip(weights, rows)) / fsum(weights)

    before, after = error("baseline"), error("baseline", floor=True)
    corrected = [r for r in rows if float(r["baseline"]) < float(r["exact"])]
    assert len(corrected) == 57 and len({r["id"] for r in corrected}) == 26
    assert len({r["proc"] for r in corrected}) == 24
    assert all(float(r["price"]) >= float(r["exact"]) for r in rows)
    assert isclose(before, 1491655.07, abs_tol=0.01)
    assert isclose(after, 1417648.42, abs_tol=0.01)
    assert round(error("baseline", relative=True), 2) == 20.56
    assert round(error("forest", relative=True), 2) == 15.60
    assert round(error("forest")) == 1908030
    print("Лотов с ценой договора:", len(by_lot))
    print("Исправлено оценок:", len(corrected))
    print(f"Средняя взвешенная абсолютная ошибка: {before:.2f} → {after:.2f} руб.")
    print(
        f"Снижение: {before - after:.2f} руб. ({100 * (before - after) / before:.2f}%)"
    )
    for lid in ("1168588", "1157388", "1163472"):
        sample = [r for r in rows if r["id"] == lid]
        raw = mean(float(r["baseline"]) for r in sample)
        forest = mean(float(r["forest"]) for r in sample)
        actual = float(sample[0]["price"])
        print(
            f"Лот {lid}. Медиана {raw:.0f}, лес {forest:.0f}, договор {actual:.0f} руб."
        )


if __name__ == "__main__":
    verify()
