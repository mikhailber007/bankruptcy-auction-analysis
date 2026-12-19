"""Подготовка входных таблиц и сверка границ наблюдений."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
FILES = (
    "cards.csv",
    "Графики цен.json",
    "Проверка должников.csv",
    "Сделки.csv",
    "Статьи расходов.csv",
    "Четыре лота одного должника.csv",
)


def prepare():
    """Извлечь только входные таблицы исследования и проверить их размер."""
    folder = ROOT / "inputs"
    folder.mkdir(exist_ok=True)
    with ZipFile(ROOT / "inputs.zip") as archive:
        for name in FILES:
            (folder / name).write_bytes(archive.read(name))
    with (folder / "cards.csv").open(encoding="utf-8-sig", newline="") as stream:
        cards = list(csv.DictReader(stream))
    assert len(cards) == len({row["id"] for row in cards}) == 7772
    schedules = json.loads((folder / "Графики цен.json").read_text(encoding="utf-8"))
    assert len(schedules) == 233
    assert sum(len(v["schedule"]) for v in schedules.values()) == 2319
    print("Проверены 7 772 номера лотов и 2 319 ценовых периодов.")


if __name__ == "__main__":
    prepare()
