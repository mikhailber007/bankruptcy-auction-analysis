"""Полный пересчёт таблиц с повторным обучением моделей."""

import subprocess
import sys
from pathlib import Path

from verify import verify

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    for script in (
        "build.py",
        "models.py",
        "group_checks.py",
        "profile_bootstrap.py",
        "price_bounds_check.py",
    ):
        subprocess.run([sys.executable, "-B", script], cwd=ROOT, check=True)
    verify(ROOT / "results" / "Проверка минимума.csv")
