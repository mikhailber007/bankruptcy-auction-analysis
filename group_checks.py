"""Число продаж и процедур, взвешенные медианы k по типам должника и чувствительность к исключению одной процедуры."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def weighted_median(rows):
    order = np.argsort(rows['k'].to_numpy())
    values = rows['k'].to_numpy()[order]
    weights = rows['w'].to_numpy()[order]
    positions = (weights.cumsum() - 0.5 * weights) / weights.sum()
    return float(np.interp(0.5, positions, values))


def group_checks(base):
    pp = base[base['stage'].eq('ПП') & base['sold'].eq(1)]
    checks = []
    for group, rows in pp.groupby('group', sort=True):
        procedures = rows['proc'].unique()
        medians = [weighted_median(rows[rows['proc'].ne(proc)]) for proc in procedures if len(procedures) > 1]
        checks.append({'group': group, 'debtor': 'Все', 'sales': len(rows), 'procedures': len(procedures),
                       'median_k': weighted_median(rows), 'leave1_min': min(medians, default=None),
                       'leave1_max': max(medians, default=None)})
        for debtor, subset in rows.groupby('debtor', sort=True):
            checks.append({'group': group, 'debtor': debtor, 'sales': len(subset),
                           'procedures': subset['proc'].nunique(), 'median_k': weighted_median(subset)})
    return pd.DataFrame(checks)


if __name__ == '__main__':
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    base = pd.read_csv(directory / 'data/base.csv', dtype={'proc':str})
    print(group_checks(base).to_csv(index=False, float_format='%.6f'), end='')
