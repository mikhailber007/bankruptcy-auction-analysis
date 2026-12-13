"""Сводные таблицы и рисунки по исходам проверки моделей."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_checks import group_checks

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FIGURES = ROOT / 'figures'
RESULTS = ROOT / 'results'
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
STAGES = ['Первые', 'Повторные', 'ПП']
METHODS = ['B0', 'kNN', 'RF', 'GB']
NAMES = {
    'pp_floor': 'Минимальная цена предложения', 'age': 'Возраст имущества',
    'log_area': 'Площадь', 'logV': 'Расчетная база V',
    'pp_days': 'Длительность предложения', 'group': 'Вид имущества',
    'pp_nint': 'Число периодов снижения',
    'reg2': 'Группа регионов', 'log_descr': 'Длина описания',
    'month': 'Дата публикации',
    'share': 'Долевая собственность', 'pledge': 'Залог', 'stage': 'Этап торгов',
    'debtor': 'Тип должника',
}
if any(f.name == 'Times New Roman' for f in font_manager.fontManager.ttflist):
    plt.rcParams['font.family'] = 'Times New Roman'
else:
    plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams.update({'font.size': 11, 'axes.linewidth': 0.6, 'savefig.dpi': 300})

def weighted_quantiles(values, weights):
    order = np.argsort(values)
    sorted_w = np.asarray(weights)[order]
    ranks = (np.cumsum(sorted_w) - 0.5 * sorted_w) / sorted_w.sum()
    return np.interp([0.25, 0.5, 0.75], ranks, np.asarray(values)[order])

def save_table(name, rows):
    with (RESULTS / name).open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def pct(x):
    return round(100*x, 3)

def decimal(x, digits=1):
    return f'{x:.{digits}f}'.replace('.', ',')

base = pd.read_csv(DATA / 'base.csv', dtype={'proc':str})
desc = json.loads((DATA / 'desc.json').read_text(encoding='utf-8'))
models = json.loads((DATA / 'models.json').read_text(encoding='utf-8'))
group_checks(base).to_csv(RESULTS / 'group_checks.csv', index=False, encoding='utf-8-sig', float_format='%.6f')
price_sources = []
public_sales = base[base['stage'].eq('ПП') & base['sold'].eq(1)]
for (group, source), sold in public_sales.groupby(['group', 'price_source']):
    q1, median, q3 = weighted_quantiles(sold.k, sold.w)
    price_sources.append({'Вид имущества':group, 'Источник цены':source, 'Продажи':len(sold),
                          'Процедуры с продажей':sold.proc.nunique(), 'Q1, %':pct(q1),
                          'Медиана k, %':pct(median), 'Q3, %':pct(q3)})
save_table('public_offer_price_source.csv', price_sources)
rows = []
for (group, stage), stage_lots in base.groupby(['group', 'stage']):
    sold = stage_lots[stage_lots.sold == 1]
    quartiles = [None] * 3
    if len(sold):
        quartiles = [pct(v) for v in weighted_quantiles(sold.k, sold.w)]
    rows.append({'Вид имущества': group, 'Этап': stage,
                 'Все лоты группы': int((base.group == group).sum()),
                 'Лоты этапа': len(stage_lots), 'Продажи': len(sold),
                 'Процедуры с продажей': sold.proc.nunique(),
                 'Взвешенная доля продаж, %': pct(np.average(stage_lots.sold, weights=stage_lots.w)),
                 'Q1 отношения k, %': quartiles[0], 'Медиана k, %': quartiles[1], 'Q3 отношения k, %': quartiles[2]})
rows.sort(key=lambda r: (-r['Все лоты группы'], STAGES.index(r['Этап'])))
save_table('groups_and_stages.csv', rows)
benchmark = next(r for r in desc['stages'] if r['stage'] == 'ПП')
by_group = {g['group']: g for g in desc['groups']}
public_rows = []
for r in rows:
    if r['Этап'] != 'ПП':
        continue
    g = by_group[r['Вид имущества']]
    if g['group'] == 'Прочее' or g['pp_sold'] < 15 or g['pp_procs'] < 8:
        profile = 'Не присвоен'
    else:
        share = 'выше' if g['pp_p_w'] >= benchmark['p_sold_w'] else 'ниже'
        price = 'выше' if g['pp_k_med'] >= benchmark['k_med'] else 'ниже'
        profile = f'Доля продаж {share} ориентира, медиана k {price} ориентира'
    public_rows.append(dict(r, **{'Профиль реализации': profile}))
save_table('groups_public_offer.csv', public_rows)
stages = []
for r in desc['stages']:
    stages.append({'Этап':r['stage'], 'Лоты':r['n'], 'Продажи':r['sold'],
        'Процедуры':r['procs'], 'Взвешенная доля продаж, %':pct(r['p_sold_w']),
        'Медиана цены к началу этапа, %':pct(r['k_st_med']), 'Q1 отношения k, %':pct(r['k_q1']),
        'Медиана k, %':pct(r['k_med']), 'Q3 отношения k, %':pct(r['k_q3']),
        'Медианный срок этапа, дней':r['days_med']})
save_table('stages.csv', stages)
# Парный бутстреп разницы MAE на ПП по фиксированным проверочным прогнозам.
predictions = pd.read_csv(DATA / 'oof_reg_pp.csv', dtype={'proc':str})
predictions['weighted_gain'] = predictions['w'] * (
    (predictions['B0'] - predictions['y']).abs() - (predictions['RF'] - predictions['y']).abs())
paired = predictions.groupby('proc', sort=True).agg(gain=('weighted_gain','sum'), weight=('w','sum'))
rng = np.random.default_rng(20261213)
gain = paired['gain'].to_numpy()
weight = paired['weight'].to_numpy()
draws = []
for _ in range(100):
    indices = rng.integers(len(paired), size=(100,len(paired)))
    draws.extend(100*gain[indices].sum(axis=1)/weight[indices].sum(axis=1))
low, high = np.percentile(draws,[2.5,97.5])
save_table('paired_mae_public_offer.csv', [{'Процедуры':len(paired), 'Повторы бутстрепа':len(draws),
    'Разность MAE B0 минус RF, п.п.':100*gain.sum()/weight.sum(), 'P2,5, п.п.':low, 'P97,5, п.п.':high}])

metrics = []
for task, name in [('cls','Исход продажи'), ('reg','Цена, все продажи'), ('reg_pp','Цена на ПП')]:
    for k, s in models[task].items():
        if isinstance(s, dict) and 'mean' in s:
            method, metric = k.split('.')
            metrics.append({'Задача':name, 'Метод':method, 'Метрика':metric,
                            'Среднее по трем повторам':s['mean'], 'Стандартное отклонение по трем повторам':s['sd']})
save_table('model_metrics.csv', metrics)

# На рисунок попадают однородные группы с наблюдениями из нескольких процедур.
groups = sorted([g for g in desc['groups']
                 if g['group'] != 'Прочее' and g['pp_sold'] >= 15 and g['pp_procs'] >= 8],
                key=lambda g: g['pp_k_med'])
save_table('figure2.csv', [{'Вид имущества':g['group'], 'Продажи ПП':g['pp_sold'],
                            'Процедуры с продажей ПП':g['pp_procs'], 'Q1, %':pct(g['pp_k_q1']),
                            'Медиана, %':pct(g['pp_k_med']), 'Q3, %':pct(g['pp_k_q3'])} for g in groups])
fig, ax = plt.subplots(figsize=(6.3, 2.85))
y = np.arange(len(groups))
lo = [100*g['pp_k_q1'] for g in groups]
hi = [100*g['pp_k_q3'] for g in groups]
med = [100*g['pp_k_med'] for g in groups]
ax.hlines(y, lo, hi, color='black', linewidth=1)
ax.plot(lo, y, '|', color='black', ms=7)
ax.plot(hi, y, '|', color='black', ms=7)
ax.plot(med, y, 'o', color='black', ms=4)
for i, m in enumerate(med):
    ax.annotate(decimal(m), (m, i), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=10)
ax.set_yticks(y, [f"{g['group']} (n = {g['pp_sold']})" for g in groups], fontsize=10)
ax.set_xlim(0,100)
ax.set_ylim(-0.45,len(groups)-0.25)
ax.set_xlabel('Цена продажи в процентах от расчетной базы V')
ax.grid(axis='x', color='0.85', linewidth=.5)
ax.set_axisbelow(True)
ax.spines[['right','top']].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / 'figure2.png')
plt.close(fig)

importance = sorted(models['reg_pp']['importance'].items(), key=lambda p:-p[1])
save_table('figure3.csv', [{'Признак':NAMES[key], 'Имя в Python':key,
           'Рост MAE при перестановке, п.п.':100*value} for key,value in importance])
top = list(reversed(importance[:6]))
fig, ax = plt.subplots(figsize=(6.3, 2.9))
bars = ax.barh([NAMES[k] for k,_ in top], [100*v for _,v in top], height=0.56, color='0.46')
for bar, (_,v) in zip(bars,top):
    ax.annotate(decimal(100*v), (bar.get_width(),bar.get_y()+bar.get_height()/2),
                xytext=(4,0), textcoords='offset points', va='center', fontsize=10)
ax.tick_params(axis='y', labelsize=10)
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('.',',')))
ax.set_xlim(0, 100*top[-1][1]*1.18)
ax.set_xlabel('Прирост средней абсолютной ошибки, п.п.')
ax.grid(axis='x', color='0.85', linewidth=.5)
ax.set_axisbelow(True)
ax.spines[['right','top']].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / 'figure3.png')
plt.close(fig)
