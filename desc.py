# -*- coding: utf-8 -*-
"""Описательная статистика базы аналогов: этапы, виды имущества, сроки. Вес – коэффициент шага отбора, деленный на число включенных лотов процедуры.
Запуск: python3.11 -I desc.py <папка работы> -> data/desc.json и печать."""
import sys, json
import numpy as np, pandas as pd

W = sys.argv[1]
df = pd.read_csv(W + '/data/base.csv', dtype={'proc': str})
ST = ['Первые', 'Повторные', 'ПП']

def wq(x, w, q):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) - 0.5 * w; c /= w.sum()
    return float(np.interp(q, c, x))

def boot_med(d, col, B=2000, seed=1):
    rng = np.random.RandomState(seed); procs = d['proc'].unique(); res = []
    g = {p: d[d['proc'] == p] for p in procs}
    for _ in range(B):
        s = pd.concat([g[p] for p in rng.choice(procs, len(procs))])
        res.append(wq(s[col].values, s['w'].values, 0.5))
    return float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))

out = {'n': int(len(df)), 'procs': int(df['proc'].nunique()), 'sold': int(df['sold'].sum()),
       'single_contract': int(df['single_contract'].sum()),
       'd_pub': [str(df['d_pub'].min()), str(df['d_pub'].max())], 'd_end': [str(df['d_end'].min()), str(df['d_end'].max())]}
rows = []
for st in ST:
    d = df[df['stage'] == st]; s = d[d['sold'] == 1]
    r = dict(stage=st, n=int(len(d)), procs=int(d['proc'].nunique()), sold=int(len(s)),
             p_sold_w=float((d['sold'] * d['w']).sum() / d['w'].sum()), p_sold=float(d['sold'].mean()),
             single=int(s['single_contract'].sum()))
    if len(s):
        r.update(k_st_med=wq(s['k_st'], s['w'], .5), k_med=wq(s['k'], s['w'], .5), k_q1=wq(s['k'], s['w'], .25), k_q3=wq(s['k'], s['w'], .75),
                 k_med_unw=float(s['k'].median()), above_start=float((s['k_st'] > 1.0001).mean()))
    dd = d[d['days'].notna()]
    r['days_med'] = float(dd['days'].median()) if len(dd) else None
    rows.append(r)
out['stages'] = rows
pp = df[(df['stage'] == 'ПП') & (df['sold'] == 1)]
if len(pp) > 10:
    out['pp_ci'] = boot_med(pp, 'k')
grp = []
for g, d in df.groupby('group'):
    s = d[d['sold'] == 1]; sp = s[s['stage'] == 'ПП']; dp = d[d['stage'] == 'ПП']
    r = dict(group=g, n=int(len(d)), sold=int(len(s)), p_sold_w=float((d['sold'] * d['w']).sum() / d['w'].sum()),
             pp_n=int(len(dp)), pp_sold=int(len(sp)), pp_procs=int(sp['proc'].nunique()),
             pp_p_w=float((dp['sold'] * dp['w']).sum() / dp['w'].sum()) if len(dp) else None)
    for st in ST:
        dd = d[d['stage'] == st]
        r['p_' + st] = float((dd['sold'] * dd['w']).sum() / dd['w'].sum()) if len(dd) else None
        r['n_' + st] = int(len(dd))
    if len(sp):
        r.update(pp_k_med=wq(sp['k'], sp['w'], .5), pp_k_q1=wq(sp['k'], sp['w'], .25), pp_k_q3=wq(sp['k'], sp['w'], .75))
    grp.append(r)
out['groups'] = sorted(grp, key=lambda r: -r['n'])
deb = []
for g, d in df.groupby('debtor'):
    s = d[(d['sold'] == 1) & (d['stage'] == 'ПП')]
    deb.append(dict(debtor=g, n=int(len(d)), pp_sold=int(len(s)), pp_k_med=wq(s['k'], s['w'], .5) if len(s) else None))
out['debtors'] = deb
json.dump(out, open(W + '/data/desc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('groups',)}, ensure_ascii=False, indent=1))
for r in out['groups']:
    print(r['group'], r['n'], 'sold', r['sold'], 'p_w %.2f' % r['p_sold_w'], 'ПП продаж', r['pp_sold'], 'процедур', r['pp_procs'],
          'медиана k ПП', round(r.get('pp_k_med', float('nan')), 3), 'p по этапам', [None if r['p_' + s] is None else round(r['p_' + s], 2) for s in ST])
