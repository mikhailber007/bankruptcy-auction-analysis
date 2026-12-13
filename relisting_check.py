"""Проверка моделей при объединении процедур с совпадающими признаками имущества.

Число совпадений зависит от состава доступных полей. Этот тест задает
альтернативное групповое разбиение, без удаления строк или признания лотов идентичными.
Запуск из распакованного архива: python relisting_check.py .
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
sys.argv = [sys.argv[0], str(ROOT)]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models

FIELDS = ['V','group','cls','region','debtor','pledge','share','area','year']
METHODS = ['B0', 'RF']


def make_components(data):
    parent = {p:p for p in data['proc'].unique()}

    def leader(proc):
        while parent[proc] != proc:
            parent[proc] = parent[parent[proc]]
            proc = parent[proc]
        return proc

    # Требуем известного субъекта и типа должника, а также площади либо года.
    usable = data['region'].ne('н/д') & data['debtor'].ne('н/д') & (data['area'].notna() | data['year'].notna())
    candidates = data[usable]
    matched_rows = 0
    matched_keys = 0
    matched_procs = set()
    for _, rows in candidates.groupby(FIELDS, dropna=False, sort=False):
        procs = rows['proc'].unique()
        if len(procs) < 2:
            continue
        matched_rows += len(rows)
        matched_keys += 1
        matched_procs.update(procs)
        # Транзитивное объединение также сохраняет вместе все лоты каждой процедуры.
        for other in procs[1:]:
            left, right = leader(procs[0]), leader(other)
            parent[max(left,right)] = min(left,right)
    component = {p:leader(p) for p in parent}
    return component, {'eligible_rows':len(candidates), 'matched_rows':matched_rows, 'matched_keys':matched_keys,
                       'matched_procedures':len(matched_procs), 'components_all':len(set(component.values())),
                       'largest_component_procedures':max(Counter(component.values()).values())}


def evaluate(data, components, task):
    d = data if task == 'cls' else data[data['stage'].eq('ПП') & data['sold'].eq(1)]
    d = d.reset_index(drop=True)
    y = d['sold'] if task == 'cls' else d['k']
    category_levels = models.category_levels(task)
    X = models.design(d,category_levels)
    weights = d['w'].to_numpy()
    cluster = d['proc'].map(components).to_numpy()
    unique = np.unique(cluster)
    all_repeats = []
    for repeat in range(3):
        rng = np.random.RandomState(models.SEED+repeat)
        label = dict(zip(unique,rng.permutation(len(unique))))
        folds = GroupKFold(n_splits=5).split(X,y,[label[k] for k in cluster])
        output = {m:np.full(len(d),np.nan) for m in METHODS}
        for train,test in folds:
            assert set(cluster[train]).isdisjoint(cluster[test])
            assert set(d['proc'].iloc[train]).isdisjoint(d['proc'].iloc[test])
            for method in METHODS:
                output[method][test] = models.fit_predict(method,d.iloc[train],d.iloc[test],y,X,None,
                                                          weights,task,models.SEED+repeat)
        for method in METHODS:
            assert np.isfinite(output[method]).all()
            measure = models.cls_metrics if task == 'cls' else models.reg_metrics
            metrics = measure(y.to_numpy(),output[method],weights)
            all_repeats.append({'method':method,'repeat':repeat+1,**metrics})
    return {'size':len(d),'procedures':int(d['proc'].nunique()),'components':len(unique),
            'metrics':pd.DataFrame(all_repeats).drop(columns='repeat').groupby('method').mean().to_dict(orient='index')}


def main():
    component, match = make_components(models.df)
    out = {'match_fields':FIELDS,'matches':match}
    for task in ('cls','reg_pp'):
        out[task] = evaluate(models.df,component,task)
    dest = ROOT/'results'
    dest.mkdir(exist_ok=True)
    (dest/'relisting_sensitivity.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
