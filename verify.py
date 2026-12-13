"""Проверка ключевых чисел статьи по строкам базы и проверочным прогнозам."""
import csv
import json
from collections import Counter, defaultdict
from itertools import groupby
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
METHODS = ('B0', 'kNN', 'RF', 'GB')


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def weighted_auc(points):
    # Доля правильно упорядоченных положительных и отрицательных пар.
    # При совпадении оценок каждая пара вносит половину своего веса.
    concordant = 0.0
    negatives = 0.0
    positives = 0.0
    for _, tied in groupby(sorted(points), key=lambda x: x[0]):
        pos = neg = 0.0
        for _, observed, weight in tied:
            if observed:
                pos += weight
            else:
                neg += weight
        concordant += pos * (negatives + 0.5 * neg)
        negatives += neg
        positives += pos
    return concordant / (negatives * positives)


def check():
    cards = read('cards.csv')
    base = read('base.csv')
    source = Counter(row['price_source'] for row in base if row['sold'] == '1')
    require(len(cards) == len({row['id'] for row in cards}) == 7772, 'Число проверенных номеров')
    require(sum(row['status'] not in ('нет', 'ошибка') for row in cards) == 2962, 'Число карточек')
    require(len(base) == len({r['id'] for r in base}) == 2133, 'Число лотов')
    require(len({r['proc'] for r in base}) == 1614, 'Число процедур')
    require(source == {'contract': 302, 'protocol': 237}, 'Исходы с ценой')
    require(len({r['cls'] for r in base}) == 48 and len({r['group'] for r in base}) == 10, 'Классификация')
    pp = [r for r in base if r['stage'] == 'ПП']
    with (ROOT / 'results' / 'groups_public_offer.csv').open(encoding='utf-8-sig', newline='') as fh:
        public_profiles = list(csv.DictReader(fh))
    require(len(public_profiles) == 10, 'Число групп в сводке ПП')
    frequency = sum(float(r['w'])*float(r['sold']) for r in pp)/sum(float(r['w']) for r in pp)
    price_benchmark = next(r['k_med'] for r in json.loads((DATA / 'desc.json').read_text(encoding='utf-8'))['stages'] if r['stage'] == 'ПП')
    classified = 0
    for p in public_profiles:
        sample = [r for r in pp if r['group'] == p['Вид имущества']]
        positive = [r for r in sample if r['sold'] == '1']
        nproc = len({r['proc'] for r in positive})
        rate = sum(float(r['w']) for r in positive)/sum(float(r['w']) for r in sample)
        require(len(sample) == int(p['Лоты этапа']) and len(positive) == int(p['Продажи']) and
                nproc == int(p['Процедуры с продажей']), 'Численность группы ПП')
        require(abs(100*rate-float(p['Взвешенная доля продаж, %'])) <= 0.00051, 'Доля продаж группы')
        if len(positive) < 15 or nproc < 8 or p['Вид имущества'] == 'Прочее':
            expected_profile = 'Не присвоен'
        else:
            classified += 1
            side_p = 'выше' if rate >= frequency else 'ниже'
            side_k = 'выше' if float(p['Медиана k, %']) >= 100*price_benchmark else 'ниже'
            expected_profile = f'Доля продаж {side_p} ориентира, медиана k {side_k} ориентира'
        require(p['Профиль реализации'] == expected_profile, 'Профиль группы')
    require(classified == 5, 'Число групп с описательным профилем')
    summary = json.loads((DATA / 'models.json').read_text(encoding='utf-8'))
    for task in ('cls', 'reg', 'reg_pp'):
        eligible = {r['id']: r for r in base if task == 'cls' or
                    (r['sold'] == '1' and (task == 'reg' or r['stage'] == 'ПП'))}
        groups = defaultdict(list)
        for row in read(f'oof_{task}.csv'):
            groups[int(row['repeat'])].append(row)
        require(set(groups) == {1, 2, 3}, 'Число повторов')
        metrics = defaultdict(list)
        for repeat, rows in groups.items():
            require(len(eligible) == len(rows) and {r['id'] for r in rows} == set(eligible), 'Охват прогноза')
            folds = defaultdict(set)
            for row in rows:
                observed = eligible[row['id']]
                require(row['proc'] == observed['proc'], 'Номер процедуры')
                folds[row['proc']].add(row['test_fold'])
                y = float(observed['sold' if task == 'cls' else 'k'])
                require(isclose(float(row['y']), y) and isclose(float(row['w']), float(observed['w'])), 'Цель и вес')
            require(len(set.union(*folds.values())) == 5 and all(len(f) == 1 for f in folds.values()), 'Процедура пересекла блоки')
            total = sum(float(r['w']) for r in rows)
            for m in METHODS:
                points = [(float(r[m]), float(r['y']), float(r['w'])) for r in rows]
                if task == 'cls':
                    points = [(max(0.0001, min(0.9999, p)), y, w) for p, y, w in points]
                    metrics[m + '.AUC'].append(weighted_auc(points))
                    metrics[m + '.Brier'].append(sum(w*(p-y)**2 for p,y,w in points)/total)
                else:
                    metrics[m + '.MAE'].append(sum(w*abs(p-y) for p,y,w in points)/total)
                    metrics[m + '.within10'].append(sum(w for p,y,w in points if abs(p-y) <= 0.1)/total)
                    av = sum(y*w for _,y,w in points)/total
                    metrics[m + '.R2'].append(1 - sum(w*(p-y)**2 for p,y,w in points)/sum(w*(y-av)**2 for _,y,w in points))
        for name, results in metrics.items():
            val = mean(results)
            require(isclose(val, summary[task][name]['mean'], abs_tol=1e-8), f'{task} {name} {val}')
        print(f'{task}: {len(eligible)} наблюдений, 5 блоков по процедурам, 3 повтора. Метрики сверены.')
    for task, metric, published in [
            ('cls', 'AUC', [0.843,0.859,0.867,0.860]), ('reg','MAE',[0.225,0.197,0.209,0.189]),
            ('reg_pp','MAE',[0.207,0.176,0.165,0.167])]:
        for m, target in zip(METHODS, published):
            require(abs(summary[task][m+'.'+metric]['mean']-target) < 0.00051, f'Контрольное значение {task}/{m}')
    require('log_lots' not in summary['reg_pp']['importance'] and
            'pp_step' not in summary['reg_pp']['importance'], 'Исключенные признаки')
    with (ROOT / 'results' / 'profile_bootstrap_comparisons.csv').open(encoding='utf-8-sig', newline='') as fh:
        checks = list(csv.DictReader(fh))
    require(len(checks) == 14 and all(int(v['valid_repeats']) == 10000 for v in checks), 'Бутстреп профилей')
    with (ROOT / 'results' / 'price_bounds_sensitivity.csv').open(encoding='utf-8-sig', newline='') as fh:
        without_bounds = next(r for r in csv.DictReader(fh) if r['sample']=='Все цены' and r['slice']=='Права требования')
    require(int(without_bounds['sales'])==45 and abs(float(without_bounds['median_k_pct'])-6.15)<0.01,
            'Проверка порогов k для прав требования')
    linked = json.loads((ROOT/'results'/'relisting_sensitivity.json').read_text(encoding='utf-8'))
    require(linked['matches']['matched_rows']==333 and linked['cls']['components']==1468,'Проверка связанных процедур')
    require(abs(linked['cls']['metrics']['RF']['AUC'] - 0.865) < 0.001, 'AUC при объединении процедур')
    require(abs(100*summary['reg_pp']['time']['GB']['MAE'] - 18.0)<0.05, 'Ошибка на позднем периоде')
    require(summary['reg_pp']['time']['n_train'] == 189 and summary['reg_pp']['time']['n_test'] == 211, 'Временная проверка')
    print('Проверено: 2 133 лота, 1 614 процедур, 539 положительных исходов. MAE на ПП по случайному лесу:',
          f"{100 * summary['reg_pp']['RF.MAE']['mean']:.2f} п.п.")


if __name__ == '__main__':
    check()
