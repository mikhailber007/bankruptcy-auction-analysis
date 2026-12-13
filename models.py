# -*- coding: utf-8 -*-
"""Модели скидки и вероятности продажи по базе объектов-аналогов (data/base.csv).
Запуск: python3.11 -I models.py <папка работы> [повторов=3]  -> data/models.json, data/oof_cls.csv, data/oof_reg.csv, data/oof_reg_pp.csv
Сравниваются: B0 – медиана (доля продаж) по виду имущества и этапу («справочный» подход);
kNN – ближайшие аналоги того же этапа; RF – случайный лес; GB – градиентный бустинг.
Проверка: GroupKFold по процедурам торгов (лоты одной процедуры не попадают одновременно в обучение и проверку),
5 блоков, несколько повторов с разным перемешиванием процедур.
"""
import sys, json, collections
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.inspection import permutation_importance

W = sys.argv[1]
REP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SEED = 20261129
df = pd.read_csv(W + '/data/base.csv', dtype={'proc': str})
df['d_pub'] = pd.to_datetime(df['d_pub'], errors='coerce')
t0 = pd.Timestamp('2025-01-01')
df['month'] = ((df['d_pub'] - t0).dt.days / 30.44).round(1)
property_group = df['group'].isin(['Земельные участки', 'Жилая недвижимость', 'Нежилая недвижимость'])
vehicle_or_equipment = df['group'].isin(['Автомобили', 'Транспорт и спецтехника', 'Оборудование'])
publication_year = df['d_pub'].dt.year
df['log_area'] = np.log10(df['area'].where(property_group & df['area'].gt(0)))
valid_year = vehicle_or_equipment & df['year'].gt(1950) & df['year'].le(publication_year)
df['age'] = (publication_year - df['year']).where(valid_year)

CUTOFF = pd.Timestamp('2026-05-01')
end_date = pd.to_datetime(df['d_end'], errors='coerce')
contract_date = pd.to_datetime(df['d_contract'], errors='coerce')
known_price = df['price_source'].fillna('').ne('contract') | contract_date.lt(CUTOFF)
early = df['d_pub'].lt(CUTOFF) & end_date.lt(CUTOFF) & known_price
early_size = df.loc[early].groupby('proc')['id'].transform('size')
df['w_early'] = np.nan
df.loc[early, 'w_early'] = (df.loc[early, 'sw'] / early_size).round(6)

df['log_descr'] = np.log10(df['descr_len'].clip(lower=1))
CAT = ['stage', 'group', 'debtor', 'reg2']
NUM = ['logV', 'pledge', 'share', 'log_area', 'age', 'log_descr', 'month', 'pp_floor', 'pp_nint', 'pp_days']
for c in CAT:
    df[c] = df[c].astype(str)

def category_levels(task):
    # Допустимые значения задаются классификатором и схемой сбора.
    # Они не зависят от того, какие процедуры попали в проверочную часть.
    return {
        'stage': ['ПП'] if task == 'reg_pp' else sorted(['Первые', 'Повторные', 'ПП']),
        'group': sorted(pd.read_csv(W + '/class_map.csv')['group'].unique()),
        'debtor': sorted(['гражданин', 'организация', 'н/д']),
        'reg2': sorted(['Москва и область', 'Санкт-Петербург и область', 'Другие регионы', 'н/д']),
    }


def design(d, cats):
    X = d[NUM].copy()
    for c in CAT:
        for v in cats[c]:
            X[f'{c}={v}'] = (d[c] == v).astype(float)
    return X

def wmed(x, w, q=0.5):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) - 0.5 * w; c /= w.sum()
    return float(np.interp(q, c, x))

def knn_pred(tr, te, y, cls=False, k=15, per_proc=2):
    """Ближайшие аналоги того же этапа; расстояние по виду имущества, цене, графику публичного предложения, региону,
    должнику, признакам залога и доли, дате; не более per_proc лотов одной процедуры. Возвращает прогноз и 10%/90% квантили."""
    out = np.full(len(te), np.nan); lo = np.full(len(te), np.nan); hi = np.full(len(te), np.nan)
    def feats(d, reference_month):
        return np.column_stack([d['logV'].values, d['month'].fillna(reference_month).values / 12,
                                d['pledge'].values * 0.5, d['share'].values * 0.5, d['pp_floor'].fillna(1.0).values * 3])
    for st in te['stage'].unique():
        a = tr[tr['stage'] == st]; b_idx = np.where(te['stage'].values == st)[0]
        if len(a) == 0:
            continue
        reference_month = a['month'].median()
        A = feats(a, reference_month); B = feats(te.iloc[b_idx], reference_month); ya = y.loc[a.index].values; pa = a['proc'].values
        ga, gb = a['group'].values, te['group'].values[b_idx]
        ra, rb = a['reg2'].values, te['reg2'].values[b_idx]
        da, db = a['debtor'].values, te['debtor'].values[b_idx]
        for j, bi in enumerate(b_idx):
            dist = np.sqrt(((A - B[j]) ** 2).sum(1)) + 3.0 * (ga != gb[j]) + 0.5 * (ra != rb[j]) + 0.5 * (da != db[j])
            nn, cnt = [], collections.Counter()
            for i in np.argsort(dist):
                if cnt[pa[i]] < per_proc:
                    nn.append(i); cnt[pa[i]] += 1
                    if len(nn) == k:
                        break
            v = ya[nn]
            out[bi] = v.mean() if cls else np.median(v)
            lo[bi], hi[bi] = np.percentile(v, 10), np.percentile(v, 90)
    return out, lo, hi

def b0_pred(tr, te, y, cls=False):
    """Справочный подход: средняя доля продаж / медиана k по виду имущества и этапу с весами по процедурам."""
    g = pd.DataFrame({'stage': tr['stage'].values, 'group': tr['group'].values, 'y': y.loc[tr.index].values, 'w': tr['w'].values})
    f = (lambda d: float(np.average(d['y'], weights=d['w']))) if cls else (lambda d: wmed(d['y'].values, d['w'].values))
    m2 = {k: f(v) for k, v in g.groupby(['stage', 'group'])}; n2 = g.groupby(['stage', 'group']).size().to_dict()
    m1 = {k: f(v) for k, v in g.groupby('stage')}
    res = []
    for s, gr in zip(te['stage'], te['group']):
        res.append(m2[(s, gr)] if n2.get((s, gr), 0) >= 5 else m1.get(s, f(g)))
    return np.array(res)

def reg_metrics(y, p, w):
    e = np.abs(p - y); w = w / w.sum()
    ym = np.sum(w * y)
    return dict(MAE=float(np.sum(w * e)), MedAE=wmed(e, w), RMSE=float(np.sqrt(np.sum(w * e ** 2))),
                R2=float(1 - np.sum(w * e ** 2) / np.sum(w * (y - ym) ** 2)), within10=float(np.sum(w * (e <= 0.10))))

def cls_metrics(y, p, w):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(AUC=float(roc_auc_score(y, p, sample_weight=w)), Brier=float(brier_score_loss(y, p, sample_weight=w)),
                LogLoss=float(log_loss(y, p, sample_weight=w)))

def fit_predict(m, tr, te, y, X, Xg, wts, task, seed):
    """Прогноз способа m для отложенной части te по обучающей tr (индексы d)."""
    if m == 'B0':
        return b0_pred(tr, te, y, task == 'cls')
    if m == 'kNN':
        return knn_pred(tr, te, y, task == 'cls')[0]
    tri, tei = tr.index.values, te.index.values
    if m == 'RF':
        if task == 'cls':
            rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=seed, n_jobs=4)
            return rf.fit(X.loc[tri].fillna(-1), y.loc[tri], sample_weight=wts[tri]).predict_proba(X.loc[tei].fillna(-1))[:, 1]
        rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=seed, n_jobs=4)
        return rf.fit(X.loc[tri].fillna(-1), y.loc[tri], sample_weight=wts[tri]).predict(X.loc[tei].fillna(-1))
    if task == 'cls':
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
                                            categorical_features='from_dtype', random_state=seed)
        return gb.fit(Xg.loc[tri], y.loc[tri], sample_weight=wts[tri]).predict_proba(Xg.loc[tei])[:, 1]
    gb = HistGradientBoostingRegressor(loss='quantile', quantile=0.5, max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                       l2_regularization=1.0, categorical_features='from_dtype', random_state=seed)
    return gb.fit(Xg.loc[tri], y.loc[tri], sample_weight=wts[tri]).predict(Xg.loc[tei])

def run(task):
    d = df if task == 'cls' else (df[(df['sold'] == 1) & (df['stage'] == 'ПП')] if task == 'reg_pp' else df[df['sold'] == 1])
    d = d.reset_index(drop=True)
    y = d['sold'].astype(int) if task == 'cls' else d['k'].astype(float)
    cats = category_levels(task)
    for column in CAT:
        unknown = set(d[column]) - set(cats[column])
        if unknown:
            raise ValueError(f'Некодированные категории {column}: {unknown}')
    X = design(d, cats)
    Xg = d[CAT + NUM].copy()
    for c in CAT:
        Xg[c] = pd.Categorical(Xg[c], categories=cats[c])
    wts = d['w'].values
    res = collections.defaultdict(list)
    oof_all = {}
    predictions = []
    procs = d['proc'].values
    for rep in range(REP):
        rng = np.random.RandomState(SEED + rep)
        uniq = np.unique(procs); perm = dict(zip(uniq, rng.permutation(len(uniq))))
        groups = np.array([perm[p] for p in procs])
        oof = {m: np.full(len(d), np.nan) for m in ('B0', 'kNN', 'RF', 'GB')}
        oof.update({'GB_q10': np.full(len(d), np.nan), 'GB_q90': np.full(len(d), np.nan),
                    'kNN_q10': np.full(len(d), np.nan), 'kNN_q90': np.full(len(d), np.nan)})
        test_fold = np.zeros(len(d), dtype=int)
        folds = GroupKFold(n_splits=5).split(X, y, groups)
        for fold, (tr_i, te_i) in enumerate(folds, start=1):
            assert set(procs[tr_i]).isdisjoint(procs[te_i])
            test_fold[te_i] = fold
            tr, te = d.iloc[tr_i], d.iloc[te_i]
            oof['B0'][te_i] = b0_pred(tr, te, y, task == 'cls')
            oof['kNN'][te_i], oof['kNN_q10'][te_i], oof['kNN_q90'][te_i] = knn_pred(tr, te, y, task == 'cls')
            if task == 'cls':
                rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=SEED + rep, n_jobs=4)
                rf.fit(X.iloc[tr_i].fillna(-1), y.iloc[tr_i], sample_weight=wts[tr_i])
                oof['RF'][te_i] = rf.predict_proba(X.iloc[te_i].fillna(-1))[:, 1]
                gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
                                                    categorical_features='from_dtype', random_state=SEED + rep)
                gb.fit(Xg.iloc[tr_i], y.iloc[tr_i], sample_weight=wts[tr_i])
                oof['GB'][te_i] = gb.predict_proba(Xg.iloc[te_i])[:, 1]
            else:
                rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=SEED + rep, n_jobs=4)
                rf.fit(X.iloc[tr_i].fillna(-1), y.iloc[tr_i], sample_weight=wts[tr_i])
                oof['RF'][te_i] = rf.predict(X.iloc[te_i].fillna(-1))
                for nm, q in (('GB', 0.5), ('GB_q10', 0.1), ('GB_q90', 0.9)):
                    gb = HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                                       l2_regularization=1.0, categorical_features='from_dtype', random_state=SEED + rep)
                    gb.fit(Xg.iloc[tr_i], y.iloc[tr_i], sample_weight=wts[tr_i])
                    oof[nm][te_i] = gb.predict(Xg.iloc[te_i])
        for m in ('B0', 'kNN', 'RF', 'GB'):
            ok = ~np.isnan(oof[m])
            met = cls_metrics(y.values[ok], oof[m][ok], wts[ok]) if task == 'cls' else reg_metrics(y.values[ok], oof[m][ok], wts[ok])
            for kk, vv in met.items():
                res[f'{m}.{kk}'].append(vv)
        if task != 'cls':
            ww = wts / wts.sum()
            for m in ('GB', 'kNN'):
                inside = (y.values >= oof[m + '_q10']) & (y.values <= oof[m + '_q90'])
                res[m + '.cover80'].append(float(np.sum(ww * inside)))
                res[m + '.width80'].append(wmed(oof[m + '_q90'] - oof[m + '_q10'], wts))
        assert np.all(test_fold > 0)
        frame = d[['id', 'proc', 'stage', 'group', 'V', 'w']].copy()
        frame['repeat'] = rep + 1
        frame['test_fold'] = test_fold
        frame['y'] = y.values
        for model, values in oof.items():
            if task != 'cls' or model in ('B0', 'kNN', 'RF', 'GB'):
                frame[model] = values
        predictions.append(frame)
        if rep == 0:
            oof_all = oof
    summary = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in res.items()}
    # точность внутри этапов (повтор 1)
    if task == 'cls':
        summary['auc_stage'] = {}
        for m in ('B0', 'kNN', 'RF', 'GB'):
            summary['auc_stage'][m] = {}
            for st in ('Первые', 'Повторные', 'ПП'):
                msk = (d['stage'] == st).values & ~np.isnan(oof_all[m])
                if len(set(y.values[msk])) == 2:
                    summary['auc_stage'][m][st] = float(roc_auc_score(y.values[msk], oof_all[m][msk], sample_weight=wts[msk]))
    # Проверка по более поздним публикациям. Для обучения ограничиваем также дату завершения
    # и дату заключения договора, если он служил источником цены.
    tr = d[d['w_early'].notna()].copy()
    tr['w'] = tr['w_early']
    te = d[d['d_pub'].ge(CUTOFF)]
    training_weights = d['w_early'].to_numpy()
    assert set(tr['proc']).isdisjoint(te['proc'])
    summary['time'] = {'n_train': int(len(tr)), 'n_test': int(len(te))}
    for m in ('B0', 'kNN', 'RF', 'GB'):
        pr = np.asarray(fit_predict(m, tr, te, y, X, Xg, training_weights, task, SEED), dtype=float)
        ok = ~np.isnan(pr); yy = y.loc[te.index].values[ok]; ww = wts[te.index.values][ok]
        summary['time'][m] = cls_metrics(yy, pr[ok], ww) if task == 'cls' else reg_metrics(yy, pr[ok], ww)
    # важность признаков: перестановочная, на отложенных процедурах, по модели GB
    gkf = GroupKFold(n_splits=5)
    imps = collections.defaultdict(list)
    for tr_i, te_i in gkf.split(X, y, d['proc'].values):
        if task == 'cls':
            gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
                                                categorical_features='from_dtype', random_state=SEED)
            scoring = 'roc_auc'
        else:
            gb = HistGradientBoostingRegressor(loss='quantile', quantile=0.5, max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                               l2_regularization=1.0, categorical_features='from_dtype', random_state=SEED)
            scoring = 'neg_mean_absolute_error'
        gb.fit(Xg.iloc[tr_i], y.iloc[tr_i], sample_weight=wts[tr_i])
        pi = permutation_importance(gb, Xg.iloc[te_i], y.iloc[te_i], scoring=scoring, n_repeats=10, random_state=SEED, sample_weight=wts[te_i])
        for c, v in zip(Xg.columns, pi.importances_mean):
            imps[c].append(float(v))
    summary['importance'] = {c: float(np.mean(v)) for c, v in sorted(imps.items(), key=lambda kv: -np.mean(kv[1]))}
    summary['n'] = int(len(d)); summary['procs'] = int(d['proc'].nunique())
    return summary, pd.concat(predictions, ignore_index=True)

if __name__ == '__main__':
    out = {}
    for task in ('cls', 'reg', 'reg_pp'):
        s, o = run(task)
        out[task] = s
        o.to_csv(W + f'/data/oof_{task}.csv', index=False)
        print('==', task, 'n', s['n'], 'процедур', s['procs'])
        for k, v in s.items():
            if isinstance(v, dict) and 'mean' in v:
                print(f'  {k:14s} {v["mean"]:.4f} ± {v["sd"]:.4f}')
        print('  важность', {k: round(v, 4) for k, v in list(s['importance'].items())[:8]})
    json.dump(out, open(W + '/data/models.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
