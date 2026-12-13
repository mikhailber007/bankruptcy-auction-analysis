"""Устойчивость профилей ПП при повторном отборе процедур целиком.

python profile_bootstrap.py КАТАЛОГ_ПАКЕТА КАТАЛОГ_РЕЗУЛЬТАТОВ
В каждой повторной выборке заново определяются оба общих ориентира и показатели
исходно представленных групп. Единица отбора – процедура, исходные веса
каждого лота во всех его копиях сохраняются. Результаты выражены в процентах
или процентных пунктах. Указанная частота – эмпирическая доля повторений.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPEATS = 10000
SEED = 20261213
GROUPS = ['Автомобили', 'Нежилая недвижимость', 'Права требования',
          'Жилая недвижимость', 'Земельные участки']
PAIRS = [('Права требования', 'Земельные участки'), ('Права требования', 'Автомобили')]


def prepare(rows, n_procedures):
    sales = rows[rows.sold.eq(1)]
    order = np.argsort(sales.k.to_numpy(), kind='stable')
    return (np.bincount(rows.proc_index, weights=rows.w, minlength=n_procedures),
            np.bincount(sales.proc_index, weights=sales.w, minlength=n_procedures),
            sales.k.to_numpy()[order], sales.w.to_numpy()[order], sales.proc_index.to_numpy()[order])


def indicators(inputs, copies):
    totals, sales, values, weights, procedures = inputs
    total_weight = copies @ totals
    freq = (copies @ sales) / total_weight if total_weight > 0 else np.nan
    counts = copies[procedures]
    x = np.repeat(values, counts)
    w = np.repeat(weights, counts)
    if len(x) == 0:
        return freq, np.nan
    centers = (np.cumsum(w) - 0.5*w) / w.sum()
    return freq, np.interp(0.5, centers, x)


def summarize_pair(subset, left, right, central, reps):
    delta = (central[left] - central[right])*100
    diffs = (reps[:,left,:] - reps[:,right,:])*100
    valid = np.isfinite(diffs).all(axis=1)
    diffs = diffs[valid]
    limits = np.percentile(diffs,[2.5,97.5],axis=0)
    a,b = delta >= 0
    return {'subset':subset, 'first_group':GROUPS[left-1], 'reference':'Все ПП' if right==0 else GROUPS[right-1],
            'sale_diff_pp':delta[0], 'k_diff_pp':delta[1], 'sale_diff_p025':limits[0,0],
            'sale_diff_p975':limits[1,0], 'k_diff_p025':limits[0,1], 'k_diff_p975':limits[1,1],
            'share_same_sale_side_pct':100*((diffs[:,0]>=0)==a).mean(),
            'share_same_k_side_pct':100*((diffs[:,1]>=0)==b).mean(),
            'share_same_both_sides_pct':100*np.mean(((diffs[:,0]>=0)==a)&((diffs[:,1]>=0)==b)),
            'valid_repeats':int(valid.sum())}


def run(subset, rows, seed):
    rows = rows.copy()
    rows['proc_index'], proc_ids = pd.factorize(rows.proc,sort=True)
    n = len(proc_ids)
    groups = [rows]+[rows[rows.group.eq(g)] for g in GROUPS]
    prepared = [prepare(g,n) for g in groups]
    central = np.array([indicators(inp,np.ones(n,dtype=int)) for inp in prepared])
    descriptives = [{'subset':subset, 'group':label, 'lots':len(g), 'sales':int(g.sold.sum()),
                     'procedures':g.proc.nunique(), 'procedures_with_sale':g.loc[g.sold.eq(1),'proc'].nunique(),
                     'sale_pct':v[0]*100,'k_pct':v[1]*100}
                    for label,g,v in zip(['Все ПП']+GROUPS,groups,central)]
    rng = np.random.default_rng(seed)
    probs = np.full(n,1/n)
    reps = np.empty((REPEATS,len(groups),2))
    for i in range(REPEATS):
        copies = rng.multinomial(n,probs)
        for j,inp in enumerate(prepared):
            reps[i,j] = indicators(inp,copies)
    for j,row in enumerate(descriptives):
        lo,hi=np.nanpercentile(reps[:,j,:]*100,[2.5,97.5],axis=0)
        row.update(sale_p025=lo[0],sale_p975=hi[0],k_p025=lo[1],k_p975=hi[1])
    out = [summarize_pair(subset,j,0,central,reps) for j in range(1,len(groups))]
    for a,b in PAIRS:
        out.append(summarize_pair(subset,GROUPS.index(a)+1,GROUPS.index(b)+1,central,reps))
    return descriptives,out


def main():
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    dest = Path(sys.argv[2]) if len(sys.argv)>2 else root / 'results'
    data = root/'data'; base = pd.read_csv(data/'base.csv',dtype={'proc':str})
    cards = pd.read_csv(data/'cards.csv',usecols=['id','efrsb_class'])
    pp = base[base.stage.eq('ПП')].merge(cards,on='id',validate='one_to_one')
    # По одной сохраненной позиции, а не обязательно по одному физическому объекту.
    single = pp[pp.efrsb_class.notna() & ~pp.efrsb_class.str.contains(' | ',regex=False,na=False)]
    points,pairs = [],[]
    for idx,(label,rows) in enumerate([('Все карточки',pp),('Одна позиция классификатора',single)]):
        p,d = run(label,rows,SEED+idx); points.extend(p); pairs.extend(d)
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(points).to_csv(dest/'profile_bootstrap_indicators.csv',index=False,float_format='%.4f')
    pd.DataFrame(pairs).to_csv(dest/'profile_bootstrap_comparisons.csv',index=False,float_format='%.4f')


if __name__ == '__main__':
    main()
