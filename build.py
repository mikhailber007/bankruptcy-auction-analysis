# -*- coding: utf-8 -*-
"""Сборка аналитической базы из сохраненных полей карточек и протоколов.

Команда: python3.11 build.py КАТАЛОГ_ПАКЕТА
Выходной файл: data/base.csv. Используются завершенные аукционы и публичные предложения.
V – расчетный ориентир на основе начальной цены первых торгов. Для последующих
этапов он восстанавливается делением начальной цены этапа на 0,9.
Цена договора имеет приоритет. При завершенных торгах без цены договора
используется извлеченная из итогового протокола сумма. Отношение цены к V
обозначается k, отношение цены к начальной цене текущего этапа – k_st.
"""
import sys, csv, re, math, collections, datetime as dt

W = sys.argv[1]

def load():
    with open(W + '/data/cards.csv', encoding='utf-8', newline='') as fh:
        return {int(row['id']): row for row in csv.DictReader(fh)}

def fnum(x):
    try:
        return float(x) if x not in ('', None) else None
    except ValueError:
        return None

def date(x):
    m = re.match(r'(\d{2})\.(\d{2})\.(\d{4})', x or '')
    return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1))) if m else None

with open(W + '/class_map.csv', encoding='utf-8', newline='') as fh:
    CLASS_MAP = {row['first_label']: row['group'] for row in csv.DictReader(fh)}


def group(class_list):
    first_label = (class_list or '').split(' | ')[0].strip()
    if first_label not in CLASS_MAP:
        raise ValueError(f'В словаре отсутствует метка {first_label!r}')
    return CLASS_MAP[first_label]


FED = {  # две выделенные агломерации для укрупненного регионального признака
    'Москва': 'Москва и область', 'Московская область': 'Москва и область',
    'Санкт-Петербург': 'Санкт-Петербург и область', 'Ленинградская область': 'Санкт-Петербург и область'}
CAD = {'77': 'Москва', '50': 'Московская область', '78': 'Санкт-Петербург', '47': 'Ленинградская область'}

def stage(r):
    if r['kind'] == 'ПП':
        return 'ПП'
    return 'Повторные' if r['repeated'] == 'Да' else 'Первые'

def main(include_extreme_prices=False, output_path=None):
    by = load()
    allrows = list(by.values())
    present = [r for r in allrows if r['status'] not in ('нет', 'ошибка')]
    done = [r for r in present if r['status'] in ('Окончен', 'Не состоялся')]
    excl = collections.Counter()
    base = []
    CUT = 1164000   # ниже – каждый 4-й номер (вес 2), выше – каждый 2-й (вес 1)
    LAST = dt.date(2026, 9, 30)   # позже итоги подведены лишь у части лотов (цензурирование)
    n_late = 0
    for r in present:
        dp = date(r['date_pub'])
        if dp and dp > LAST:
            n_late += 1
    done = [r for r in done if not (date(r['date_pub']) and date(r['date_pub']) > LAST)]
    for r in done:
        if int(r['id']) < CUT and (int(r['id']) - 1150000) % 4 != 0:
            excl['вне схемы выборки (старший диапазон, шаг 4)'] += 1; continue
        if r['kind'] == 'конкурс' or r['kind'] == 'иное':
            excl['конкурс/иное'] += 1; continue
        if r['kind'] == 'ПП' and r['repeated'] == 'Да':
            excl['ПП с отметкой повторных торгов'] += 1; continue
        st = stage(r)
        start = fnum(r['start'])
        if not start or start <= 0:
            excl['нет начальной цены'] += 1; continue
        V = start if st == 'Первые' else start / 0.9
        pc, ps = fnum(r['price_contract']), fnum(r['price_sale'])
        price = pc if pc else ps
        sold = 1 if (r['status'] == 'Окончен' and price) or (r['status'] == 'Не состоялся' and pc) else 0
        if r['status'] == 'Окончен' and not price:
            excl['продажа без цены'] += 1; continue
        k = price / V if sold else None
        if sold and not include_extreme_prices and not (0.005 <= k <= 5):
            excl['k вне 0,005-5'] += 1; continue
        d_pub, d_end = date(r['date_pub']), date(r['date_end'])
        reg = r['region'] or CAD.get(r['cad_reg'], '')
        g = group(r['efrsb_class'])
        base.append(dict(
            id=r['id'], proc=r['proc'], stage=st, group=g, cls=(r['efrsb_class'] or '').split(' | ')[0],
            debtor=r['debtor'] or 'н/д', region=reg or 'н/д', reg2=FED.get(reg, 'Другие регионы' if (reg or r['cad_reg']) else 'н/д'),
            V=round(V, 2), start=start, logV=round(math.log10(V), 4), sold=sold, price=price if sold else '',
            k=round(k, 5) if sold else '', k_st=round(price / start, 5) if sold else '',
            single_contract=1 if r['status'] == 'Не состоялся' and pc else 0,
            reason=r['reason'], n_part=r['n_part'], pledge=r['pledge'], share=r['share'],
            area=r['area_m2'], year=r['year_made'], descr_len=r['descr_len'],
            pp_nint=r.get('pp_nint') or '', pp_floor=r.get('pp_floor') or '', pp_days=r.get('pp_days') or '', pp_step=r.get('pp_step') or '',
            d_pub=d_pub.isoformat() if d_pub else '', d_end=d_end.isoformat() if d_end else '',
            price_source=('contract' if pc else 'protocol') if sold else '',
            d_contract=str(date(r['date_contract'])) if pc and date(r['date_contract']) else '',
            days=(d_end - d_pub).days if d_pub and d_end else '', cur_price=r['cur_price']))
    # число лотов процедуры в выборке
    cnt = collections.Counter(b['proc'] for b in base)
    for b in base:
        b['proc_lots'] = cnt[b['proc']]
        b['sw'] = 2 if int(b['id']) < CUT else 1
        b['w'] = round(b['sw'] / b['proc_lots'], 6)
    keys = list(base[0].keys())
    with open(output_path or W + '/data/base.csv', 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(base)
    ids = [int(r['id']) for r in allrows]
    print('номеров просмотрено', len(allrows), 'диапазон', min(ids), max(ids), 'ошибок', sum(1 for r in allrows if r['status'] == 'ошибка'))
    print('карточек лотов', len(present), 'опубликовано после 30.09.2026', n_late, 'завершено', len(done), 'в базе', len(base), 'исключено', dict(excl))
    print('процедур', len(cnt), 'продаж', sum(b['sold'] for b in base), 'договоров с единств. участником', sum(b['single_contract'] for b in base))
    dp = sorted(b['d_pub'] for b in base if b['d_pub']); de = sorted(b['d_end'] for b in base if b['d_end'])
    print('даты публикации', dp[0], dp[-1], 'итоги', de[0], de[-1])
    print(collections.Counter((b['stage']) for b in base))
    print(collections.Counter(b['group'] for b in base).most_common())
    print(collections.Counter(b['debtor'] for b in base), collections.Counter(b['reg2'] for b in base))

if __name__ == '__main__':
    main()
