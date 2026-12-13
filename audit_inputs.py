"""Независимая сверка отбора, источников цен и расчетных полей с сохраненным снимком."""
import csv
from collections import Counter
from datetime import datetime
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def date(s):
    return datetime.strptime(s[:10], '%d.%m.%Y').date().isoformat() if s else ''

def optional_amount(s):
    return float(s) if s else None

def require(condition, label):
    if not condition:
        raise ValueError(label)

def main():
    cards = read(ROOT/'data/cards.csv')
    raw = {int(r['id']):r for r in cards}
    base = read(ROOT/'data/base.csv')
    rows = {int(r['id']):r for r in base}
    dictionary = {r['first_label']:r['group'] for r in read(ROOT/'class_map.csv')}
    require(len(raw)==len(cards) and len(rows)==len(base), 'Повторный идентификатор')
    planned = set(range(1150000,1164000,4)) | set(range(1164000,1172500,2))
    reasons = Counter()
    retained = set()
    for lot, card in raw.items():
        if card['status'] not in ['Окончен','Не состоялся'] or date(card['date_pub']) > '2026-09-30':
            continue
        if lot not in planned:
            reasons['off_design'] += 1
            continue
        if card['kind'] not in ['аукцион','ПП']:
            reasons['kind'] += 1
            continue
        if card['kind'] == 'ПП' and card['repeated'] == 'Да':
            reasons['repeated_public_offer'] += 1
            continue
        stage = 'ПП' if card['kind']=='ПП' else ('Повторные' if card['repeated']=='Да' else 'Первые')
        start = optional_amount(card['start'])
        if start is None or start<=0:
            reasons['no_start'] += 1
            continue
        v = start if stage=='Первые' else start/0.9
        contract = optional_amount(card['price_contract'])
        protocol = optional_amount(card['price_sale'])
        price = contract or (protocol if card['status']=='Окончен' else None)
        if card['status']=='Окончен' and not price:
            reasons['missing_price'] += 1
            continue
        k = price/v if price else None
        if k is not None and not 0.005<=k<=5:
            reasons['extreme_k'] += 1
            continue
        retained.add(lot)
        require(lot in rows, f'Отобранный лот {lot}')
        r = rows[lot]
        require(r['stage']==stage and r['group']==dictionary[card['efrsb_class'].split(' | ')[0]], f'Этап и группа {lot}')
        require(r['proc']==card['proc'] and r['proc']!='', f'Процедура {lot}')
        require(int(r['sold'])==int(bool(price)) and r['price_source']==('contract' if contract else ('protocol' if price else '')), f'Исход {lot}')
        require(abs(float(r['V'])-v)<=0.0051, f'Ценовая база {lot}')
        require(r['d_pub']==date(card['date_pub']) and r['d_end']==date(card['date_end']), f'Даты {lot}')
        if price:
            require(float(r['price'])==price and abs(float(r['k'])-k)<=0.0000051, f'Цена {lot}')
        else:
            require(r['price']==r['k']=='', f'Отсутствующее наблюдение цены {lot}')
    require(set(rows)==retained and len(rows)==2133, 'Совпадение всех номеров итоговой базы')
    sizes=Counter(r['proc'] for r in base)
    for lot,r in rows.items():
        sw=2 if lot<1164000 else 1
        require(int(r['sw'])==sw and int(r['proc_lots'])==sizes[r['proc']], 'Число лотов процедуры')
        require(isclose(float(r['w']),round(sw/sizes[r['proc']],6)), f'Вес {lot}')
    both = [raw[i] for i,r in rows.items() if r['sold']=='1' and raw[i]['price_sale'] and raw[i]['price_contract']]
    bad_step = [r for r in base if r['pp_step'] and float(r['pp_step']) > 100]
    realty={'Земельные участки','Жилая недвижимость','Нежилая недвижимость'}
    movable={'Автомобили','Транспорт и спецтехника','Оборудование'}
    result={
        'numbers_recorded':len(raw),'numbers_planned':len(planned),'planned_numbers_absent':len(planned-set(raw)),
        'recorded_outside_design':len(set(raw)-planned),'observed_dates_included':[min(r['d_pub'] for r in base),max(r['d_pub'] for r in base)],
        'exclusions_among_completed_before_publication_cutoff':dict(reasons),
        'numbers_retained':len(rows),'procedures':len(sizes),'positive_outcomes':sum(int(r['sold']) for r in base),
        'both_price_sources':len(both),'two_prices_exactly_equal':sum(float(r['price_sale'])==float(r['price_contract']) for r in both),
        'price_source_counts':dict(Counter(r['price_source'] for r in base if r['sold']=='1')),
        'area_any_group':sum(bool(r['area']) for r in base),'area_in_realty':sum(bool(r['area']) and r['group'] in realty for r in base),
        'year_any_group':sum(bool(r['year']) for r in base),
        'valid_year_in_vehicles_and_equipment':sum(bool(r['year']) and r['group'] in movable and 1950<int(float(r['year']))<=int(r['d_pub'][:4]) for r in base),
        'pp_schedule_available':sum(bool(r['pp_floor']) for r in base if r['stage']=='ПП'),
        'ambiguous_decrease_above_100':len(bad_step),'positive_outcomes_with_decrease_above_100':sum(int(r['sold']) for r in bad_step),
        'maximum_historical_pp_step':max(float(r['pp_step']) for r in bad_step),
    }
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'input_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Проверены отбор и расчетные поля для всех',len(rows),'лотов.')

if __name__ == '__main__':
    main()
