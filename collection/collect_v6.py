# -*- coding: utf-8 -*-
"""Сбор результатов торгов в банкротстве с ЭТП «Центр Реализации» (bankrupt.centerr.ru), версия 6 (29.11.2026): + график снижения цены публичного предложения: сбой сети отличается от отсутствия лота, при сбоях пауза.
В репозитории сохранён для проверки извлечения признаков. Расчёты статьи используют data/cards.csv.
В карточках и протоколах учитываются числовые показатели, даты, тип должника, вид имущества,
субъект РФ и признаки, вычисленные по описанию. Сам текст описания не сохраняется.
Аргументы модуля collect_v6.py: START END STEP OUT.csv K N [PREVIOUS.csv ...].
K задаёт номер потока от 0 до N - 1. Для одного потока K = 0, N = 1.
Модуль использует requests и утилиту textutil из macOS. Для воспроизведения результатов статьи не требуется.
"""
import sys, re, html, csv, time, os, subprocess, tempfile, random
import requests

BASE = 'https://bankrupt.centerr.ru'
S = requests.Session(); S.headers['User-Agent'] = 'Mozilla/5.0 (academic research; low rate)'

FAILS = [0]
def get(url, binary=False):
    """('ok', данные) | ('absent', None) для 403/404/410 | ('fail', None) после повторов."""
    for k in range(3):
        try:
            r = S.get(url, timeout=45)
            if r.status_code == 200:
                FAILS[0] = 0
                return 'ok', (r.content if binary else r.text)
            if r.status_code in (403, 404, 410):
                FAILS[0] = 0
                return 'absent', None
        except requests.RequestException:
            pass
        time.sleep(10 * (k + 1))
    FAILS[0] += 1
    return 'fail', None

def wait_site():
    """После двух сбоев подряд ждать, пока площадка снова ответит (robots.txt), без ускорения."""
    if FAILS[0] < 2:
        return
    while True:
        time.sleep(300)
        try:
            if S.get(BASE + '/robots.txt', timeout=30).status_code == 200:
                FAILS[0] = 0
                return
        except requests.RequestException:
            pass

def flat(t):
    t = re.sub(r'<(script|style)[^>]*>.*?</\1>', ' ', t, flags=re.S)
    t = html.unescape(re.sub(r'<[^>]+>', ' | ', t))
    return re.sub(r'(\s*\|\s*)+', ' | ', re.sub(r'\s+', ' ', t))

def money(s):
    s = (s or '').replace('\xa0', ' ').replace(' ', '')
    m = re.match(r'(\d+)(?:[.,](\d{1,2}))?', s)
    return float(m.group(1) + '.' + (m.group(2) or '0')) if m else None

REG = [('Москва', r'\bг\.?\s*Москв|город[а-я]* Москв|\bМосква\b(?!\s*обл)'), ('Санкт-Петербург', r'Санкт-Петербург|С\.-Петербург|\bСПб\b'),
       ('Московская область', r'Московск\w* обл'), ('Ленинградская область', r'Ленинградск\w* обл'), ('Севастополь', r'Севастопол')]
for nm in ['Адыгея', 'Алтай', 'Башкортостан', 'Бурятия', 'Дагестан', 'Ингушетия', 'Кабардино-Балкар', 'Калмыкия', 'Карачаево-Черкес', 'Карелия', 'Коми',
           'Крым', 'Марий Эл', 'Мордови', 'Саха', 'Якути', 'Северная Осетия', 'Татарстан', 'Тыва', 'Удмурт', 'Хакаси', 'Чечен', 'Чуваш',
           'Алтайск', 'Забайкальск', 'Камчатск', 'Краснодарск', 'Красноярск', 'Пермск', 'Приморск', 'Ставропольск', 'Хабаровск',
           'Амурск', 'Архангельск', 'Астраханск', 'Белгородск', 'Брянск', 'Владимирск', 'Волгоградск', 'Вологодск', 'Воронежск', 'Ивановск',
           'Иркутск', 'Калининградск', 'Калужск', 'Кемеровск', 'Кировск', 'Костромск', 'Курганск', 'Курск', 'Липецк', 'Магаданск',
           'Мурманск', 'Нижегородск', 'Новгородск', 'Новосибирск', 'Омск', 'Оренбургск', 'Орловск', 'Пензенск', 'Псковск', 'Ростовск',
           'Рязанск', 'Самарск', 'Саратовск', 'Сахалинск', 'Свердловск', 'Смоленск', 'Тамбовск', 'Тверск', 'Томск', 'Тульск', 'Тюменск',
           'Ульяновск', 'Челябинск', 'Ярославск', 'Еврейск', 'Ненецк', 'Ханты-Мансийск', 'Чукотск', 'Ямало-Ненецк', 'Донецк', 'Луганск',
           'Запорожск', 'Херсонск']:
    REG.append((nm, re.escape(nm)))

def region(text):
    for nm, pat in REG:
        if re.search(pat, text):
            return nm
    return ''

def features(descr):
    low = descr.lower()
    area = re.search(r'(\d[\d\s]*[.,]?\d*)\s*(?:кв\.?\s*м|м2|м²|кв\.\s*метр)', low)
    year = re.search(r'(?:год[а-я]* (?:выпуска|изготовления)|г\.\s*в\.|выпуска)\D{0,12}((?:19[6-9]\d|20[0-2]\d))', low) or re.search(r'\b((?:19[8-9]\d|20[0-2]\d))\s*г(?:ода|\.)?\s*(?:выпуска|в\.)', low)
    a = None
    if area:
        try: a = float(area.group(1).replace(' ', '').replace(',', '.'))
        except ValueError: a = None
    return dict(area_m2=a, year_made=int(year.group(1)) if year else None,
                pledge=1 if re.search(r'залог|обременен', low) else 0,
                share=1 if re.search(r'\bдол[яиюей]\b|\d+\s*/\s*\d+\s*дол', low) else 0,
                descr_len=len(descr))

AMT = re.compile(r'(\d{1,3}(?: \d{3})+|\d+)(?:[.,](\d{2}))?\s*руб\.?\s*(?:(\d{2})\s*коп)?')
def reason(sec):
    s = sec.lower()
    if re.search(r'не были? представлен|не поступ|не подан|отсутстви[ея] заявок|заявок .{0,20}не', s): return 'нет заявок'
    if re.search(r'не было допущенн|ни один .{0,30}не допущ|отказано в допуске всем|нет допущенн', s): return 'не допущены'
    if re.search(r'единственн|только од(ин|на)|одна заявка|один участник|одного участника', s): return 'один участник'
    if re.search(r'ни один из участников не|не сделал|не поступило предложени|не подали предложени', s): return 'нет ставок'
    return 'иное'

def lot(i):
    st_, t = get(f'{BASE}/public/public-offers/lots/view/{i}/')
    if st_ == 'fail':
        return 'fail'
    if not t or 'Начальная цена' not in t:
        return None
    s = flat(t)
    f = lambda pat: (re.search(pat, s) or [None, ''])[1].strip()
    kind = 'иное'
    head = f(r'Информация об? ([^|]{3,40}?) №')
    h = (head or s[:6000]).lower()
    kind = 'ПП' if 'публичн' in h else ('аукцион' if 'аукцион' in h else ('конкурс' if 'конкурс' in h else kind))
    descr = f(r'Сведения об имуществе должника, его составе, характеристиках, описание, порядок ознакомления: \| ([^|]{0,1500})') or f(r'Наименование: \| ([^|]{0,400})')
    lotname = f(r'Номер: \| \d+ \| [^|]*?\| ?Наименование: \| ([^|]{0,400})') or f(r'Дата начала первого интервала: \| [^|]+ \| Наименование: \| ([^|]{0,400})')
    cls = f(r'Классификатор ЕФРСБ: \| (.*?) \| (?:Интервалы|Обеспечение заявки|Способ расчета|Информация|Сведения|Порядок|Дата|Задаток)')[:300]
    rec = dict(id=i, kind=kind, status=f(r'Статус: \| ([^|]+)'), start=money(f(r'Начальная цена, руб\.: \| ([^|]+)')),
               repeated=f(r'Повторные торги: \| ([^|]+)'), debtor=debtor_type(s),
               date_end=f(r'Дата подведения результатов: \| ([^|]+)') or f(r'Дата завершения торгов: \| ([^|]+)') or f(r'Дата окончания последнего интервала: \| ([^|]+)') or f(r'Дата окончания представления заявок на участие: \| ([^|]+)'),
               date_pub=f(r'Дата размещения сообщения в Едином федеральном реестре сведений о банкротстве: \| ([^|]+)'),
               efrsb_class=cls, cad_reg=(re.search(r'(?<![\d:])(\d{2}):\d{1,2}:\d{5,7}:\d+', descr + ' ' + lotname) or [None, ''])[1],
               price_contract=money(f(r'Цена договора, .{1,4}уб\.: \| ([^|]+)')), date_contract=f(r'Дата заключения договора: \| ([^|]+)'),
               cur_price=money(f(r'Текущая цена, руб\.: \| ([^|]+)')), date_int1=f(r'Дата начала первого интервала: \| ([^|]+)'), region=region(descr + ' ' + lotname + ' ' + f(r'Место[^|]{0,40}: \| ([^|]{0,200})')) or region(f(r'Наименование: \| ([^|]{0,500}(?:ОГРН|ИНН)[^|]{0,300})')),
               pp_min=money(f(r'(?:Минимальная цена|Цена отсечения)[^|]{0,40}: \| ([^|]+)')),
               price_sale=None, n_part=None, single=None, reason='', bid_max=None, n_bids=None, proc=proc_id(t, s), proto_fail=0)
    rec.update(features(descr + ' ' + lotname))
    rec.update(intervals(s, rec['start']))
    m = None
    for a in re.finditer(r"href='(/public/attachments/file/(\d+)/[^']+)'[^>]*>([^<]+)</a>", t):
        name = html.unescape(a.group(3))
        if 'определении участников' in name:
            continue
        if 'езультат' in name or 'ротокол торгов' in name:
            m = a
    if rec['status'] in ('Окончен', 'Не состоялся') and m:
        time.sleep(0.5)
        st2, b = get(BASE + m.group(1), binary=True)
        if st2 == 'fail':
            rec['proto_fail'] = 1
        if b:
            with tempfile.NamedTemporaryFile(suffix='.doc', delete=False) as fh:
                fh.write(b); p = fh.name
            try:
                txt = subprocess.run(['textutil', '-convert', 'txt', '-stdout', p], capture_output=True, text=True, timeout=60).stdout
            finally:
                os.unlink(p)
            txt = re.sub(r'\s+', ' ', txt.replace('\xa0', ' '))
            k9 = txt.find('Ценовые предложения участников'); k10 = txt.find('Результаты проведения')
            sec9 = txt[k9:k10] if 0 <= k9 < k10 else ''
            sec10 = txt[k10:k10 + 1500] if k10 >= 0 else txt[-1500:]
            vals = [float(x.group(1).replace(' ', '') + '.' + (x.group(2) or x.group(3) or '00')) for x in AMT.finditer(sec9)]
            rec['bid_max'] = max(vals) if vals else None
            rec['n_bids'] = len(vals)
            rec['single'] = 1 if re.search(r'единственн', txt, re.I) else 0
            rec['n_part'] = len(re.findall(r'\(ИНН', txt.split('Перечень участников', 1)[-1].split('Начальная цена', 1)[0])) or None
            if rec['status'] == 'Окончен':
                sec = txt.split('Результаты проведения', 1)[-1]
                sec = sec.split('Размещение протокола', 1)[0]
                prices = [float(x.group(1) + '.' + x.group(2)) for x in re.finditer(r'(?<!\d)(\d{1,12})\s*руб\.?\s*(\d{2})\s*коп', sec)]
                rec['price_sale'] = max(prices) if prices else None
            else:
                rec['reason'] = reason(sec10 + ' ' + sec9)
    return rec

def debtor_type(s):
    if re.search(r'конкурсн\w* управляющ', s, re.I): return 'организация'
    if re.search(r'финансов\w* управляющ', s, re.I): return 'гражданин'
    if re.search(r'Наименование: \| [^|]{0,120}\b(ООО|АО|ПАО|ЗАО|ОАО|НАО|ГУП|МУП|ФГУП|СПК|ТСЖ|ЖСК|АНО)\b', s): return 'организация'
    return ''

IV = re.compile(r'(\d{2}\.\d{2}\.\d{4}) \d{2}:\d{2} \| \d{2}\.\d{2}\.\d{4} \d{2}:\d{2} \| \d{2}\.\d{2}\.\d{4} \d{2}:\d{2} \| '
                r'(\d{2}\.\d{2}\.\d{4}) \d{2}:\d{2} \| (\d+(?:,\d+)?) \| ([\d ]+,\d{2}) \| ([\d ]+,\d{2})')
def intervals(s, start):
    """График публичного предложения: число интервалов, минимальная цена к начальной, длительность, медианный шаг."""
    i = s.find('Интервалы снижения цены')
    if i < 0:
        return dict(pp_nint=None, pp_floor=None, pp_days=None, pp_step=None)
    rows = IV.findall(s[i:i + 200000])
    if not rows:
        return dict(pp_nint=None, pp_floor=None, pp_days=None, pp_step=None)
    import datetime as _dt
    d = lambda x: _dt.datetime.strptime(x, '%d.%m.%Y').date()
    prices = [money(r[4]) for r in rows]
    steps = sorted(float(r[2].replace(',', '.')) for r in rows[1:]) or [0.0]
    return dict(pp_nint=len(rows), pp_floor=round(min(prices) / start, 5) if start else None,
                pp_days=(d(rows[-1][1]) - d(rows[0][0])).days, pp_step=steps[len(steps) // 2])

def proc_id(t, s):
    m = re.search(r'Информация об? [^|]{3,40}? №\s*0*(\d+)', s)
    return m.group(1) if m else ''

FIELDS = ['id', 'kind', 'status', 'start', 'repeated', 'debtor', 'date_end', 'date_pub', 'efrsb_class', 'region', 'pp_min',
          'area_m2', 'year_made', 'pledge', 'share', 'descr_len', 'price_sale', 'n_part', 'single', 'reason', 'bid_max', 'n_bids', 'proc', 'proto_fail', 'cad_reg', 'price_contract', 'date_contract', 'cur_price', 'date_int1', 'pp_nint', 'pp_floor', 'pp_days', 'pp_step']

def main():
    # START END STEP OUT K N [готовые.csv ...]: поток K из N берет каждый N-й номер, от новых лотов к старым
    a, b, step, out, k, nw = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    skip = set()
    for f in sys.argv[7:] + [out]:
        if os.path.exists(f):
            with open(f, encoding='utf-8') as fh:
                skip |= {int(r['id']) for r in csv.DictReader(fh) if r['status'] != 'ошибка'}
    ids = [i for j, i in enumerate(range(a, b, step)) if j % nw == k][::-1]
    new = not os.path.exists(out)
    with open(out, 'a', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        n = 0
        for i in ids:
            if i in skip:
                continue
            wait_site()
            try:
                r = lot(i)
            except Exception:
                r = 'fail'
            if r == 'fail':
                w.writerow({'id': i, 'status': 'ошибка'})
            else:
                w.writerow(r if r else {'id': i, 'status': 'нет'})
                n += 1 if r else 0
            fh.flush()
            time.sleep(0.8 + random.random() * 0.4)
    print('готово', n)

if __name__ == '__main__':
    main()
