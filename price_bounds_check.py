"""Размер и профиль групп при возвращении всех наблюдений за ценовыми порогами."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

root = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
sys.argv = [sys.argv[0],str(root)]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build
from group_checks import weighted_median

def indicators(rows):
    sold=rows[rows['sold'].eq(1)]
    return {'lots':len(rows),'sales':len(sold),'procedure_count':rows['proc'].nunique(),
            'procedures_with_sales':sold['proc'].nunique(), 'sale_rate_pct':100*np.average(rows['sold'],weights=rows['w']),
            'median_k_pct':100*weighted_median(sold)}

def main():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'all_prices.csv'
        with contextlib.redirect_stdout(io.StringIO()):
            build.main(include_extreme_prices=True, output_path=path)
        complete=pd.read_csv(path,dtype={'proc':str})
    bounded=pd.read_csv(root/'data'/'base.csv',dtype={'proc':str})
    new=complete[~complete['id'].isin(bounded['id'])]
    assert len(new)==10 and new['sold'].eq(1).all()
    result=[]
    for name,sample in [('С порогами',bounded),('Все цены',complete)]:
        offers=sample[sample['stage'].eq('ПП')]
        result.append({'sample':name,'slice':'Все ПП',**indicators(offers)})
        for group,rows in offers.groupby('group',sort=True):
            result.append({'sample':name,'slice':group,**indicators(rows)})
    with (root/'results'/'price_bounds_sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    for row in result:
        if row['slice'] in ('Все ПП','Права требования'):
            print(row)

if __name__=='__main__':
    main()
