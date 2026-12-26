"""Evaluate identity-bearing sample coverage only; no formal performance or return.

Input remains in original ZIP. Output consists of aggregate diagnostics only.
"""
from pathlib import Path
from datetime import date, timedelta
from collections import Counter
import zipfile,json,re,hashlib,io
import pandas as pd

ROOT=Path(__file__).resolve().parent
ZIP=ROOT.parents[1]/'数据'/'HistoricalData_公开样本'/'options_sample_2022H2_v5.zip'
OUT=ROOT/'2022H2_受限样本评估'
COLS=['contract','underlying','expiration','type','strike','quote_date','bid','ask',
      'volume','delta','underlying_close','settlement_time']

def main():
    OUT.mkdir(exist_ok=True)
    days={};meta={}
    with zipfile.ZipFile(ZIP) as z:
        manifest=json.loads(z.read('day_by_date/manifest.json'))
        hashes={item['name']:item['sha256'] for item in manifest['files']}
        verified_hashes=0
        paths=[x for x in z.namelist() if re.fullmatch(r'day_by_date/2022-\d\d-\d\d_options\.csv',x)]
        for f in sorted(paths):
            day=date.fromisoformat(Path(f).name[:10])
            if day.weekday()!=4:continue
            content=z.read(f)
            if hashes.get(Path(f).name)!=hashlib.sha256(content).hexdigest():
                raise ValueError(f'sample manifest hash mismatch: {f}')
            verified_hashes+=1
            d=pd.read_csv(io.BytesIO(content),usecols=COLS,low_memory=False,dtype={'contract':'string','underlying':'string','type':'string'})
            d['root']=d.contract.str.extract(r'^([A-Z]+)',expand=False)
            d=d[d.root.isin(['SPX','SPXW','TSLA','KO'])].copy()
            d['expiry']=pd.to_datetime(d.expiration,errors='coerce')
            d['date']=pd.to_datetime(d.quote_date,errors='coerce')
            for c in ['bid','ask','volume','delta','underlying_close','strike']:
                d[c]=pd.to_numeric(d[c],errors='coerce')
            if not d.date.eq(pd.Timestamp(day)).all():raise ValueError(f'quote date mismatch {f}')
            if d.contract.isna().any() or d.duplicated('contract').any():raise ValueError(f'contract missing or duplicated {f}')
            days[day]=d.set_index('contract',drop=False)
    byweek=[]
    for day,d in days.items():
        exitday=day+timedelta(days=7)
        if exitday not in days:continue
        e=days[exitday]
        for market,roots in [('SPX', ['SPX','SPXW']),('TSLA',['TSLA']),('KO',['KO'])]:
            t=d[d.root.isin(roots)].copy()
            if market!='SPX':t=t[t.type=='call']
            else:t=t[t.type.isin(['call','put'])]
            maturity=(t.expiry-t.date).dt.days
            deltaok=((t.type=='call') & t.delta.between(0,1)) | ((t.type=='put') & t.delta.between(-1,0))
            eligible=(maturity.between(8,360)&(t.expiry>pd.Timestamp(exitday)) & t.bid.gt(0)&
                      t.ask.ge(t.bid)&t.volume.gt(0)&deltaok & t.underlying_close.gt(0))
            t=t[eligible]
            idx=t.index.intersection(e.index,sort=False)
            matched=e.loc[idx]
            entry_rows=t.loc[idx]
            metadata_mismatch=(entry_rows.expiry.ne(matched.expiry) | entry_rows.strike.ne(matched.strike) |
                               entry_rows.type.ne(matched.type) | entry_rows.root.ne(matched.root) |
                               entry_rows.settlement_time.fillna('').ne(matched.settlement_time.fillna('')))
            valid=matched.bid.ge(0)&matched.ask.ge(matched.bid)&matched.underlying_close.gt(0)&~metadata_mismatch
            byweek.append({'entry_date':day.isoformat(),'exit_date':exitday.isoformat(),'market':market,
                'eligible_entries':len(t),'matched_contract_id':len(idx),'missing_exit':len(t)-len(idx),
                'matched_metadata_mismatch':int(metadata_mismatch.sum()),
                'matched_valid_quotes':int(valid.sum()),'matched_exit_zero_volume':int((valid & matched.volume.eq(0)).sum()),
                'crosses_TSLA_split':market=='TSLA' and day<date(2022,8,25)<=exitday})
    result=pd.DataFrame(byweek)
    result.to_csv(OUT/'2022H2_周度候选覆盖_汇总.csv',index=False,encoding='utf-8-sig')
    if result.empty:raise ValueError('No weekly coverage; inspect sample')
    summary={'source':'HistoricalData.net free V5 sample, own ZIP; evaluation only',
      'csv_files_in_archive':len(paths),'fridays_available':len(days),'weekly_pairs_with_both_fridays':int(result.entry_date.nunique()),
      'friday_files_verified_against_embedded_manifest_sha256':verified_hashes,
      'available_fridays_without_next_friday':[x.isoformat() for x in sorted(days) if x+timedelta(days=7) not in days],
      'by_market':result.groupby('market')[['eligible_entries','matched_contract_id','missing_exit','matched_metadata_mismatch','matched_valid_quotes','matched_exit_zero_volume']].sum().to_dict(orient='index'),
      'period':{'first_entry':str(result.entry_date.min()),'last_entry':str(result.entry_date.max()),'last_exit':str(result.exit_date.max())},
      'split_crossing':result[result.crosses_TSLA_split].to_dict(orient='records'),
      'entry_filter':'DTE 8-360, expiry strictly after exit, entry bid>0, ask>=bid, volume>0, valid delta and underlying; market index call+put, stock call only',
      'limitations':['quotes asynchronous and no quote timestamp','contract ID provider-supplied, not verified with OCC',
        'no per-contract deliverable or multiplier','last possible exit date outside sample not assessed',
        'trading calendar and early close require verification','no performance or economic conclusion']}
    (OUT/'2022H2_可行性核验摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
