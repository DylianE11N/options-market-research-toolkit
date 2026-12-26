"""OptionsDX Jan-Feb entry, Mar exit 2023: diagnostic matching, NOT final returns.

No contract ID/root in input: expiry/strike/type is a *candidate* identifier only.
Unknown dividends, financing, option deliverables and executable index hedge.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'公开数据核验'/'依赖'))
import pandas as pd
import numpy as np
import json

INPUT=ROOT/'试运行_2023年1至2月'/'输入文件'
OUTPUT=ROOT/'试运行_2023年1至2月'/'输出文件'
OUTPUT.mkdir(parents=True,exist_ok=True)
FIELDS=['QUOTE_DATE','QUOTE_READTIME','UNDERLYING_LAST','EXPIRE_DATE','DTE','STRIKE',
        'C_BID','C_ASK','C_DELTA','C_VOLUME','C_IV',
        'P_BID','P_ASK','P_DELTA','P_VOLUME','P_IV']

def read_input(p):
    d=pd.read_csv(p,skipinitialspace=True,low_memory=False)
    d.columns=[x.strip().strip('[]').strip() for x in d.columns]
    missing=set(FIELDS)-set(d.columns)
    if missing:raise ValueError(f'{p.name}: missing {sorted(missing)}')
    d=d[FIELDS].copy()
    for k in FIELDS:
        if k not in ['QUOTE_DATE','QUOTE_READTIME','EXPIRE_DATE']:
            d[k]=pd.to_numeric(d[k],errors='coerce')
    d['QUOTE_DATE']=pd.to_datetime(d.QUOTE_DATE,errors='coerce')
    d['EXPIRE_DATE']=pd.to_datetime(d.EXPIRE_DATE,errors='coerce')
    d['input_file']=p.name
    return d

def transform(d,symbol,side):
    x=d[['QUOTE_DATE','QUOTE_READTIME','UNDERLYING_LAST','EXPIRE_DATE','DTE','STRIKE',
         f'{side}_BID',f'{side}_ASK',f'{side}_DELTA',f'{side}_VOLUME',f'{side}_IV','input_file']].copy()
    x.columns=['date','quote_readtime','spot','expiry','dte','strike','bid','ask','delta','volume','iv','input_file']
    x['symbol']=symbol;x['option_type']='call' if side=='C' else 'put'
    if ((x.strike.dropna()*1000 - np.round(x.strike.dropna()*1000)).abs()>1e-6).any():
        raise ValueError(f'{symbol} strike finer than 0.001: need new key policy')
    x['strike_milli']=(x.strike*1000).round().astype('Int64')
    return x

def audit_symbol(symbol):
    files=sorted(INPUT.glob(f'{symbol.lower()}_eod_20230[123].txt'))
    if len(files)!=3:raise ValueError(f'expected three monthly files for {symbol}')
    raw=pd.concat([read_input(f) for f in files],ignore_index=True)
    long=pd.concat([transform(raw,symbol,s) for s in (['C','P'] if symbol=='SPX' else ['C'])],ignore_index=True)
    key=['date','expiry','strike_milli','option_type']
    long['ambiguous_key']=long.duplicated(key,keep=False)
    if long[['date','expiry','strike_milli']].isna().any().any():
        raise ValueError(f'{symbol} missing key fields; review needed before joining')
    long['mid']=(long.bid+long.ask)/2
    a={'symbol':symbol,'raw_wide_rows':len(raw),'option_side_rows':len(long),
       'date_min':str(long.date.min().date()),'date_max':str(long.date.max().date()),
       'n_quote_dates':int(long.date.nunique()),'entry_volume_null':int(long.volume.isna().sum()),
       'delta_null':int(long.delta.isna().sum()),'iv_null':int(long.iv.isna().sum()),
       'zero_bid':int(long.bid.eq(0).sum()),'negative_bid':int(long.bid.lt(0).sum()),
       'crossed':int((long.ask<long.bid).sum()),'zero_volume':int(long.volume.eq(0).sum()),
       'duplicate_candidate_key_rows':int(long.ambiguous_key.sum()),
       'invalid_call_delta':int(((long.option_type=='call') & ~long.delta.between(0,1) & long.delta.notna()).sum()),
       'invalid_put_delta':int(((long.option_type=='put') & ~long.delta.between(-1,0) & long.delta.notna()).sum()),
       'missing_full_contract_id':True,
       'identity_warning':'candidate key only, cannot distinguish root, settlement or adjusted deliverables'}
    fridays=long[long.date.dt.dayofweek.eq(4) & (long.date<pd.Timestamp('2023-03-01'))].copy()
    fridays['exit_date']=fridays.date+pd.Timedelta(days=7)
    valid_delta=np.where(fridays.option_type.eq('call'),fridays.delta.between(0,1),fridays.delta.between(-1,0))
    # All entry filters depend only on information on entry date.
    entry=(fridays.dte.between(8,360)&(fridays.expiry>fridays.exit_date)&
           (fridays.bid>0)&(fridays.ask>=fridays.bid)&(fridays.volume>0)&
           (fridays.spot>0)&valid_delta)
    fridays=fridays[entry].copy()
    fridays=fridays.rename(columns={'date':'entry_date','bid':'entry_bid','ask':'entry_ask','mid':'entry_mid',
        'delta':'entry_delta','volume':'entry_volume','iv':'entry_iv','spot':'entry_spot',
        'ambiguous_key':'entry_ambiguous_key','quote_readtime':'entry_quote_readtime','input_file':'entry_source'})
    exitq=long[['date','expiry','strike_milli','option_type','bid','ask','mid','volume','spot','ambiguous_key','input_file']].copy()
    exitq=exitq.rename(columns={'date':'exit_date','bid':'exit_bid','ask':'exit_ask','mid':'exit_mid',
        'volume':'exit_volume','spot':'exit_spot','ambiguous_key':'exit_ambiguous_key','input_file':'exit_source'})
    # Ambiguous exit candidates remain flagged and are not used to compute PnL.
    exitq=exitq.drop_duplicates(['exit_date','expiry','strike_milli','option_type'],keep='first')
    pairs=fridays.merge(exitq,on=['exit_date','expiry','strike_milli','option_type'],how='left',validate='many_to_one',indicator=True)
    pairs['status']='candidate_pair_only'
    pairs.loc[pairs._merge.eq('left_only'),'status']='exit_missing'
    ambiguous=pairs.entry_ambiguous_key|pairs.exit_ambiguous_key.fillna(False).astype(bool)
    pairs.loc[ambiguous,'status']='ambiguous_candidate_key'
    invalid=pairs.exit_bid.isna()|pairs.exit_ask.isna()|pairs.exit_bid.lt(0)|pairs.exit_ask.lt(pairs.exit_bid)|pairs.exit_spot.le(0)|pairs.exit_spot.isna()
    pairs.loc[(pairs.status=='candidate_pair_only')&invalid,'status']='invalid_exit_quote_or_spot'
    valid=pairs.status.eq('candidate_pair_only')
    # Quote-price change is an educational diagnostic, not a fully cash-funded investment return.
    pairs['diagnostic_price_change_per_unit']=np.where(valid,pairs.exit_mid-pairs.entry_mid-pairs.entry_delta*(pairs.exit_spot-pairs.entry_spot),np.nan)
    pairs['diagnostic_over_underlying']=pairs.diagnostic_price_change_per_unit/pairs.entry_spot
    pairs['option_spread_cost_per_unit']=np.where(valid,(pairs.entry_ask-pairs.entry_mid)+(pairs.exit_mid-pairs.exit_bid),np.nan)
    a['friday_rows_before_entry_filter']=len(long[long.date.dt.dayofweek.eq(4) & (long.date<pd.Timestamp('2023-03-01'))])
    a['eligible_entry_rows']=len(pairs)
    a['candidate_pair_status_counts']=pairs.status.value_counts().to_dict()
    a['exit_zero_volume_candidate_pairs']=int((valid & pairs.exit_volume.eq(0)).sum())
    a['entry_dates']=sorted(str(x.date()) for x in pairs.entry_date.drop_duplicates())
    a['condition']='Friday, DTE 8-360, expiry strictly after exit, bid>0, ask>=bid, volume>0, valid delta; diagnostic not investable'
    columns=['symbol','option_type','entry_date','exit_date','expiry','strike','dte','entry_delta','entry_iv',
       'entry_bid','entry_ask','entry_mid','entry_volume','entry_spot','exit_bid','exit_ask','exit_mid','exit_volume','exit_spot',
       'status','diagnostic_price_change_per_unit','diagnostic_over_underlying','option_spread_cost_per_unit','entry_source','exit_source']
    pairs[columns].to_csv(OUTPUT/f'{symbol}_周度候选配对_非正式收益.csv',index=False,encoding='utf-8-sig')
    pairs.loc[valid,columns].head(10).to_csv(OUTPUT/f'{symbol}_逐笔核验样例.csv',index=False,encoding='utf-8-sig')
    pair_counts=pairs.groupby(['entry_date','option_type','status']).size().rename('rows').reset_index()
    pair_counts.to_csv(OUTPUT/f'{symbol}_每周配对情况.csv',index=False,encoding='utf-8-sig')
    return a

if __name__=='__main__':
    reports=[audit_symbol(s) for s in ['SPX','AAPL','NVDA','TSLA']]
    (OUTPUT/'质量与配对摘要.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
    for r in reports:
        print(r['symbol'],'raw',r['raw_wide_rows'],'duplicates',r['duplicate_candidate_key_rows'],
              'entry',r['eligible_entry_rows'],'status',r['candidate_pair_status_counts'])
