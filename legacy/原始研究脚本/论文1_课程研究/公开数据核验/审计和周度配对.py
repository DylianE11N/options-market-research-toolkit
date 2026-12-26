"""审计 GitHub 镜像的 SPY 2012 真实报价，并制作仅用于核验的周度配对。

ETF 期权不是指数期权或个股期权；输出不能用于联合市场的实证结论。
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "依赖"))
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "原始文件"
OUT = ROOT / "核验输出"


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    optfile = RAW / 'SPY_options_2012.parquet'
    spotfile = RAW / 'SPY_underlying.parquet'
    d = pd.read_parquet(optfile)
    s = pd.read_parquet(spotfile)
    d['date'] = pd.to_datetime(d['date'], errors='coerce')
    d['expiration'] = pd.to_datetime(d['expiration'], errors='coerce')
    s['date'] = pd.to_datetime(s['date'], errors='coerce')
    duplicates = int(d.duplicated(['date','contract_id'], keep=False).sum())
    spot_duplicates = int(s.duplicated(['date','symbol'], keep=False).sum())
    basic = {
        'source_type': 'REAL_THIRD_PARTY_RESEARCH_SAMPLE',
        'source': 'https://github.com/anahatsingh-ui/options-dataset-hist',
        'file_sha256': {optfile.name: sha256(optfile), spotfile.name: sha256(spotfile)},
        'rows':len(d), 'days':int(d.date.nunique()),
        'date_min':str(d.date.min().date()), 'date_max':str(d.date.max().date()),
        'symbols':d.symbol.value_counts().to_dict(), 'types':d.type.value_counts().to_dict(),
        'missing_by_column':d.isna().sum().astype(int).to_dict(),
        'duplicate_date_contract_rows':duplicates, 'duplicate_spot_date_symbol_rows':spot_duplicates,
        'negative_bid':int((d.bid < 0).sum()), 'zero_bid':int((d.bid == 0).sum()),
        'negative_ask':int((d.ask < 0).sum()), 'zero_ask':int((d.ask == 0).sum()),
        'crossed_ask_lt_bid':int((d.ask < d.bid).sum()), 'equal_bid_ask':int((d.ask == d.bid).sum()),
        'zero_volume':int((d.volume == 0).sum()),
        'negative_volume':int((d.volume < 0).sum()),
        'expiration_before_date':int((d.expiration < d.date).sum()),
        'call_delta_outside_0_1':int(((d.type=='call') & ~d.delta.between(0,1)).sum()),
        'put_delta_outside_minus1_0':int(((d.type=='put') & ~d.delta.between(-1,0)).sum()),
        'iv_nonpositive':int((d.implied_volatility <= 0).sum()),
        'null_iv':int(d.implied_volatility.isna().sum()),
    }
    if duplicates or spot_duplicates:
        raise ValueError('duplicate keys: stop rather than resolve using unknown policy')

    reference=d.merge(s[s.symbol=='SPY'][['date','close']],on='date',how='left',validate='many_to_one')
    intrinsic=np.where(reference.type.eq('call'), np.maximum(reference.close-reference.strike,0),
                       np.maximum(reference.strike-reference.close,0))
    basic['missing_underlying_close_for_rows']=int(reference.close.isna().sum())
    basic['itm_flag_counts']=reference.in_the_money.value_counts(dropna=False).to_dict()
    basic['itm_flag_disagrees_with_daily_close']=int((reference.in_the_money.astype(bool) != (intrinsic>0)).sum())
    basic['ask_below_daily_close_intrinsic_by_over_1_cent']=int((reference.ask+0.01<intrinsic).sum())
    basic['intrinsic_caveat']='仅为日收盘价格对照，报价与标的时点可能不一致，不直接判定套利或数据错误'

    # 不依赖退出日字段选入场；真实不完整情况保留在配对状态中。
    d['maturity_days']=(d.expiration-d.date).dt.days
    d['mid']=(d.bid+d.ask)/2
    d['entry_friday']=(d.date.dt.dayofweek==4)
    entry = d[d.entry_friday].copy()
    entry['eligible']=(entry.maturity_days.between(8,360) & entry.bid.gt(0) &
        entry.ask.ge(entry.bid) & entry.delta.between(-1,1) & entry.volume.gt(0))
    e=entry[entry.eligible].copy()
    e['exit_date']=e.date+pd.Timedelta(days=7)
    e=e.rename(columns={'date':'entry_date','bid':'entry_bid','ask':'entry_ask','mid':'entry_mid','delta':'entry_delta'})
    q=d[['date','contract_id','bid','ask','mid','volume']].rename(columns={
        'date':'exit_date','bid':'exit_bid','ask':'exit_ask','mid':'exit_mid','volume':'exit_volume'})
    pairs=e.merge(q,on=['contract_id','exit_date'],how='left',validate='one_to_one',indicator=True)
    underlying=s[s.symbol=='SPY'][['date','close','dividend_amount','split_coefficient']].copy()
    entry_under=underlying[['date','close']].rename(columns={'date':'entry_date','close':'spot_entry'})
    exit_under=underlying[['date','close']].rename(columns={'date':'exit_date','close':'spot_exit'})
    pairs=pairs.merge(entry_under,on='entry_date',how='left',validate='many_to_one')
    pairs=pairs.merge(exit_under,on='exit_date',how='left',validate='many_to_one')
    pairs['dividend'] = 0.0
    pairs['split_in_interval'] = False
    for day, g in pairs.groupby('entry_date').groups.items():
        events=underlying[(underlying.date > day) & (underlying.date <= day+pd.Timedelta(days=7))]
        pairs.loc[g,'dividend']=events.dividend_amount.sum()
        pairs.loc[g,'split_in_interval']=(events.split_coefficient.ne(1) & events.split_coefficient.notna()).any()
    pairs['status']='matched_valid'
    pairs.loc[pairs._merge.eq('left_only'),'status']='exit_quote_missing'
    bad_exit=pairs.exit_bid.isna() | pairs.exit_ask.isna() | pairs.exit_bid.lt(0) | pairs.exit_ask.lt(pairs.exit_bid)
    pairs.loc[pairs._merge.eq('both') & bad_exit,'status']='exit_quote_invalid'
    missing_spot=pairs.spot_entry.isna() | pairs.spot_exit.isna() | pairs.spot_entry.le(0) | pairs.spot_exit.le(0)
    pairs.loc[(pairs.status=='matched_valid') & missing_spot,'status']='underlying_missing'
    pairs.loc[(pairs.status=='matched_valid') & pairs.split_in_interval,'status']='split_needs_review'
    valid=pairs.status.eq('matched_valid')
    # delta 对冲的标的盈亏包括空头分红；忽略融资、提前行权和标的执行成本。
    pairs['pnl_per_share']=np.where(valid,(pairs.exit_mid-pairs.entry_mid) - pairs.entry_delta*(pairs.spot_exit-pairs.spot_entry+pairs.dividend),np.nan)
    pairs['return_spot_notional']=pairs.pnl_per_share/pairs.spot_entry
    pairs['option_half_spread_cost']=np.where(valid,(pairs.entry_ask-pairs.entry_mid)+(pairs.exit_mid-pairs.exit_bid),np.nan)
    pairs['return_option_spread_only']=(pairs.pnl_per_share-pairs.option_half_spread_cost)/pairs.spot_entry
    # 针对完整单年样本，只能核验周五；未提供2013年退出报价和节假日前一天规则。
    basic['friday_rows']=len(entry)
    basic['eligible_entry_rows']=len(e)
    basic['pair_status']=pairs.status.value_counts().to_dict()
    basic['eligible_entry_weeks']=int(e.entry_date.nunique())
    basic['weeks_with_any_valid_exit']=int(pairs.loc[valid,'entry_date'].nunique())
    basic['friday_entry_filter']='DTE 8..360, bid>0, ask>=bid, volume>0, delta in [-1,1]; entry information only'
    basic['exit_same_contract_matched'] = int(pairs._merge.eq('both').sum())
    basic['exit_zero_volume_among_valid']=int((valid & pairs.exit_volume.eq(0)).sum())
    basic['disclaimer']='SPY ETF options only, exploratory quality check; one calendar-year file; not index/equity joint study'
    cols=['entry_date','exit_date','contract_id','type','expiration','strike','maturity_days','entry_delta',
          'entry_bid','entry_ask','entry_mid','exit_bid','exit_ask','exit_mid','volume','exit_volume',
          'spot_entry','spot_exit','dividend','status','pnl_per_share','return_spot_notional','option_half_spread_cost','return_option_spread_only']
    pairs[cols].to_csv(OUT/'REAL_SPY2012_周度配对_核验用.csv',index=False,encoding='utf-8-sig')
    pairs.loc[valid,cols].head(20).to_csv(OUT/'REAL_SPY2012_20条人工检查.csv',index=False,encoding='utf-8-sig')
    byweek=pairs.groupby('entry_date').agg(entry_count=('status','size'),matched_valid=('status',lambda x:int((x=='matched_valid').sum())),unresolved=('status',lambda x:int((x!='matched_valid').sum())))
    byweek.to_csv(OUT/'REAL_SPY2012_每周覆盖.csv',encoding='utf-8-sig')
    (OUT/'REAL_SPY2012_质量审计.json').write_text(json.dumps(basic,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(basic,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
