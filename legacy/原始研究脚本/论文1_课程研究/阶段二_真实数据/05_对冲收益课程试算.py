"""HistoricalData.net V5, restricted educational evaluation; retains failure states.

Per-option point accounting, not executable results; see output method note.
"""
from pathlib import Path
from datetime import timedelta
import zipfile,json,hashlib,io,re
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
SOURCE=PROJECT/'数据'/'HistoricalData_公开样本'/'options_sample_2022H2_v5.zip'
KO=PROJECT/'数据'/'辅助数据'
OTHER=ROOT.parent/'公开数据核验'/'原始文件'/'辅助数据'
OUT=ROOT/'2022H2_课程试算'
COLS=['contract','underlying','expiration','type','strike','quote_date','bid','ask',
      'volume','delta','underlying_close','settlement_time']

def load_daily(z,path,hashes):
    content=z.read(path)
    if hashlib.sha256(content).hexdigest()!=hashes[Path(path).name]:raise ValueError('manifest mismatch')
    d=pd.read_csv(io.BytesIO(content),usecols=COLS,low_memory=False,dtype={'contract':'string','type':'string'})
    d['root']=d.contract.str.extract(r'^([A-Z]+)',expand=False)
    d=d[d.root.isin(['SPX','SPXW','TSLA','KO'])].copy()
    for col in ['expiration','quote_date']:d[col]=pd.to_datetime(d[col],errors='coerce')
    for col in ['bid','ask','volume','delta','underlying_close','strike']:d[col]=pd.to_numeric(d[col],errors='coerce')
    if d.contract.isna().any() or d.duplicated('contract').any():raise ValueError(f'duplicate/missing ID {path}')
    if not d.quote_date.eq(pd.Timestamp(Path(path).name[:10])).all():raise ValueError(f'date mismatch {path}')
    return d.set_index('contract',drop=False)

def load_csv(path,daycol):
    d=pd.read_csv(path,parse_dates=[daycol])
    if d[daycol].duplicated().any():raise ValueError(f'duplicate day: {path}')
    return d

def main():
    OUT.mkdir(exist_ok=True)
    ko=load_csv(KO/'标的历史行情'/'KO_yfinance_20151201_20240131.csv','Date')
    spy=load_csv(OTHER/'标的历史行情'/'SPY_yfinance_20151201_20240131.csv','Date')
    ko_div=load_csv(KO/'分红记录'/'KO_Dividends.csv','Date')
    spy_div=load_csv(OTHER/'分红记录'/'SPY_Dividends.csv','Date')
    rates=load_csv(OTHER/'无风险利率'/'DGS1MO_FRED原始.csv','observation_date')
    rates['DGS1MO']=pd.to_numeric(rates.DGS1MO,errors='coerce')
    rates=rates.dropna(subset=['DGS1MO']).sort_values('observation_date')
    kd=ko_div[(ko_div.Date>='2022-07-01')&(ko_div.Date<='2022-12-30')]
    if len(kd)!=2 or not (kd.Dividends.round(2)==.44).all():
        raise ValueError('unexpected KO dividend, review')
    timeline=pd.read_csv(ROOT/'2022H2_受限样本评估'/'2022H2_候选时间划分与事件.csv',parse_dates=['entry_date','exit_date'])
    days={}
    with zipfile.ZipFile(SOURCE) as z:
        manifest=json.loads(z.read('day_by_date/manifest.json'))
        hashes={x['name']:x['sha256'] for x in manifest['files']}
        for date in sorted(set(timeline.entry_date)|set(timeline.exit_date)):
            day=date.strftime('%Y-%m-%d'); name=f'day_by_date/{day}_options.csv'
            days[date]=load_daily(z,name,hashes)

    allrows=[]
    for _,week in timeline.iterrows():
        day,end=week.entry_date,week.exit_date
        today=days[day]; future=days[end]
        yest=spy.loc[spy.Date.eq(day),'Close']; ynext=spy.loc[spy.Date.eq(end),'Close']
        spy_entry=float(yest.iloc[0]) if len(yest)==1 else np.nan
        spy_exit=float(ynext.iloc[0]) if len(ynext)==1 else np.nan
        dividend_ko=float(ko_div.loc[(ko_div.Date>day)&(ko_div.Date<=end),'Dividends'].sum())
        dividend_spy=float(spy_div.loc[(spy_div.Date>day)&(spy_div.Date<=end),'Dividends'].sum())
        available=rates[rates.observation_date<=day-pd.Timedelta(days=7)].tail(1)
        if available.empty:raise ValueError(f'no lagged rate {day}')
        rate=float(available.DGS1MO.iloc[0])/100
        rate_date=available.observation_date.iloc[0]
        for market,roots in [('index',['SPX','SPXW']),('equity',['TSLA','KO'])]:
            t=today[today.root.isin(roots)].copy()
            t=t[t.type.isin(['call','put'])] if market=='index' else t[t.type.eq('call')]
            maturity=(t.expiration-t.quote_date).dt.days
            delta_ok=((t.type=='call')&t.delta.between(0,1))|((t.type=='put')&t.delta.between(-1,0))
            entry=(maturity.between(8,360)&t.expiration.gt(end)&t.bid.gt(0)&t.ask.ge(t.bid)&
                   t.volume.gt(0)&delta_ok&t.underlying_close.gt(0))
            t=t[entry].copy()
            x=future.reindex(t.index)
            mismatch=(t.expiration.ne(x.expiration)|t.strike.ne(x.strike)|t.type.ne(x.type)|t.root.ne(x.root)|
                      t.settlement_time.fillna('').ne(x.settlement_time.fillna('')))
            status=pd.Series('ok_provisional',index=t.index,dtype='string')
            found=x.contract.notna()
            status.loc[~found]='missing_exit_contract'
            status.loc[found&mismatch]='identity_attributes_mismatch'
            invalid=x.bid.isna()|x.ask.isna()|x.bid.lt(0)|x.ask.le(0)|x.ask.lt(x.bid)|x.underlying_close.isna()|x.underlying_close.le(0)
            status.loc[found&~mismatch&invalid]='invalid_exit_quote_or_spot'
            exit_state=status.copy()
            if bool(week.early_close_affected):status[:]='excluded_early_close'
            if bool(week.tsla_split_crossing):status.loc[t.root.eq('TSLA')]='excluded_tsla_split'
            no_spy=not(np.isfinite(spy_entry) and spy_entry>0 and np.isfinite(spy_exit) and spy_exit>0)
            if no_spy and market=='index':status.loc[status.eq('ok_provisional')]='missing_spy_price'
            entry_mid=(t.bid+t.ask)/2
            exit_mid=(x.bid+x.ask)/2
            entry_spot=t.underlying_close; exit_spot=x.underlying_close
            ratio=np.where(market=='index',entry_spot/spy_entry,1.0)
            hedge_units=t.delta*ratio
            hedge_start=np.where(market=='index',spy_entry,entry_spot)
            hedge_end=np.where(market=='index',spy_exit,exit_spot)
            div=np.where(market=='index',dividend_spy,np.where(t.root.eq('KO'),dividend_ko,0.0))
            option_pnl=exit_mid-entry_mid
            hedge_pnl=-hedge_units*(hedge_end-hedge_start+div)
            gross=option_pnl+hedge_pnl
            option_spread=(t.ask-entry_mid)+(exit_mid-x.bid)
            initial_cash=hedge_units*hedge_start-entry_mid
            financing=initial_cash*rate*((end-day).days/365)
            usable=status.eq('ok_provisional')
            out=pd.DataFrame({'entry_date':day,'exit_date':end,'split':week.tentative_split,'market':market,
              'root':t.root,'option_type':t.type,'contract':t.contract,'expiration':t.expiration,'strike':t.strike,
              'settlement_time':t.settlement_time,'maturity_days':maturity.loc[t.index],
              'entry_delta':t.delta,'entry_bid':t.bid,'entry_ask':t.ask,'entry_mid':entry_mid,'entry_volume':t.volume,
              'entry_underlying':entry_spot,'exit_bid':x.bid,'exit_ask':x.ask,'exit_mid':exit_mid,
              'exit_volume':x.volume,'exit_underlying':exit_spot,'hedge_asset':np.where(market=='index','SPY',t.root),
              'hedge_units_per_option_unit':hedge_units,'hedge_entry_price':hedge_start,'hedge_exit_price':hedge_end,
              'dividend_per_hedge_unit':div,'option_pnl_per_unit':option_pnl.where(usable),
              'hedge_pnl_per_unit':pd.Series(hedge_pnl,index=t.index).where(usable),
              'gross_pnl_per_unit':pd.Series(gross,index=t.index).where(usable),
              'gross_return_spot_notional':pd.Series(gross/entry_spot,index=t.index).where(usable),
              'option_spread_per_unit':option_spread.where(usable),
              'option_spread_scenario_return':pd.Series((gross-option_spread)/entry_spot,index=t.index).where(usable),
              'cash_initial_per_unit':pd.Series(initial_cash,index=t.index).where(usable),
              'lagged_rate_observation_date':rate_date,'lagged_rate_decimal':rate,
              'finance_sensitivity_per_unit':pd.Series(financing,index=t.index).where(usable),
              'return_plus_financing_sensitivity':pd.Series((gross+financing)/entry_spot,index=t.index).where(usable),
              'exit_state_before_event_exclusions':exit_state,
              'early_close_affected':bool(week.early_close_affected),
              'tsla_split_crossing':bool(week.tsla_split_crossing)&t.root.eq('TSLA'),
              'status':status})
            allrows.append(out.reset_index(drop=True))
    result=pd.concat(allrows,ignore_index=True)
    result.to_csv(OUT/'受限样本_逐笔对冲试算_非交易结论.csv',index=False,encoding='utf-8-sig')
    for root in ['SPX','SPXW','TSLA','KO']:
        sample=result[result.root.eq(root)&result.status.eq('ok_provisional')].head(5)
        sample.to_csv(OUT/f'{root}_逐笔核验样例.csv',index=False,encoding='utf-8-sig')
    groups=result.groupby(['root','split','status'],dropna=False).size().rename('rows').reset_index()
    groups.to_csv(OUT/'逐市场时间状态统计.csv',index=False,encoding='utf-8-sig')
    # Cross-source closing-price comparison: descriptive only, TSLA before split has different share basis.
    cmp=result[result.root.eq('KO')][['entry_date','entry_underlying']].drop_duplicates().merge(
        ko[['Date','Close']],left_on='entry_date',right_on='Date',how='left',validate='many_to_one')
    cmp['relative_difference']=(cmp.entry_underlying-cmp.Close)/cmp.Close
    cmp.to_csv(OUT/'KO_标的价格跨来源对照.csv',index=False,encoding='utf-8-sig')
    summary={'data_label':'restricted educational evaluation, not executable PnL',
      'rows':len(result),'status_counts':result.status.value_counts().to_dict(),
      'by_market_root':result.groupby(['root','status']).size().rename('rows').reset_index().to_dict('records'),
      'ko_dividend_2022_h2':ko_div[(ko_div.Date>='2022-07-01')&(ko_div.Date<='2022-12-30')].assign(Date=lambda d:d.Date.dt.strftime('%Y-%m-%d')).to_dict('records'),
      'KO_price_max_abs_relative_difference':float(cmp.relative_difference.abs().max()),
      'assumptions':['1 option quote unit; 100 multiplier cancels in ratio, standard deliverable assumed',
       'index SPY hedge ratio delta*SPX/SPY, fixed shares, Yahoo close, ex-date dividends',
       'option mid/underlying closes potentially asynchronous; no borrow, hedge spread, commission, margin or market impact',
       'DGS1MO from 7+ calendar days earlier only for sensitivity; release/vintage not verified',
       'short-sample results are exploratory, no statement of real tradability or universe-wide inference']}
    (OUT/'运行摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
