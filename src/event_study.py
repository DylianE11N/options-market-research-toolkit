"""Exploratory event-window option quote changes with configurable CSV inputs.

Comparisons are descriptive associations, not automatically causal estimates.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm

def read(path,needed,datecols):
    x=pd.read_csv(path,parse_dates=datecols)
    missing=set(needed)-set(x.columns)
    if missing:raise ValueError(f'{path}: missing columns {sorted(missing)}')
    return x

def run(options_path,events_path,calendar_path,actions_path,output_path,min_contracts=20,min_per_type=5,min_coverage=.9,min_symbols=1,minimum_premium=.5):
    need=['date','symbol','contract_id','expiry','strike','option_type','bid','ask','underlying_price']
    q=read(options_path,need,['date','expiry']);events=read(events_path,['date','shock'],['date']);cal=read(calendar_path,['date'],['date']);actions=read(actions_path,['date','symbol','action'],['date'])
    if q[need].isna().any().any() or events[['date','shock']].isna().any().any():raise ValueError('Missing required quote/event values')
    if actions[['date','symbol','action']].isna().any().any():raise ValueError('Action records must specify date, symbol and action')
    if q.duplicated(['date','symbol','contract_id']).any():raise ValueError('Duplicate contract on a date')
    if events.date.duplicated().any():raise ValueError('Duplicate event date')
    if cal.date.duplicated().any():raise ValueError('Duplicate trading-calendar date')
    if not set(q.option_type.unique()).issubset({'C','P'}):raise ValueError('option_type must use C or P')
    for name in ['strike','bid','ask','underlying_price']:q[name]=pd.to_numeric(q[name],errors='raise')
    events['shock']=pd.to_numeric(events.shock,errors='raise')
    if not np.isfinite(q[['strike','bid','ask','underlying_price']].to_numpy()).all() or not np.isfinite(events.shock).all():raise ValueError('Nonfinite values')
    if not (0<=min_coverage<=1) or min_contracts<1 or min_per_type<1 or min_symbols<1 or minimum_premium<0:raise ValueError('Invalid thresholds')
    if not set(actions.action.dropna()).issubset({'split','deliverable_change'}):raise ValueError('Only split/deliverable_change are supported actions')
    dates=pd.DatetimeIndex(sorted(cal.date));q['mid']=(q.bid+q.ask)/2;q['valid']=(q.bid>0)&(q.ask>=q.bid)&(q.underlying_price>0)
    symbols=sorted(q.symbol.unique());records=[]
    for event in events.itertuples(index=False):
        if event.date not in dates:raise ValueError(f'Event {event.date} is not in supplied calendar')
        ix=dates.get_loc(event.date)
        if ix<1:raise ValueError(f'No previous trading day for {event.date}')
        pre=dates[ix-1];post=dates[ix]
        for symbol in symbols:
            base=q[(q.symbol==symbol)&(q.date==pre)].copy();after=q[(q.symbol==symbol)&(q.date==post)].copy()
            crossing=((actions.symbol==symbol)&(actions.date>pre)&(actions.date<=post)).any()
            base['dte']=(base.expiry-base.date).dt.days;base['moneyness']=base.strike/base.underlying_price
            base=base[base.valid&base.dte.between(30,90)&base.moneyness.between(.9,1.1)&(base.mid>=minimum_premium)&(base.expiry>post)]
            if base.empty:
                records.append(dict(event_date=event.date,symbol=symbol,pre_date=pre,post_date=post,shock=event.shock,candidates=0,matched=0,coverage=np.nan,eligible=False,excluded_action=crossing,dq_bp=np.nan));continue
            n=len(base);counts=base.option_type.value_counts()
            p=base.merge(after[['contract_id','expiry','strike','option_type','bid','ask','valid']],on='contract_id',how='left',suffixes=('_pre','_post'),validate='one_to_one')
            good=(p.valid_post.fillna(False).astype(bool)&p.expiry_pre.eq(p.expiry_post)&p.strike_pre.eq(p.strike_post)&p.option_type_pre.eq(p.option_type_post))
            paired=p[good].copy();pc=paired.option_type_pre.value_counts();coverage=len(paired)/n
            eligible=bool(n>=min_contracts and min(counts.get('C',0),counts.get('P',0))>=min_per_type and min(pc.get('C',0),pc.get('P',0))>=min_per_type and coverage>=min_coverage and not crossing)
            if eligible:
                change=10000*((paired.ask_post-paired.bid_post)-(paired.ask_pre-paired.bid_pre))/paired.underlying_price
                dq=float(change.groupby(paired.option_type_pre).mean().mean())
            else:dq=np.nan
            records.append(dict(event_date=event.date,symbol=symbol,pre_date=pre,post_date=post,shock=event.shock,candidates=n,matched=len(paired),coverage=coverage,eligible=eligible,excluded_action=crossing,dq_bp=dq))
    result=pd.DataFrame(records);out=Path(output_path);out.mkdir(parents=True,exist_ok=True);result.to_csv(out/'event_symbol_audit.csv',index=False,encoding='utf-8-sig')
    used=result[result.eligible].copy();group=used.groupby('event_date');agg=group.agg(dq_bp=('dq_bp','mean'),shock=('shock','first'),symbols=('symbol','nunique')).reset_index();agg=agg[agg.symbols>=min_symbols].copy()
    agg.to_csv(out/'event_level.csv',index=False,encoding='utf-8-sig')
    if len(agg)<8 or agg.shock.std(ddof=1)==0:raise ValueError('Need at least 8 eligible events with variable shocks for descriptive regression; audit files were saved')
    agg['shock_z']=(agg.shock-agg.shock.mean())/agg.shock.std(ddof=1)
    model=sm.OLS(agg.dq_bp,sm.add_constant(agg[['shock_z']])).fit(cov_type='HC3',use_t=True);ci=model.conf_int().loc['shock_z']
    pd.DataFrame([dict(n_events=len(agg),coefficient=float(model.params.shock_z),se_hc3=float(model.bse.shock_z),p_value=float(model.pvalues.shock_z),ci_low=float(ci.iloc[0]),ci_high=float(ci.iloc[1]),r2=float(model.rsquared),shock_standardization='full eligible event sample; descriptive only')]).to_csv(out/'association_hc3.csv',index=False,encoding='utf-8-sig')
    return agg

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for x in ['options','events','calendar','actions','output']:p.add_argument('--'+x,required=True)
    p.add_argument('--min-contracts',type=int,default=20);p.add_argument('--min-per-type',type=int,default=5);p.add_argument('--min-coverage',type=float,default=.9);p.add_argument('--min-symbols',type=int,default=1);p.add_argument('--minimum-premium',type=float,default=.5)
    a=p.parse_args();print(run(a.options,a.events,a.calendar,a.actions,a.output,a.min_contracts,a.min_per_type,a.min_coverage,a.min_symbols,a.minimum_premium).to_string(index=False))
