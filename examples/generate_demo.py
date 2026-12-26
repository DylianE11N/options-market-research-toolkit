"""Generate deterministic artificial data; never use as real market evidence."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'synthetic_data';OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(20261226)

def factor():
    dates=pd.date_range('2020-01-03',periods=30,freq='7D');rows=[]
    for i,date in enumerate(dates):
        split='train' if i<16 else ('validation' if 17<=i<22 else ('test' if 23<=i<28 else 'embargo'))
        if split=='embargo':continue
        common=rng.normal(0,.002);a=rng.normal(0,.001);b=rng.normal(0,.001)
        for market,roots in [('index',['IDX_A','IDX_B']),('equity',['EQ_A','EQ_B'])]:
            for root in roots:
                for j in range(24):
                    delta=-.9+1.8*j/23 if market=='index' else .05+.9*j/23
                    maturity=15+(j*37+i*11)%300
                    value=common+(a if market=='index' else b)*delta+rng.normal(0,.0005)*maturity/365+rng.normal(0,.0001)
                    rows.append(dict(entry_date=date.date(),exit_date=(date+pd.Timedelta(days=7)).date(),split=split,market=market,root=root,contract_id=f'{root}_{j}',entry_delta=delta,maturity_days=maturity,return_value=value,status='ok_provisional'))
    df=pd.DataFrame(rows);df.to_csv(OUT/'factor_contract_returns.csv',index=False,encoding='utf-8-sig')
    paired=df.drop(columns=['status','return_value']).copy();paired['entry_bid']=9.9;paired['entry_ask']=10.1
    paired['exit_bid']=9.9+df.return_value*100;paired['exit_ask']=10.1+df.return_value*100
    paired['entry_underlying']=100.;paired['hedge_entry_price']=np.where(paired.market.eq('index'),10.,100.)
    paired['hedge_exit_price']=paired.hedge_entry_price;paired['dividend_per_hedge_unit']=0.
    paired.to_csv(OUT/'paired_quote_example.csv',index=False,encoding='utf-8-sig')

def event():
    calendar=pd.bdate_range('2021-01-01','2021-05-31');dates=calendar[25:145:10];rows=[];events=[]
    for i,day in enumerate(dates):
        shock=float(rng.normal());events.append(dict(date=day.date(),shock=shock))
        previous=calendar[calendar.get_loc(day)-1];expiry=day+pd.Timedelta(days=60)
        for symbol,spot in [('MOCK1',100.),('MOCK2',150.)]:
            for cp in ['C','P']:
                for j in range(12):
                    strike=spot*(.94+j*.01);contract=f'{symbol}_{i}_{cp}_{j}'
                    for date in [previous,day]:
                        spread=.15+(max(-.08,.012*shock+rng.normal(0,.008)) if date==day else 0.)
                        mid=3.0+.03*j;rows.append(dict(date=date.date(),symbol=symbol,contract_id=contract,expiry=expiry.date(),strike=strike,option_type=cp,bid=mid-spread/2,ask=mid+spread/2,underlying_price=spot))
    pd.DataFrame(rows).to_csv(OUT/'event_options.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(events).to_csv(OUT/'events.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'date':calendar.date}).to_csv(OUT/'calendar.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(columns=['date','symbol','action']).to_csv(OUT/'actions.csv',index=False,encoding='utf-8-sig')

if __name__=='__main__':factor();event();print('Generated ARTIFICIAL data in',OUT)
