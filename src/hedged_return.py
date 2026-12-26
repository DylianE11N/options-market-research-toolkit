"""Calculate educational fixed-entry-delta returns from already paired quotes."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

REQUIRED={'entry_date','exit_date','split','market','root','contract_id','entry_delta','maturity_days','entry_bid','entry_ask','exit_bid','exit_ask','entry_underlying','hedge_entry_price','hedge_exit_price','dividend_per_hedge_unit'}

def run(input_path,output_path):
    d=pd.read_csv(input_path,parse_dates=['entry_date','exit_date']);missing=REQUIRED-set(d.columns)
    if missing:raise ValueError(f'Missing columns: {sorted(missing)}')
    if d.empty or d[list(REQUIRED)].isna().any().any():raise ValueError('Empty or missing required values; do not impute absent exits')
    if not set(d.market).issubset({'index','equity'}):raise ValueError('market must be index or equity')
    if d.duplicated(['entry_date','market','root','contract_id']).any():raise ValueError('Duplicate contract observation')
    if (d.exit_date<=d.entry_date).any():raise ValueError('Exit must follow entry')
    numeric=['entry_delta','maturity_days','entry_bid','entry_ask','exit_bid','exit_ask','entry_underlying','hedge_entry_price','hedge_exit_price','dividend_per_hedge_unit']
    for c in numeric:d[c]=pd.to_numeric(d[c],errors='raise')
    if not np.isfinite(d[numeric].to_numpy()).all():raise ValueError('Nonfinite data')
    if ((d.entry_bid<=0)|(d.entry_ask<d.entry_bid)|(d.exit_bid<0)|(d.exit_ask<=0)|(d.exit_ask<d.exit_bid)|(d.entry_underlying<=0)|(d.hedge_entry_price<=0)|(d.hedge_exit_price<=0)).any():raise ValueError('Invalid price or crossed quote')
    if ((d.maturity_days<=(d.exit_date-d.entry_date).dt.days)).any():raise ValueError('Contract must expire after exit; validate settlement and early exercise separately')
    entry_mid=(d.entry_bid+d.entry_ask)/2;exit_mid=(d.exit_bid+d.exit_ask)/2
    ratio=np.where(d.market.eq('index'),d.entry_underlying/d.hedge_entry_price,1.)
    hedge_units=d.entry_delta*ratio
    gross=(exit_mid-entry_mid)-hedge_units*(d.hedge_exit_price-d.hedge_entry_price+d.dividend_per_hedge_unit)
    d['hedge_units_per_quote_unit']=hedge_units;d['gross_pnl_per_quote_unit']=gross;d['return_value']=gross/d.entry_underlying
    d['option_spread_scenario_return']=(gross-((d.entry_ask-entry_mid)+(exit_mid-d.exit_bid)))/d.entry_underlying
    d['status']='ok_provisional';p=Path(output_path);p.parent.mkdir(parents=True,exist_ok=True);d.to_csv(p,index=False,encoding='utf-8-sig')
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args();print('Rows:',len(run(a.input,a.output)))
