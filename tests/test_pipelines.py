import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
factor=module('factor',ROOT/'src/factor_model.py');event=module('event',ROOT/'src/event_study.py')
hedge=module('hedge',ROOT/'src/hedged_return.py')
demo=ROOT/'examples/synthetic_data'

class PipelineTests(unittest.TestCase):
    def test_hedge_manual_equity_and_index(self):
        row=dict(entry_date='2021-01-01',exit_date='2021-01-08',split='train',market='equity',root='X',contract_id='x',entry_delta=.5,maturity_days=30,entry_bid=9,entry_ask=11,exit_bid=10,exit_ask=12,entry_underlying=100,hedge_entry_price=100,hedge_exit_price=102,dividend_per_hedge_unit=1)
        other=dict(row,market='index',root='Y',contract_id='y',entry_underlying=1000,hedge_entry_price=100,hedge_exit_price=102)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'in.csv';pd.DataFrame([row,other]).to_csv(p,index=False);d=hedge.run(p,Path(tmp)/'out.csv')
            self.assertAlmostEqual(d.return_value.iloc[0],(1-.5*3)/100)
            self.assertAlmostEqual(d.return_value.iloc[1],(1-5*3)/1000)
    def test_factor_test_returns_do_not_change_trained_loadings(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);d=pd.read_csv(demo/'factor_contract_returns.csv');changed=d.copy();changed.loc[changed.split.eq('test'),'return_value']*=5
            changed.to_csv(tmp/'changed.csv',index=False)
            factor.run(demo/'factor_contract_returns.csv',tmp/'a',2);factor.run(tmp/'changed.csv',tmp/'b',2)
            a=pd.read_csv(tmp/'a/loadings.csv');b=pd.read_csv(tmp/'b/loadings.csv')
            self.assertTrue(np.allclose(a.loading,b.loading))
    def test_factor_rejects_overlapping_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pd.read_csv(demo/'factor_contract_returns.csv');d.loc[d.split.eq('validation'),'entry_date']='2020-03-01';p=Path(tmp)/'bad.csv';d.to_csv(p,index=False)
            with self.assertRaises(ValueError):factor.run(p,Path(tmp)/'out',2)
    def test_event_audit_and_one_manual_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            event.run(demo/'event_options.csv',demo/'events.csv',demo/'calendar.csv',demo/'actions.csv',tmp,min_symbols=2)
            audit=pd.read_csv(Path(tmp)/'event_symbol_audit.csv');self.assertTrue(audit.eligible.all());self.assertTrue(np.allclose(audit.coverage,1))
            q=pd.read_csv(demo/'event_options.csv');row=audit.iloc[0];pre=q[(q.symbol==row.symbol)&(q.date==row.pre_date)];post=q[(q.symbol==row.symbol)&(q.date==row.post_date)]
            x=pre.merge(post,on='contract_id',suffixes=('_a','_b'));change=10000*((x.ask_b-x.bid_b)-(x.ask_a-x.bid_a))/x.underlying_price_a
            expected=change.groupby(x.option_type_a).mean().mean();self.assertAlmostEqual(expected,row.dq_bp,places=10)
    def test_event_duplicate_key_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pd.read_csv(demo/'event_options.csv');d=pd.concat([d,d.iloc[[0]]]);p=Path(tmp)/'bad.csv';d.to_csv(p,index=False)
            with self.assertRaises(ValueError):event.run(p,demo/'events.csv',demo/'calendar.csv',demo/'actions.csv',Path(tmp)/'out')

if __name__=='__main__':unittest.main()
