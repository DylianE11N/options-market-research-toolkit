"""Independent invariants for course experiments; raises on any discrepancy."""
from pathlib import Path
import importlib.util,re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'替代实验'/'结果表'
spec=importlib.util.spec_from_file_location('als',ROOT/'06_特征共同因子ALS课程模型.py');als=importlib.util.module_from_spec(spec);spec.loader.exec_module(als)

def main():
    pairs=pd.read_csv(OUT/'真实数据_滞后距离预测逐周.csv',parse_dates=['signal_available','target_entry'])
    assert (pairs.signal_available<pairs.target_entry).all()
    weights=pd.read_csv(OUT/'真实数据_条件代理_最小方差权重.csv')
    assert (weights.weight>=0).all() and np.allclose(weights.groupby(['gamma','universe']).weight.sum(),1)
    assert np.isclose(pd.read_csv(OUT/'真实数据_等权代理方差分解.csv').share.sum(),1)
    sim=pd.read_csv(OUT/'模拟_完整周收益输入.csv');assert len(sim)==156 and sim.split.eq('test').sum()==52
    d=pd.read_csv(als.SRC,parse_dates=['entry_date'],low_memory=False)
    d=d[d.status.eq('ok_provisional') & d.split.isin(['train','validation','test'])].copy()
    items=als.build(d);G,h=als.fit([t for t in items if t['split']=='train'])
    assert np.all(np.diff(h.training_weighted_sse.to_numpy())<=1e-14)
    # Independently compute every contract's residual, not only sufficient statistics.
    rows=[]
    for t in items:
        f=als.fs(t,G)
        for j,market in enumerate(['index','equity']):
            g=d[d.entry_date.eq(t['day']) & d.market.eq(market)]
            z=np.column_stack([np.ones(len(g)),g.entry_delta,g.maturity_days/365]);y=g.gross_return_spot_notional.to_numpy()
            counts=g.root.value_counts();w=g.root.map(lambda r:1/(len(counts)*counts[r])).to_numpy()
            rows.append(dict(split=t['split'],market=market,sse=float(np.sum(w*(y-z@G[3*j:3*j+3]@f)**2)),den=float(np.sum(w*y*y))))
    calc=pd.DataFrame(rows).groupby(['split','market'])[['sse','den']].sum()
    saved=pd.read_csv(OUT/'ALS_合同收益同期重构.csv').set_index(['split','market'])
    assert np.allclose(calc.sse,saved.loc[calc.index,'weighted_sse'],rtol=1e-8,atol=1e-15)
    assert np.allclose(calc.den,saved.loc[calc.index,'zero_baseline_sse'],rtol=1e-8,atol=1e-15)
    docs=list((ROOT/'替代实验').glob('*.md'));missing=[]
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            if not target.startswith('http') and not (doc.parent/target).exists():missing.append((doc.name,target))
    assert not missing,missing
    print('PASS: causal ordering, portfolio weights, decomposition, simulated sample, ALS descent and direct contract-level residuals, local links')

if __name__=='__main__':main()
