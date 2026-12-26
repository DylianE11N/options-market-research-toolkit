"""Exploratory two-market characteristic-managed PCA, using user-supplied returns.

Factor scores use same-period realized returns: reconstruction, not prediction.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

FEATURES=['constant','delta','maturity_years']
REQUIRED={'entry_date','exit_date','split','market','root','entry_delta','maturity_days','return_value'}

def run(input_path,output_path,k=2):
    d=pd.read_csv(input_path,parse_dates=['entry_date','exit_date'])
    missing=REQUIRED-set(d.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    if 'status' in d: d=d[d.status.eq('ok_provisional')].copy()
    d=d[d.split.isin(['train','validation','test'])].copy()
    if d.empty or set(d.market.unique())!={'index','equity'}: raise ValueError('Both index and equity records are required')
    if d[['entry_date','exit_date','split','market','root']].isna().any().any(): raise ValueError('Missing dates or grouping values')
    if (d.exit_date<=d.entry_date).any():raise ValueError('Exit must be later than entry')
    for c in ['entry_delta','maturity_days','return_value']:
        d[c]=pd.to_numeric(d[c],errors='raise')
    if not np.isfinite(d[['entry_delta','maturity_days','return_value']].to_numpy()).all():raise ValueError('Numeric inputs must be finite')
    if (d.maturity_days<=0).any():raise ValueError('Maturity must be positive')
    if 'contract_id' in d and d.duplicated(['entry_date','market','root','contract_id']).any():raise ValueError('Duplicate contract observation')
    ds=d[['entry_date','exit_date','split']].drop_duplicates()
    if (ds.groupby('entry_date').split.nunique()>1).any():raise ValueError('A week cannot belong to multiple splits')
    if (ds.groupby('entry_date').exit_date.nunique()>1).any():raise ValueError('All observations in a week must use the same exit date')
    if set(ds.split.unique())!={'train','validation','test'}:raise ValueError('train, validation and test are required')
    for a,b in [('train','validation'),('validation','test')]:
        if ds.loc[ds.split.eq(a),'exit_date'].max()>=ds.loc[ds.split.eq(b),'entry_date'].min():
            raise ValueError(f'{a} outcomes must end strictly before {b} entries')
    d['constant']=1.;d['delta']=d.entry_delta;d['maturity_years']=d.maturity_days/365
    records=[]
    for (date,split,market),g in d.groupby(['entry_date','split','market'],sort=True):
        counts=g.root.value_counts();w=g.root.map(lambda x:1/(len(counts)*counts[x])).to_numpy(float)
        z=g[FEATURES].to_numpy(float);y=g.return_value.to_numpy(float);a=z*np.sqrt(w[:,None]);b=y*np.sqrt(w)
        rank=int(np.linalg.matrix_rank(a))
        if rank<len(FEATURES):raise ValueError(f'Rank-deficient features for {date} {market}')
        coef=np.linalg.lstsq(a,b,rcond=None)[0]
        records.append(dict(entry_date=date,split=split,market=market,n_contracts=len(g),roots=','.join(sorted(counts.index)),condition_number=float(np.linalg.cond(a)),**dict(zip(FEATURES,coef))))
    coef=pd.DataFrame(records);wide=coef.pivot(index=['entry_date','split'],columns='market',values=FEATURES).sort_index(level=0)
    if wide.isna().any().any():raise ValueError('Each selected week must contain both markets; select a common sample explicitly')
    parts=wide.index.get_level_values('split').to_numpy();mask=parts=='train'
    if sum(mask)<=k:raise ValueError('Too few training weeks for requested K')
    x={}
    for market in ['index','equity']:
        a=wide.xs(market,axis=1,level='market')[FEATURES].to_numpy(float)
        mu=a[mask].mean(0);sd=a[mask].std(0)
        if (sd<1e-12).any():raise ValueError(f'Zero training variance for {market}')
        x[market]=(a-mu)/sd
    x['joint']=np.hstack([x['index'],x['equity']])/np.sqrt(2)
    rows=[];loadings=[];scores=[]
    for name,a in x.items():
        rank=np.linalg.matrix_rank(a[mask]);
        if k>rank or k>a.shape[1]:raise ValueError(f'K={k} exceeds {name} training rank={rank}')
        _,_,vt=np.linalg.svd(a[mask],full_matrices=False);v=vt[:k].T
        for j in range(k):
            for i in range(a.shape[1]):loadings.append(dict(model=name,factor=j+1,feature=(FEATURES[i] if name!='joint' else f"{['index','equity'][i//3]}_{FEATURES[i%3]}"),loading=v[i,j]))
        f=a@v
        for i,date in enumerate(wide.index.get_level_values('entry_date')):
            for j in range(k):scores.append(dict(model=name,entry_date=date,split=parts[i],factor=j+1,score=f[i,j]))
        for part in ['train','validation','test']:
            ix=parts==part;pred=f[ix]@v.T
            for market,sl in ([('index',slice(0,3)),('equity',slice(3,6))] if name=='joint' else [(name,slice(None))]):
                y=a[ix,sl];yh=pred[:,sl]
                if name=='joint':y=y*np.sqrt(2);yh=yh*np.sqrt(2)
                sse=float(((y-yh)**2).sum());baseline=float((y*y).sum())
                rows.append(dict(model=name,market=market,split=part,k=k,weeks=int(ix.sum()),sse=sse,baseline_sse=baseline,reconstruction_r2=1-sse/baseline if baseline else np.nan))
    output_path=Path(output_path);output_path.mkdir(parents=True,exist_ok=True)
    for name,frame in [('managed_coefficients.csv',coef),('reconstruction.csv',pd.DataFrame(rows)),('loadings.csv',pd.DataFrame(loadings)),('scores_contemporaneous.csv',pd.DataFrame(scores))]:frame.to_csv(output_path/name,index=False,encoding='utf-8-sig')
    return pd.DataFrame(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--k',type=int,default=2)
    a=p.parse_args();print(run(a.input,a.output,a.k).to_string(index=False))
