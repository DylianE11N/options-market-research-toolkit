"""Exploratory three-model learning pipeline. Not original paper, not prediction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'阶段二_真实数据'/'2022H2_课程试算'/'受限样本_逐笔对冲试算_非交易结论.csv'
OUT=ROOT/'2022H2_探索性结果'
FEATURES=['constant','delta','maturity_years']

def portfolio_coefficients(data):
    data=data[(data.status=='ok_provisional')&data.split.isin(['train','validation','test'])].copy()
    data['constant']=1.0;data['delta']=data.entry_delta;data['maturity_years']=data.maturity_days/365
    records=[]
    for (date,split,market),g in data.groupby(['entry_date','split','market'],sort=True):
        counts=g.root.value_counts(); nroot=len(counts)
        # Cross-section objective has equal total weight per available root, not equal contract count.
        w=g.root.map(lambda root:1/(nroot*counts[root])).to_numpy(float)
        z=g[FEATURES].to_numpy(float); y=g.gross_return_spot_notional.to_numpy(float)
        if not np.isfinite(z).all() or not np.isfinite(y).all():raise ValueError(f'nonfinite {date} {market}')
        wz=z*np.sqrt(w[:,None]); wy=y*np.sqrt(w)
        rank=np.linalg.matrix_rank(wz)
        if rank<len(FEATURES):raise ValueError(f'rank deficient {date} {market}')
        coeff=np.linalg.lstsq(wz,wy,rcond=None)[0]
        records.append({'entry_date':date,'split':split,'market':market,'n_contracts':len(g),
            'n_roots':nroot,'roots':','.join(sorted(counts.index)),
            'condition_number':float(np.linalg.cond(wz)),**dict(zip(FEATURES,coeff))})
    return pd.DataFrame(records)

def pca_fit(x,k):
    _,_,vt=np.linalg.svd(x,full_matrices=False)
    return vt[:k].T

def evaluate(coeff):
    wide=coeff.pivot(index=['entry_date','split'],columns='market',values=FEATURES)
    wide=wide.sort_index(level=0)
    if wide.isna().any().any():raise ValueError('Both markets must have valid coefficients each included week')
    mats={market:wide.xs(market,axis=1,level='market')[FEATURES].to_numpy(float) for market in ['index','equity']}
    dates=wide.index.get_level_values('entry_date')
    split=wide.index.get_level_values('split')
    masks={p:np.asarray(split==p) for p in ['train','validation','test']}
    if {k:int(v.sum()) for k,v in masks.items()}!={'train':14,'validation':4,'test':4}:
        raise ValueError('Unexpected data availability by split; do not silently redefine the schedule')
    standardized={};means={};scales={}
    for market,x in mats.items():
        means[market]=x[masks['train']].mean(axis=0)
        scales[market]=x[masks['train']].std(axis=0,ddof=0)
        if (scales[market]<1e-12).any():raise ValueError(f'zero training variance {market}')
        standardized[market]=(x-means[market])/scales[market]
    scale=1/np.sqrt(2)
    joint=np.hstack([standardized['index']*scale,standardized['equity']*scale])
    model_data={'index_separate':standardized['index'],'equity_separate':standardized['equity'],'joint':joint}
    candidates=[1,2]; validation=[]; selected={};models={}
    for name,x in model_data.items():
        errs=[]
        for k in candidates:
            v=pca_fit(x[masks['train']],k);y=x[masks['validation']]
            sse=float(np.square(y-y@v@v.T).sum());base=float(np.square(y).sum())
            errs.append({'model':name,'k':k,'validation_sse':sse,'validation_baseline_sse':base,
                         'validation_reconstruction_r2':1-sse/base if base else None})
        best=min(e['validation_sse'] for e in errs);base=errs[0]['validation_baseline_sse']
        chosen=min(e['k'] for e in errs if e['validation_sse']<=best+0.02*base)
        selected[name]=chosen;models[name]=pca_fit(x[masks['train']],chosen)
        validation.extend(errs)
    tests=[]; loadings=[]
    for name,x in model_data.items():
        v=models[name]; test=x[masks['test']]; pred=test@v@v.T
        parts=[('index',slice(0,3)),('equity',slice(3,6))] if name=='joint' else [(name.split('_')[0],slice(None))]
        for market,col in parts:
            truth=test[:,col]; yhat=pred[:,col]
            if name=='joint':truth=truth/scale;yhat=yhat/scale
            sse=float(np.square(truth-yhat).sum());base=float(np.square(truth).sum())
            tests.append({'model':name,'market':market,'k':selected[name],'test_weeks':len(truth),
                          'test_sse_standardized':sse,'test_reconstruction_r2':1-sse/base if base else None})
        names=([f'{m}_{f}' for m in ['index','equity'] for f in FEATURES] if name=='joint' else FEATURES)
        for i,f in enumerate(names):
            loadings.append({'model':name,'feature':f,**{f'factor_{j+1}':float(v[i,j]) for j in range(v.shape[1])}})
    params={m:{'feature_names':FEATURES,'mean':means[m].tolist(),'scale':scales[m].tolist()} for m in means}
    return pd.DataFrame(validation),pd.DataFrame(tests),pd.DataFrame(loadings),selected,params

def main():
    OUT.mkdir(exist_ok=True)
    data=pd.read_csv(SRC,parse_dates=['entry_date','exit_date','expiration'],low_memory=False)
    coeff=portfolio_coefficients(data)
    validation,test,loadings,selected,params=evaluate(coeff)
    coeff.to_csv(OUT/'真实数据_管理组合系数_探索.csv',index=False,encoding='utf-8-sig')
    validation.to_csv(OUT/'真实数据_验证期K比较_探索.csv',index=False,encoding='utf-8-sig')
    test.to_csv(OUT/'真实数据_测试期同期重构_探索.csv',index=False,encoding='utf-8-sig')
    loadings.to_csv(OUT/'真实数据_模型载荷_探索.csv',index=False,encoding='utf-8-sig')
    summary={'scope':'restricted educational model, not exact replication, not prediction',
      'selected_k_validation_only':selected,'split':coeff.groupby('split').entry_date.nunique().to_dict(),
      'model_units':'coefficients of equal-root weighted characteristic managed portfolios, standardized by training means and scales',
      'factor_loadings_depend_on_same_period_realized_returns':True,
      'comparison_note':'separate models have 2K total factors when each uses K; joint has K overall',
      'inputs_assumptions':'gross provisional SPY-hedged index returns, stock hedge; no full tradable cost or contractual deliverable confirmation',
      'training_parameters':params}
    (OUT/'探索模型_运行摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(test.to_string(index=False))

if __name__=='__main__':main()
