"""SPY ETF 真实数据单市场模型接口核验，不用于发表或跨市场结论。"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'依赖'))
import numpy as np
import pandas as pd
import json

OUT=ROOT/'核验输出'
FEATURES=['constant','delta','maturity_scaled','moneyness']

def main():
    d=pd.read_csv(OUT/'REAL_SPY2012_周度配对_核验用.csv',parse_dates=['entry_date','exit_date'])
    d=d[(d.status=='matched_valid') & (d.spot_entry>0)].copy()
    d['constant']=1.0
    d['delta']=d.entry_delta
    d['maturity_scaled']=d.maturity_days/365
    d['moneyness']=d.strike/d.spot_entry-1
    rows=[]
    for date,g in d.groupby('entry_date',sort=True):
        z=g[FEATURES].to_numpy(float);y=g.return_spot_notional.to_numpy(float)
        if len(g)<len(FEATURES) or np.linalg.matrix_rank(z)<len(FEATURES):
            continue
        x=np.linalg.lstsq(z,y,rcond=None)[0]
        rows.append({'entry_date':date,'n':len(g),'condition_number':np.linalg.cond(z),**dict(zip(FEATURES,x))})
    x=pd.DataFrame(rows).sort_values('entry_date').reset_index(drop=True)
    if len(x)<30:raise ValueError('有效日期少于30，仅用作接口核验，不进行模型演示')
    values=x[FEATURES].to_numpy()
    n=len(x); a=int(n*.6); b=int(n*.8)
    train,valid,test=values[:a],values[a:b],values[b:]
    mu=train.mean(axis=0)
    _,_,vt=np.linalg.svd(train-mu,full_matrices=False)
    def predict(v,k):return mu+(v-mu)@vt[:k].T@vt[:k]
    def calc(v,k):
        sse=float(np.square(v-predict(v,k)).sum())
        base=float(np.square(v-mu).sum())
        return sse,1-sse/base if base>0 else None
    results=[]
    for k in [1,2,3]:
        sse,score=calc(valid,k)
        results.append({'k':k,'validation_sse':sse,'validation_reconstruction_r2':score})
    base=float(np.square(valid-mu).sum())
    best=min(z['validation_sse'] for z in results)
    chosen=min(z['k'] for z in results if z['validation_sse']<=best+0.02*base)
    tsse,tr2=calc(test,chosen)
    report={'scope':'REAL SPY ETF ONLY - INTERFACE CHECK - NOT INDEX/EQUITY EMPIRICAL RESULT',
        'weeks':n,'train':{'first':str(x.entry_date.iloc[0].date()),'last':str(x.entry_date.iloc[a-1].date()),'n':a},
        'validation':{'first':str(x.entry_date.iloc[a].date()),'last':str(x.entry_date.iloc[b-1].date()),'n':b-a},
        'test':{'first':str(x.entry_date.iloc[b].date()),'last':str(x.entry_date.iloc[-1].date()),'n':n-b},
        'validation_candidates':results,'selected_k':chosen,'test_sse':tsse,'test_contemporaneous_reconstruction_r2':tr2,
        'limitations':['one ETF only','same-period realized returns required','no transaction strategy',
         'unresolved exits excluded from diagnostic regression, possible selection bias','not original paper methodology']}
    x.to_csv(OUT/'REAL_SPY2012_单市场特征系数_接口核验.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(vt[:chosen].T,index=FEATURES,columns=[f'factor_{i+1}' for i in range(chosen)]).to_csv(OUT/'REAL_SPY2012_单市场载荷_接口核验.csv',encoding='utf-8-sig')
    (OUT/'REAL_SPY2012_单市场模型_接口核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
