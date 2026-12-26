"""Direct weighted panel ALS educational factor model; not original IPCA implementation."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'替代实验'/'结果表'
SRC=ROOT.parent/'阶段二_真实数据'/'2022H2_课程试算'/'受限样本_逐笔对冲试算_非交易结论.csv'
F=['constant','delta','maturity_years'];K=2

def build(data):
    out=[]
    for (day,split),g in data.groupby(['entry_date','split'],sort=True):
        blocks=[]
        for market in ['index','equity']:
            h=g[g.market.eq(market)].copy()
            if h.empty:raise ValueError('missing market')
            h['constant']=1.;h['delta']=h.entry_delta;h['maturity_years']=h.maturity_days/365
            z=h[F].to_numpy(float);y=h.gross_return_spot_notional.to_numpy(float)
            counts=h.root.value_counts();w=h.root.map(lambda r:1/(len(counts)*counts[r])).to_numpy(float)
            a=z.T@(w[:,None]*z);c=z.T@(w*y);q=float(np.sum(w*y*y));blocks.append((market,a,c,q,len(h)))
        A=np.zeros((6,6));c=np.zeros(6);q=0.
        for j,(_,aa,cc,qq,_) in enumerate(blocks):A[3*j:3*j+3,3*j:3*j+3]=.5*aa;c[3*j:3*j+3]=.5*cc;q+=.5*qq
        out.append(dict(day=day,split=split,A=A,c=c,q=q,blocks=blocks))
    return out

def fs(item,G):return np.linalg.lstsq(G.T@item['A']@G,G.T@item['c'],rcond=None)[0]
def objective(items,G):
    return sum(float(t['q']-2*(G@fs(t,G))@t['c']+(G@fs(t,G))@t['A']@(G@fs(t,G))) for t in items)
def fit(train):
    bs=np.array([np.linalg.lstsq(t['A'],t['c'],rcond=None)[0] for t in train])
    _,_,vt=np.linalg.svd(bs,full_matrices=False);G=vt[:K].T;history=[]
    for iteration in range(500):
        fac=[fs(t,G) for t in train];H=np.zeros((6*K,6*K));g=np.zeros(6*K)
        for t,f in zip(train,fac):H+=np.kron(np.outer(f,f),t['A']);g+=np.outer(t['c'],f).reshape(-1,order='F')
        new=np.linalg.lstsq(H,g,rcond=None)[0].reshape(6,K,order='F');G,_=np.linalg.qr(new)
        loss=objective(train,G);history.append(dict(iteration=iteration+1,training_weighted_sse=loss))
        if len(history)>1:
            prev=history[-2]['training_weighted_sse']
            if loss>prev+max(1e-16,abs(prev)*1e-8):raise ValueError('objective increased')
            if abs(prev-loss)<=max(1e-16,abs(prev)*1e-9):break
    return G,pd.DataFrame(history)

def main():
    d=pd.read_csv(SRC,parse_dates=['entry_date'],low_memory=False)
    d=d[d.status.eq('ok_provisional') & d.split.isin(['train','validation','test'])].copy()
    items=build(d);train=[t for t in items if t['split']=='train'];assert len(train)==14
    G,history=fit(train);history.to_csv(OUT/'ALS_训练目标收敛.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([dict(market=['index','equity'][i//3],feature=F[i%3],factor=j+1,loading=G[i,j]) for i in range(6) for j in range(K)]).to_csv(OUT/'ALS_特征到因子暴露.csv',index=False,encoding='utf-8-sig')
    scores=[];parts=[]
    for t in items:
        f=fs(t,G);scores.append(dict(entry_date=t['day'],split=t['split'],factor_1=f[0],factor_2=f[1]))
        for j,(market,A,c,q,n) in enumerate(t['blocks']):
            b=G[j*3:j*3+3]@f;err=float(q-2*b@c+b@A@b)
            parts.append(dict(entry_date=t['day'],split=t['split'],market=market,n=n,weighted_sse=err,zero_baseline_sse=q))
    pd.DataFrame(scores).to_csv(OUT/'ALS_同期因子得分.csv',index=False,encoding='utf-8-sig')
    result=pd.DataFrame(parts).groupby(['split','market'],as_index=False).agg(weeks=('entry_date','size'),contracts=('n','sum'),weighted_sse=('weighted_sse','sum'),zero_baseline_sse=('zero_baseline_sse','sum'))
    result['r2_vs_zero']=1-result.weighted_sse/result.zero_baseline_sse
    result.to_csv(OUT/'ALS_合同收益同期重构.csv',index=False,encoding='utf-8-sig')
    print('iterations',len(history),'last loss',history.iloc[-1,1]);print(result.to_string(index=False))

if __name__=='__main__':main()
