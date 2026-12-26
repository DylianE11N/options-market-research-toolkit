"""Reproducible, exploratory course analysis; no test-driven model selection."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',ROOT/'01_特征管理组合与三模型.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=ROOT.parent/'阶段四五_核心实证与扩展'/'结果表'
FIG=OUT.parent/'图'
F=m.FEATURES

def save(d,name):d.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')

def load():
    d=pd.read_csv(m.SRC,parse_dates=['entry_date','exit_date','expiration'],low_memory=False)
    return d

def setup(coeff, weights=(.5,.5)):
    wide=coeff.pivot(index=['entry_date','split'],columns='market',values=F).sort_index(level=0)
    assert not wide.isna().any().any()
    split=wide.index.get_level_values('split').to_numpy()
    mats={x:wide.xs(x,axis=1,level='market')[F].to_numpy(float) for x in ['index','equity']}
    means={x:a[split=='train'].mean(axis=0) for x,a in mats.items()}
    sds={x:a[split=='train'].std(axis=0,ddof=0) for x,a in mats.items()}
    norm={x:(a-means[x])/sds[x] for x,a in mats.items()}
    combined=np.hstack([norm['index']*np.sqrt(weights[0]),norm['equity']*np.sqrt(weights[1])])
    return wide,split,mats,means,sds,norm,combined

def decomp(x,train,k):
    _,s,v=np.linalg.svd(x[train],full_matrices=False)
    rank=int(np.linalg.matrix_rank(x[train]))
    if k>rank:raise ValueError('K exceeds training rank')
    return v[:k].T,s,rank

def score(y,p):
    den=float((y*y).sum());sse=float(((y-p)**2).sum())
    return sse,den,1-sse/den if den else np.nan

def make_models(coeff):
    wide,split,mats,means,sds,norm,joint=setup(coeff)
    rows=[];loads=[];scores=[];ranks=[];stability=[]
    for name,x,ks in [('index',norm['index'],[1,2]),('equity',norm['equity'],[1,2]),('joint',joint,[1,2,4])]:
        train=split=='train'
        for k in ks:
            v,s,rank=decomp(x,train,k)
            for part in ['train','validation','test']:
                ix=split==part;pred=x[ix]@v@v.T
                for market,sl in ([('index',slice(0,3)),('equity',slice(3,6))] if name=='joint' else [(name,slice(None))]):
                    y=x[ix,sl];p=pred[:,sl]
                    if name=='joint':y=y/np.sqrt(.5);p=p/np.sqrt(.5)
                    sse,base,r2=score(y,p)
                    rows.append(dict(model=name,k=k,split=part,market=market,weeks=ix.sum(),sse=sse,baseline_sse=base,r2=r2))
            names=([f'{market}_{f}' for market in ['index','equity'] for f in F] if name=='joint' else F)
            for i,feature in enumerate(names):
                for j in range(k):loads.append(dict(model=name,k=k,feature=feature,factor=j+1,loading=v[i,j]))
            for i,date in enumerate(wide.index.get_level_values('entry_date')):
                for j,val in enumerate(x[i]@v):scores.append(dict(model=name,k=k,entry_date=date,split=split[i],factor=j+1,score=val))
            for ix in np.where(train)[0]:
                keep=train.copy();keep[ix]=False
                sub,_,_=decomp(x,keep,k)
                cos=np.linalg.svd(v.T@sub,compute_uv=False).clip(0,1)
                stability.append(dict(model=name,k=k,omitted_week=wide.index[ix][0],max_principal_angle_deg=np.degrees(np.arccos(cos.min()))))
        ranks.append(dict(model=name,training_rank=rank,dimensions=x.shape[1],training_weeks=int(train.sum()),singular_values=';'.join(f'{q:.8g}' for q in s),condition_number=float(s[0]/s[-1]) if s[-1]>0 else np.inf))
    save(pd.DataFrame(rows),'模型_各阶段各K同期重构');save(pd.DataFrame(loads),'模型_载荷');save(pd.DataFrame(scores),'模型_因子同期得分');save(pd.DataFrame(ranks),'模型_训练矩阵秩与奇异值');save(pd.DataFrame(stability),'模型_逐周删除子空间稳定性')
    # Repeated-sample evaluation; no test-dependent selection.
    # Prediction of weekly coefficients uses only historical completed coefficients, never contemporaneous factor scores.
    pred=[]
    dates=wide.index.get_level_values('entry_date')
    for market,x in mats.items():
        for i in range(len(x)):
            if split[i] not in ['validation','test']:continue
            # No intraday timestamps: outcomes completed on the entry date are not assumed available.
            earlier=np.where(dates+pd.Timedelta(days=7)<dates[i])[0]
            if not len(earlier):continue
            previous=earlier[-1]
            for f in range(3):
                pred.append(dict(entry_date=dates[i],split=split[i],market=market,feature=F[f],previous_entry=dates[previous],previous_outcome_available=dates[previous]+pd.Timedelta(days=7),actual=x[i,f],pred_train_mean=means[market][f],pred_last_available=x[previous,f],training_sd=sds[market][f]))
    p=pd.DataFrame(pred);save(p,'事前基准_逐周预测管理系数')
    evals=[]
    for (part,market),g in p.groupby(['split','market']):
        actual=(g.actual-g.pred_train_mean)/g.training_sd
        persistence=(g.pred_last_available-g.pred_train_mean)/g.training_sd
        sse0=float((actual**2).sum());sse1=float(((actual-persistence)**2).sum())
        evals.append(dict(split=part,market=market,weeks=g.entry_date.nunique(),training_mean_sse=sse0,persistence_sse=sse1,persistence_r2_vs_training_mean=1-sse1/sse0 if sse0 else np.nan))
    save(pd.DataFrame(evals),'事前基准_预测评价')
    return pd.DataFrame(rows)

def descriptive(d):
    save(d.groupby(['root','split','status'],dropna=False).size().rename('rows').reset_index(),'数据_筛选状态')
    q=d[d.status.eq('ok_provisional') & d.split.isin(['train','validation','test'])].copy()
    q['tenor']=pd.cut(q.maturity_days,[7,30,180,360],labels=['short_8_30','medium_31_180','long_181_360'])
    save(q.groupby(['split','root','tenor'],observed=True).agg(rows=('contract','size'),weeks=('entry_date','nunique'),mean_return=('gross_return_spot_notional','mean')).reset_index(),'数据_期限与root分布')
    grouped=q.groupby(['entry_date','split','root','tenor'],observed=True).agg(n=('contract','size'),mean_return=('gross_return_spot_notional','mean'),median_return=('gross_return_spot_notional','median'),mean_delta=('entry_delta','mean'),mean_days=('maturity_days','mean')).reset_index()
    save(grouped,'分组_逐周root期限描述')
    save(q.groupby(['entry_date','split','root']).agg(n=('contract','size'),mean_return=('gross_return_spot_notional','mean'),median_return=('gross_return_spot_notional','median'),mean_delta=('entry_delta','mean'),mean_days=('maturity_days','mean')).reset_index(),'分组_逐周root描述')
    diag=[];corr=[]
    for (date,market),g in q.groupby(['entry_date','market']):
        z=np.column_stack([np.ones(len(g)),g.entry_delta,g.maturity_days/365]);counts=g.root.value_counts();w=g.root.map(lambda r:1/(len(counts)*counts[r])).to_numpy(float)
        wz=z*np.sqrt(w[:,None]);mu=np.sum(w[:,None]*z[:,1:],axis=0);cov=((z[:,1:]-mu)*w[:,None]).T@(z[:,1:]-mu)
        cr=cov[0,1]/np.sqrt(cov[0,0]*cov[1,1]) if cov[0,0]*cov[1,1]>0 else np.nan
        diag.append(dict(entry_date=date,market=market,n=len(g),rank=np.linalg.matrix_rank(wz),condition_number=np.linalg.cond(wz),weighted_delta_maturity_corr=cr,roots=','.join(sorted(counts.index))))
    save(pd.DataFrame(diag),'诊断_逐周横截面矩阵')
    return q

def weights_compare(coeff):
    out=[]
    for wi in [.25,.5,.75]:
        wide,split,mats,means,sds,norm,joint=setup(coeff,(wi,1-wi))
        v,s,rank=decomp(joint,split=='train',2)
        for part in ['train','validation','test']:
            ix=split==part;pred=joint[ix]@v@v.T
            for market,sl,weight in [('index',slice(0,3),wi),('equity',slice(3,6),1-wi)]:
                y=joint[ix,sl]/np.sqrt(weight);p=pred[:,sl]/np.sqrt(weight);sse,base,r2=score(y,p)
                out.append(dict(index_weight=wi,equity_weight=1-wi,k=2,split=part,market=market,sse=sse,baseline_sse=base,r2=r2))
    save(pd.DataFrame(out),'扩展_联合市场权重')

def joint_interpretation(coeff):
    wide,split,mats,means,sds,norm,joint=setup(coeff)
    v,s,rank=decomp(joint,split=='train',2)
    exposure=[];shares=[];correlations=[]
    for j in range(2):
        for market,sl in [('index',slice(0,3)),('equity',slice(3,6))]:
            shares.append(dict(factor=j+1,market=market,loading_squared_share=float(np.square(v[sl,j]).sum())))
            for f,coefficient in zip(F,sds[market]*v[sl,j]/np.sqrt(.5)):
                exposure.append(dict(factor=j+1,market=market,feature=f,coefficient=coefficient,warning='orientation arbitrary; illustrative contemporaneous reconstruction'))
    for i,f in enumerate(F):
        for j,g in enumerate(F):
            correlations.append(dict(index_feature=f,equity_feature=g,training_correlation=float(np.corrcoef(norm['index'][split=='train',i],norm['equity'][split=='train',j])[0,1]),weeks=int((split=='train').sum())))
    save(pd.DataFrame(exposure),'联合K2_特征到暴露的映射');save(pd.DataFrame(shares),'联合K2_载荷平方市场份额');save(pd.DataFrame(correlations),'共同结构_训练期跨市场系数相关')

def svg_bar(rows,path,title):
    # SVG without external plotting package; each bar is a 0-to-1 visual reference, numerical values retained.
    colors={'index':'#285e8e','equity':'#b65f37'}
    height=90+len(rows)*35
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="850" height="{height}" viewBox="0 0 850 {height}">', '<rect width="100%" height="100%" fill="white"/>',f'<text x="20" y="30" font-family="Arial" font-size="18">{title}</text>']
    for i,(label,val,market) in enumerate(rows):
        y=65+i*35; width=max(0,min(1,val))*420
        s += [f'<text x="20" y="{y+14}" font-family="Arial" font-size="13">{label}</text>',f'<rect x="340" y="{y}" width="420" height="17" fill="#eeeeee"/>',f'<rect x="340" y="{y}" width="{width:.1f}" height="17" fill="{colors[market]}"/>',f'<text x="770" y="{y+14}" font-family="Arial" font-size="13">{val:.3f}</text>']
    s.append('</svg>');path.write_text('\n'.join(s),encoding='utf-8')

def svg_scores(path):
    scores=pd.read_csv(OUT/'模型_因子同期得分.csv')
    scores=scores[(scores.model=='joint')&(scores.k==2)].copy()
    dates=sorted(scores.entry_date.unique()); colors={'train':'#285e8e','validation':'#b65f37','test':'#7a4694'}
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="430" viewBox="0 0 900 430">','<rect width="100%" height="100%" fill="white"/>','<text x="25" y="28" font-family="Arial" font-size="17">Joint K=2: contemporaneous scores (orientation arbitrary)</text>']
    for j in [1,2]:
        q=scores[scores.factor==j].sort_values('entry_date');v=q.score.to_numpy();bound=max(abs(v.min()),abs(v.max()),1e-6);top=60+(j-1)*170;mid=top+70
        s += [f'<text x="25" y="{top+12}" font-family="Arial" font-size="13">Factor {j}; scale +/-{bound:.2f}</text>',f'<line x1="185" y1="{mid}" x2="865" y2="{mid}" stroke="#aaa"/>']
        for row in q.itertuples():
            x=195+dates.index(row.entry_date)*650/(len(dates)-1);y=mid-row.score/bound*58
            s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{colors[row.split]}"><title>{row.entry_date} {row.split}: {row.score:.5f}</title></circle>')
    s+=['<text x="25" y="405" font-family="Arial" font-size="12">Blue: train | orange: validation | purple: test. Ordered weeks; excluded gaps are not shown to scale.</text>','</svg>']
    path.write_text('\n'.join(s),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    d=load();descriptive(d);coeff=m.portfolio_coefficients(d);rows=make_models(coeff);weights_compare(coeff);joint_interpretation(coeff)
    subset=rows[(rows.split=='test') & (((rows.model!='joint') & rows.k.isin([1,2]))|((rows.model=='joint') & rows.k.isin([1,2,4])))]
    svg_bar([(f"{r.model} K={r.k} / {r.market}",r.r2,r.market) for r in subset.itertuples()],FIG/'测试周_模型与因子数.svg','Exploratory test: contemporaneous reconstruction R2 (4 weeks)')
    svg_scores(FIG/'联合模型_同期因子得分.svg')
    print('Finished outputs:',OUT)

if __name__=='__main__':main()
