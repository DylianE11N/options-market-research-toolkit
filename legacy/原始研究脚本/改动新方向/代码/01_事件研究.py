import os
from pathlib import Path
import sys,json,hashlib,shutil
import pandas as pd
import numpy as np
import py7zr
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(os.environ['RESEARCH_PROJECT_ROOT']); OUT=ROOT/'改动新方向'
for p in ['数据处理','结果表','配图','_临时提取']: (OUT/p).mkdir(exist_ok=True)
aux=ROOT/'论文1_课程研究/公开数据核验/原始文件/辅助数据'
ev=pd.read_csv(OUT/'_材料核对/FOMC_2016_2023_事件初核.csv',parse_dates=['Date'])
ev=ev[(ev.Unscheduled==0)&ev.MPS_ORTH.notna()].copy()
scale=ev.MPS_ORTH.std(ddof=1); ev['z']=(ev.MPS_ORTH-ev.MPS_ORTH.mean())/scale
ev['z_raw']=(ev.MPS-ev.MPS.mean())/ev.MPS.std(ddof=1)
inv=pd.read_csv(ROOT/'论文1_课程研究/阶段二_真实数据/压缩包与月份清单.csv')
cols=['QUOTE_DATE','QUOTE_TIME_HOURS','UNDERLYING_LAST','EXPIRE_DATE','STRIKE','C_BID','C_ASK','P_BID','P_ASK','C_VOLUME','P_VOLUME']
allrows=[]; audit=[]
for sym in ['AAPL','NVDA','TSLA']:
    px=pd.read_csv(aux/f'标的历史行情/{sym}_yfinance_20151201_20240131.csv',parse_dates=['Date']).set_index('Date')
    calendar=px.index.sort_values(); px['rv']=np.log(px['Adj Close']).diff().rolling(20).std()*np.sqrt(252)*100
    windows={}; wanted=set()
    for e in ev.Date:
        idx=calendar.get_loc(e); dates={h:calendar[idx+h] for h in [-5,-2,-1,0,1]}
        windows[e]=dates; wanted.update(x.strftime('%Y-%m-%d') for x in dates.values())
    cache=OUT/f'数据处理/{sym}_事件窗口原始字段.csv.gz'
    if cache.exists(): raw=pd.read_csv(cache)
    else:
        parts=[]
        si=inv[(inv.symbol==sym)&(inv['size']>0)].drop_duplicates(['archive','member'])
        for archive,g in si.groupby('archive',sort=True):
            members=[m for m in g.member if any(d[:7].replace('-','') in m for d in wanted)]
            if not members: continue
            temp=OUT/'_临时提取'/sym; temp.mkdir(exist_ok=True)
            with py7zr.SevenZipFile(ROOT/'数据/OptionsDX'/archive,'r') as z: z.extract(path=temp,targets=members)
            for member in members:
                f=temp/member
                for ch in pd.read_csv(f,skipinitialspace=True,chunksize=100000,low_memory=False):
                    ch.columns=ch.columns.str.strip().str.strip('[]'); ch=ch[cols]
                    ch.QUOTE_DATE=ch.QUOTE_DATE.astype(str).str.strip(); ch.EXPIRE_DATE=ch.EXPIRE_DATE.astype(str).str.strip()
                    ch=ch[ch.QUOTE_DATE.isin(wanted)].copy()
                    if len(ch): parts.append(ch)
                f.unlink()
            print(sym,archive,'extracted',flush=True)
        raw=pd.concat(parts,ignore_index=True); raw.to_csv(cache,index=False,compression='gzip')
    for c in set(cols)-{'QUOTE_DATE','EXPIRE_DATE'}: raw[c]=pd.to_numeric(raw[c],errors='coerce')
    raw['QUOTE_DATE']=pd.to_datetime(raw.QUOTE_DATE); raw['EXPIRE_DATE']=pd.to_datetime(raw.EXPIRE_DATE)
    exact=raw.duplicated().sum(); raw=raw.drop_duplicates()
    dup=raw.duplicated(['QUOTE_DATE','EXPIRE_DATE','STRIKE','QUOTE_TIME_HOURS'],keep=False)
    conflicts=int(dup.sum()); raw=raw[~dup & (raw.QUOTE_TIME_HOURS==16)].copy()
    long=[]
    for cp in ['C','P']:
        a=raw[['QUOTE_DATE','EXPIRE_DATE','STRIKE','UNDERLYING_LAST',f'{cp}_BID',f'{cp}_ASK',f'{cp}_VOLUME']].copy()
        a.columns=['date','expiry','strike','S','bid','ask','volume'];a['cp']=cp;long.append(a)
    raw=pd.concat(long,ignore_index=True);raw['mid']=(raw.bid+raw.ask)/2;raw['q']=raw.ask-raw.bid
    raw['valid']=(raw.bid>0)&(raw.ask>=raw.bid)&(raw.S>0);raw['rqs']=raw.q/raw.mid
    raw['key']=raw.expiry.astype(str)+'|'+raw.strike.astype(str)+'|'+raw.cp
    splits=pd.read_csv(aux/f'拆股记录/{sym}_Stock_Splits.csv',parse_dates=['Date'])
    for e in ev.Date:
        ds=windows[e]
        for base,h,label in [(-1,0,'h0'),(-1,1,'h1'),(-5,-1,'pre')]:
            b=raw[raw.date==ds[base]].copy(); b['dte']=(b.expiry-b.date).dt.days;b['m']=b.strike/b.S
            b=b[b.valid&b.dte.between(30,90)&b.m.between(.9,1.1)].copy()
            f=raw[raw.date==ds[h]].set_index('key')
            crossing=bool(((splits.Date>ds[base])&(splits.Date<=ds[h])).any())
            for premium in [.1,.5,1.]:
                c=b[b.mid>=premium].copy().set_index('key'); n=len(c)
                if not n: continue
                paired=c.join(f[['bid','ask','mid','q','rqs','valid','volume']],rsuffix='_h',how='left')
                good=paired.valid_h.fillna(False).astype(bool); p=paired[good].copy()
                p['dq']=10000*(p.q_h-p.q)/p.S;p['dq_abs']=p.q_h-p.q;p['drqs']=100*(p.rqs_h-p.rqs)
                counts=c.groupby('cp').size(); pc=p.groupby('cp').size(); eligible=(n>=20 and counts.reindex(['C','P'],fill_value=0).min()>=5 and pc.reindex(['C','P'],fill_value=0).min()>=5 and not crossing)
                def balanced(name,median=False):
                    g=p.groupby('cp')[name]; s=g.median() if median else g.mean()
                    return float(s.mean()) if len(s)==2 else np.nan
                cut=c.rqs.median();p['illiquid']=p.rqs>=cut
                high=p[p.illiquid].groupby('cp').dq.mean();low=p[~p.illiquid].groupby('cp').dq.mean()
                allrows.append(dict(symbol=sym,date=e,window=label,premium=premium,n=n,paired=len(p),coverage=len(p)/n,eligible=eligible,split=crossing,dq=balanced('dq'),dq_median=balanced('dq',True),dq_abs=balanced('dq_abs'),drqs=balanced('drqs'),pre_q=float(c.assign(v=10000*c.q/c.S).groupby('cp').v.mean().mean()),pre_rqs=float(c.groupby('cp').rqs.mean().mean()),rv=float(px.loc[ds[base],'rv']),high_low=float((high-low).mean()) if len(high)==len(low)==2 else np.nan,volume_missing=float(c.volume.isna().mean()),volume_zero=float((c.volume==0).mean()),unavailable=100*(1-len(p)/n),cp_diff=float(p[p.cp=='C'].dq.mean()-p[p.cp=='P'].dq.mean())))
        audit.append(dict(symbol=sym,date=e,exact_duplicates=int(exact),conflicting_rows=conflicts))
    print(sym,'done',flush=True)
r=pd.DataFrame(allrows);r=r.merge(ev[['Date','z','z_raw','MPS_ORTH','MPS']],left_on='date',right_on='Date').drop(columns='Date'); r.to_csv(OUT/'数据处理/全部事件结果.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(audit).to_csv(OUT/'数据处理/键与重复记录核验.csv',index=False,encoding='utf-8-sig')
results=[]; samples={};loos=[]
def make(premium=.5,window='h0',coverage=.9):
    s=r[(r.premium==premium)&(r.window==window)&r.eligible&(r.coverage>=coverage)]
    g=s.groupby('date'); a=g.mean(numeric_only=True);a=a[g.symbol.nunique()==3];a['year']=a.index.year
    return a
def fit(d,name,y='dq',controls=True,year=False,cov='HC3',z='z'):
    x=[z]+(['pre_q','rv'] if controls else [])
    a=d.dropna(subset=[y]+x);X=a[x].copy()
    if year:X=pd.concat([X,pd.get_dummies(a.year,prefix='y',drop_first=True,dtype=float)],axis=1)
    mod=sm.OLS(a[y],sm.add_constant(X)).fit(cov_type=cov,cov_kwds={'maxlags':1} if cov=='HAC' else None,use_t=True)
    ci=mod.conf_int().loc[z]
    results.append(dict(spec=name,outcome=y,n=len(a),coef=mod.params[z],se=mod.bse[z],p=mod.pvalues[z],lo=ci.iloc[0],hi=ci.iloc[1],r2=mod.rsquared,cov=cov))
    return mod
d=make();d.to_csv(OUT/'结果表/基准事件样本.csv',encoding='utf-8-sig')
fit(d,'基准_前定控制');fit(d,'无控制',controls=False);fit(d,'年份固定效应',year=True);fit(d,'HAC1',cov='HAC')
fit(make(window='h1'),'次日累计');fit(make(window='pre'),'公告前诊断');fit(d,'绝对价差',y='dq_abs');fit(d,'相对价差',y='drqs');fit(d,'合约中位数',y='dq_median')
fit(d,'可得性',y='unavailable');fit(d,'事前流动性差异',y='high_low');fit(d,'看涨减看跌',y='cp_diff')
for p in [.1,1.]:fit(make(premium=p),f'权利金{p}')
for c in [0,.95,1.]:fit(make(coverage=c),f'覆盖率{c}')
fit(d[d.index.year!=2023],'不含2023');fit(d[~d.index.month.isin([1,4,7,10])],'剔除常见财报月份');fit(d,'原始冲击同样本',z='z_raw')
fit(d.loc[d.z.abs().sort_values().index[:-1]],'剔除最大绝对冲击')
for sym in ['AAPL','NVDA','TSLA']:
    a=r[(r.symbol==sym)&(r.premium==.5)&(r.window=='h0')&r.eligible&(r.coverage>=.9)].set_index('date');fit(a,sym)
for date in d.index:
    a=d.drop(date);m=fit(a,'leave_'+str(date.date()));loos.append(dict(omitted=str(date.date()),coef=m.params.z))
res=pd.DataFrame(results);res.to_csv(OUT/'结果表/回归估计.csv',index=False,encoding='utf-8-sig');pd.DataFrame(loos).to_csv(OUT/'结果表/逐事件剔除.csv',index=False,encoding='utf-8-sig')
base=r[(r.premium==.5)&(r.window=='h0')]
base.groupby('symbol')[['n','paired','coverage','pre_q','pre_rqs','rv','dq','volume_missing','volume_zero']].agg(['mean','min','max']).to_csv(OUT/'结果表/描述统计.csv',encoding='utf-8-sig')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
fig,ax=plt.subplots(figsize=(9,3.8));ax.axhline(0,color='gray',lw=.8);ax.bar(ev.Date,ev.z,width=25,color='#23658c');ax.set(ylabel='政策意外（样本标准差）',xlabel='公告日期');fig.tight_layout();fig.savefig(OUT/'配图/图3-1_政策意外.png',dpi=200);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9,3.8))
axs[0].scatter(d.z,d.dq,s=24,color='#23658c');b=np.polyfit(d.z,d.dq,1);xx=np.array([d.z.min(),d.z.max()]);axs[0].plot(xx,b[0]*xx+b[1],color='#bc572a');axs[0].set(xlabel='政策意外（标准差）',ylabel='报价价差变化（标的价格基点）',title='未调整散点与拟合线')
sub=res[res.spec.isin(['基准_前定控制','AAPL','NVDA','TSLA'])].iloc[::-1];axs[1].errorbar(sub.coef,range(len(sub)),xerr=[sub.coef-sub.lo,sub.hi-sub.coef],fmt='o',color='#23658c',capsize=3);axs[1].set_yticks(range(len(sub)),sub.spec);axs[1].axvline(0,color='gray',lw=.8);axs[1].set(xlabel='系数及95%置信区间',title='前定控制与HC3推断');fig.tight_layout();fig.savefig(OUT/'配图/图5-1_基准与分股票响应.png',dpi=200);plt.close(fig)
sub=res[res.spec.isin(['基准_前定控制','无控制','年份固定效应','次日累计','公告前诊断','合约中位数','权利金0.1','权利金1.0','覆盖率0.95','不含2023','剔除常见财报月份','剔除最大绝对冲击'])].iloc[::-1]
fig,ax=plt.subplots(figsize=(9,5));ax.errorbar(sub.coef,range(len(sub)),xerr=[sub.coef-sub.lo,sub.hi-sub.coef],fmt='o',capsize=3,color='#23658c');ax.set_yticks(range(len(sub)),sub.spec);ax.axvline(0,color='gray',lw=.8);ax.set_xlabel('系数及95%置信区间（标的价格基点/冲击标准差）');fig.tight_layout();fig.savefig(OUT/'配图/图6-1_稳健性.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,3.8));l=pd.DataFrame(loos);ax.plot(pd.to_datetime(l.omitted),l.coef,'o-',ms=3,lw=.8);ax.axhline(res.iloc[0].coef,color='#bc572a',label='全样本');ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='被剔除的公告日期',ylabel='重新估计的政策意外系数');ax.legend();fig.tight_layout();fig.savefig(OUT/'配图/图6-2_逐事件剔除.png',dpi=200);plt.close(fig)
summary={'candidate_events':len(ev),'shock_sd':scale,'shock_mean':float(ev.MPS_ORTH.mean()),'base_events':len(d),'candidate_contracts':int(base.n.sum()),'paired_contracts':int(base.paired.sum()),'coverage_min':float(base.coverage.min()),'base_mean_spread_bp':float(d.pre_q.mean()),'base_dq_mean':float(d.dq.mean()),'base_dq_sd':float(d.dq.std()),'loo_min':float(l.coef.min()),'loo_max':float(l.coef.max()),'split_excluded':int(base.split.sum()),'by_year':d.groupby(d.index.year).size().to_dict()}
(OUT/'结果表/关键结果.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False));print(res[~res.spec.str.startswith('leave')].to_string(index=False))
