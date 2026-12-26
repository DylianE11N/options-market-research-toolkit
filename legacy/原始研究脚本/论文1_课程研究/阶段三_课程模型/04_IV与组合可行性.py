"""Common-sample IV comparison and entry-defined portfolio availability audit."""
from pathlib import Path
import importlib.util,zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',ROOT/'01_特征管理组合与三模型.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=ROOT.parent/'阶段四五_核心实证与扩展'/'结果表'
ZIP=ROOT.parents[1]/'数据'/'HistoricalData_公开样本'/'options_sample_2022H2_v5.zip'

def save(df,name):df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')

def run():
    d=pd.read_csv(m.SRC,parse_dates=['entry_date','exit_date'],low_memory=False)
    relevant=d[d.split.isin(['train','validation','test'])].copy()
    # Root weights are fixed before seeing exit outcomes; the 08-19 TSLA exclusion was defined from corporate action.
    eligible=relevant[relevant.status!='excluded_tsla_split'].copy()
    coverage=[]
    for (date,split,market),g in eligible.groupby(['entry_date','split','market']):
        counts=g.root.value_counts();weights=g.root.map(lambda x:1/(len(counts)*counts[x]))
        ok=g.status.eq('ok_provisional')
        coverage.append(dict(entry_date=date,split=split,market=market,roots=','.join(sorted(counts.index)),entry_count=len(g),unmatched_count=int((~ok).sum()),unmatched_weight=float(weights[~ok].sum()),
          conditional_matched_mean=float(np.average(g.loc[ok,'gross_return_spot_notional'],weights=weights[ok])) if ok.any() else np.nan))
    save(pd.DataFrame(coverage),'投资组合_入场权重与退出缺失审计')
    # Join the IV from the same original provider file, entry date and contract identifier only.
    ivs=[]
    with zipfile.ZipFile(ZIP) as z:
        for date in sorted(relevant.entry_date.unique()):
            day=pd.Timestamp(date).strftime('%Y-%m-%d')
            with z.open(f'day_by_date/{day}_options.csv') as f:
                x=pd.read_csv(f,usecols=['contract','iv','iv_flag'],low_memory=False)
            if x.contract.duplicated().any():raise ValueError('duplicate provider contract')
            x=x[x.contract.isin(set(relevant.loc[relevant.entry_date.eq(date),'contract']))].copy()
            x['entry_date']=date;ivs.append(x)
    data=relevant.merge(pd.concat(ivs),on=['entry_date','contract'],how='left',validate='many_to_one')
    data['iv']=pd.to_numeric(data.iv,errors='coerce')
    data['iv_eligible']=data.iv.gt(0)&data.iv.le(5)&np.isfinite(data.iv)
    base=data[data.status.eq('ok_provisional')].copy()
    cov=base.groupby(['split','root']).agg(n=('contract','size'),n_iv=('iv_eligible','sum')).reset_index();cov['coverage']=cov.n_iv/cov.n;save(cov,'IV_按root覆盖')
    flags=base.groupby(['root','iv_flag'],dropna=False).size().rename('rows').reset_index();save(flags,'IV_供应商状态标记')
    common=base[base.iv_eligible].copy()
    result=[];diag=[];contract_eval=[]
    for label,features in [('common_without_iv',['constant','delta','maturity_years']),('common_with_iv',['constant','delta','maturity_years','iv'])]:
        m.FEATURES=features
        c=m.portfolio_coefficients(common)
        if c.groupby('market').entry_date.nunique().to_dict()!={'equity':22,'index':22}:raise ValueError('missing week')
        wide=c.pivot(index=['entry_date','split'],columns='market',values=features).sort_index(level=0)
        split=wide.index.get_level_values('split').to_numpy();size=len(features)
        mats={x:wide.xs(x,axis=1,level='market')[features].to_numpy(float) for x in ['index','equity']}
        standardized={};means={};sds={}
        for market,x in mats.items():
            mu=x[split=='train'].mean(0);sd=x[split=='train'].std(0)
            if (sd<1e-12).any():raise ValueError('zero scale')
            means[market]=mu;sds[market]=sd
            standardized[market]=(x-mu)/sd
        joint=np.hstack([standardized['index'],standardized['equity']])/np.sqrt(2)
        for name,x in [('index',standardized['index']),('equity',standardized['equity']),('joint',joint)]:
            _,s,vt=np.linalg.svd(x[split=='train'],full_matrices=False);rank=int(np.linalg.matrix_rank(x[split=='train']));v=vt[:2].T
            diag.append(dict(case=label,model=name,rank=rank,dimensions=x.shape[1],condition_number=s[0]/s[-1]))
            for part in ['train','validation','test']:
                ix=split==part;pred=x[ix]@v@v.T
                for market,sl in ([('index',slice(0,size)),('equity',slice(size,None))] if name=='joint' else [(name,slice(None))]):
                    y=x[ix,sl];p=pred[:,sl]
                    if name=='joint':y=y*np.sqrt(2);p=p*np.sqrt(2)
                    err=float(((y-p)**2).sum());den=float((y*y).sum())
                    result.append(dict(case=label,model=name,market=market,split=part,k=2,dimensions_per_market=size,sse=err,baseline_sse=den,r2=1-err/den if den else np.nan))
                    # Same actual option returns and zero-return denominator across both feature specifications.
                    raw=p*sds[market]+means[market]
                    weighted_sse=0.;weighted_base=0.;count=0
                    for j,date in enumerate(wide.index.get_level_values('entry_date')[ix]):
                        g=common[(common.market==market)&(common.entry_date==date)].copy()
                        counts=g.root.value_counts();w=g.root.map(lambda r:1/(len(counts)*counts[r])).to_numpy(float)
                        g['constant']=1.;g['delta']=g.entry_delta;g['maturity_years']=g.maturity_days/365
                        yy=g.gross_return_spot_notional.to_numpy(float); yyhat=g[features].to_numpy(float)@raw[j]
                        weighted_sse+=float(np.sum(w*(yy-yyhat)**2));weighted_base+=float(np.sum(w*yy**2));count+=len(g)
                    contract_eval.append(dict(case=label,model=name,market=market,split=part,k=2,contracts=count,weighted_sse=weighted_sse,common_zero_baseline_sse=weighted_base,contract_reconstruction_r2=1-weighted_sse/weighted_base if weighted_base else np.nan))
    save(pd.DataFrame(result),'IV_共同样本扩维模型比较');save(pd.DataFrame(diag),'IV_训练矩阵诊断');save(pd.DataFrame(contract_eval),'IV_共同合约与零收益基准比较')
    print('completed IV and portfolio audit',len(common))

if __name__=='__main__':run()
