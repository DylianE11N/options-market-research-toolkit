"""Real matched-only proxies and separately labelled simulation; not executable trading."""
from pathlib import Path
import itertools,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'替代实验'/'结果表'; FIG=ROOT/'替代实验'/'图'
SOURCE=ROOT/'结果表'/'分组_逐周root描述.csv'
NAMES=['SPX','SPXW','KO','TSLA']

def save(df,name):df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def simplex(n=4,steps=20):
    a=[]
    for x in itertools.product(range(steps+1),repeat=n-1):
        s=sum(x)
        if s<=steps:a.append((*x,steps-s))
    return np.array(a,dtype=float)/steps
def pca_fit(train):
    mu=train.mean(axis=0);sd=train.std(axis=0,ddof=1)
    if np.any(sd<=0):raise ValueError('zero training sd')
    standardized=(train-mu)/sd
    _,s,vt=np.linalg.svd(standardized,full_matrices=False)
    loading=vt[0];factor=standardized@loading
    beta=((factor-factor.mean())[:,None]*(train-train.mean(0))).sum(axis=0)/np.square(factor-factor.mean()).sum()
    return mu,sd,loading,beta,s

def svg_frontier(curves,path,title):
    # no font or plotting dependencies; map all points, include units and legend
    a=np.concatenate([v for _,v in curves]);xmin,xmax=a[:,0].min(),a[:,0].max();ymin,ymax=a[:,1].min(),a[:,1].max()
    dx=max(xmax-xmin,1e-12);dy=max(ymax-ymin,1e-12)
    colors=['#1f668e','#b55c2c'];s=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="470">','<rect width="100%" height="100%" fill="white"/>',f'<text x="25" y="28" font-family="Arial" font-size="16">{title}</text>',f'<line x1="100" y1="390" x2="800" y2="390" stroke="black"/><line x1="100" y1="60" x2="100" y2="390" stroke="black"/>',f'<text x="120" y="430" font-family="Arial" font-size="12">Weekly standard deviation: {xmin:.5f} to {xmax:.5f}; return: {ymin:.5f} to {ymax:.5f}</text>']
    for j,(label,arr) in enumerate(curves):
        for risk,mean in arr:
            x=100+700*(risk-xmin)/dx;y=390-330*(mean-ymin)/dy
            s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.6" fill="{colors[j]}" opacity="0.55"/>')
        s.append(f'<text x="{120+j*270}" y="455" font-family="Arial" font-size="12" fill="{colors[j]}">{label}</text>')
    s.append('</svg>');path.write_text('\n'.join(s),encoding='utf-8')

def grid_frontier(frame):
    # Pareto envelope of the fixed 5% grid, not a continuous analytic frontier.
    out=[]
    for (gamma,u),g in frame.groupby(['gamma','universe']):
        best=-np.inf
        for row in g.sort_values(['estimated_sd','estimated_mean'],ascending=[True,False]).itertuples():
            if row.estimated_mean>best+1e-15:
                best=row.estimated_mean;out.append(dict(gamma=gamma,universe=u,estimated_sd=row.estimated_sd,estimated_mean=row.estimated_mean))
    return pd.DataFrame(out)

def real_experiment():
    d=pd.read_csv(SOURCE,parse_dates=['entry_date'])
    wide=d.pivot(index=['entry_date','split'],columns='root',values='mean_return').sort_index(level=0)
    save(wide.reset_index(),'真实数据_root逐周条件匹配代理')
    complete=wide.dropna(subset=NAMES); split=complete.index.get_level_values('split').to_numpy(); dates=complete.index.get_level_values('entry_date')
    arr=complete[NAMES].to_numpy();train=arr[split=='train'];mu,sd,loading,beta,s=pca_fit(train)
    factors=((arr-mu)/sd)@loading
    # Two assets per market for one fixed beta; zero-intercept slopes are descriptive, not true premia.
    prices=[]
    for i,row in enumerate(arr):
        lam_i=np.dot(beta[:2],row[:2])/np.dot(beta[:2],beta[:2])
        lam_e=np.dot(beta[2:],row[2:])/np.dot(beta[2:],beta[2:])
        prices.append(dict(entry_date=dates[i],outcome_available=dates[i]+pd.Timedelta(days=7),split=split[i],slope_index=lam_i,slope_equity=lam_e,distance_abs=abs(lam_i-lam_e),market_spread=(row[2]+row[3]-row[0]-row[1])/2,factor_score=factors[i]))
    price=pd.DataFrame(prices);save(price,'真实数据_共同坐标投影斜率与距离')
    aset=[]
    for i,n in enumerate(NAMES):aset.append(dict(root=n,market='index' if i<2 else 'equity',training_mean=mu[i],training_sd=sd[i],factor_loading=loading[i],factor_beta=beta[i]))
    save(pd.DataFrame(aset),'真实数据_共同因子代理暴露')
    # Within each market, train average cross-sectional zero-intercept fit, no independent pricing test.
    errors=[]
    for market,sl in [('index',slice(0,2)),('equity',slice(2,4))]:
        b=beta[sl];lam=float(np.dot(b,mu[sl])/np.dot(b,b))
        for part in ['train','validation','test']:
            means=arr[split==part,sl].mean(0)
            for name,actual,fitted in zip(NAMES[sl],means,b*lam):
                errors.append(dict(market=market,root=name,split=part,training_lambda_proxy=lam,mean_return_proxy=actual,fitted_training=fitted,mean_residual=actual-fitted))
    save(pd.DataFrame(errors),'真实数据_训练斜率固定的平均收益残差')
    # Training pairs use past outcomes, strict previous exit < current entry. Regression fixed once at first validation origin.
    paired=[]
    for i,r in price.iterrows():
        earlier=price[(price.outcome_available<r.entry_date)&(price.entry_date<r.entry_date)]
        if len(earlier):
            q=earlier.iloc[-1]
            paired.append(dict(target_entry=r.entry_date,target_outcome_available=r.outcome_available,split=r.split,signal_entry=q.entry_date,signal_available=q.outcome_available,distance=q.distance_abs,target_spread=r.market_spread))
    pairs=pd.DataFrame(paired);fit=pairs[pairs.split=='train'];X=np.column_stack([np.ones(len(fit)),fit.distance.to_numpy()]);b=np.linalg.lstsq(X,fit.target_spread.to_numpy(),rcond=None)[0];base=fit.target_spread.mean()
    pairs['forecast_distance_model']=b[0]+b[1]*pairs.distance;pairs['forecast_training_mean']=base
    assert (pairs.signal_available<pairs.target_entry).all()
    save(pairs,'真实数据_滞后距离预测逐周')
    e=[]
    for part,g in pairs.groupby('split'):
        sse=((g.target_spread-g.forecast_distance_model)**2).sum();den=((g.target_spread-base)**2).sum()
        e.append(dict(split=part,n=len(g),distance_model_sse=sse,training_mean_sse=den,r2_vs_training_mean=1-sse/den if den else np.nan,intercept=b[0],slope=b[1]))
    save(pd.DataFrame(e),'真实数据_滞后距离预测评价')
    # Covariance shrinkage on the same fixed matched-only proxies, full investment/long-only grid.
    S=np.cov(train,rowvar=False,ddof=1);T=np.diag(np.diag(S));grid=simplex();gi=grid[(grid[:,2:]==0).all(axis=1)]
    results=[];weights=[];front=[]
    for gamma in [0.,.5,1.]:
        cov=(1-gamma)*S+gamma*T
        for universe,G in [('index_only',gi),('joint',grid)]:
            risk=np.einsum('ij,jk,ik->i',G,cov,G);j=np.argmin(risk);w=G[j]
            for idx,n in enumerate(NAMES):weights.append(dict(gamma=gamma,universe=universe,root=n,weight=w[idx]))
            for part in ['train','validation','test']:
                r=arr[split==part]@w;vol=float(r.std(ddof=1));mean=float(r.mean())
                results.append(dict(gamma=gamma,universe=universe,split=part,weeks=len(r),proxy_mean=mean,proxy_sd=vol,mean_sd_sqrt52=mean/vol*np.sqrt(52) if vol else np.nan,estimated_train_sd=float(np.sqrt(w@cov@w))))
            for p,v in zip(G,np.sqrt(risk)):
                front.append(dict(gamma=gamma,universe=universe,estimated_sd=v,estimated_mean=float(p@mu)))
    save(pd.DataFrame(weights),'真实数据_条件代理_最小方差权重');save(pd.DataFrame(results),'真实数据_条件代理_收缩比较');fr=pd.DataFrame(front);save(fr,'真实数据_条件代理_可行均值方差点')
    envelope=grid_frontier(fr);save(envelope,'真实数据_条件代理_网格有效前沿')
    curves=[(u,fr[(fr.gamma==.5)&(fr.universe==u)][['estimated_sd','estimated_mean']].to_numpy()) for u in ['index_only','joint']]
    svg_frontier(curves,FIG/'真实条件代理_非交易_可行集.svg','Real matched-only proxies: training feasible set, gamma=0.5 (NOT tradable)')
    curves=[(u,envelope[(envelope.gamma==.5)&(envelope.universe==u)][['estimated_sd','estimated_mean']].to_numpy()) for u in ['index_only','joint']]
    svg_frontier(curves,FIG/'真实条件代理_非交易_离散有效前沿.svg','Real matched-only proxies: grid frontier, gamma=0.5 (NOT tradable)')
    # Variance accounting and unconstrained descriptive hedge use training covariance, not tradable hedge.
    w=np.ones(4)/4;component=[];total=float(w@S@w)
    cross=2*float(w[:2]@S[:2,2:]@w[2:]);vi=float(w[:2]@S[:2,:2]@w[:2]);ve=float(w[2:]@S[2:,2:]@w[2:])
    component=[dict(term='index',variance=vi,share=vi/total),dict(term='equity',variance=ve,share=ve/total),dict(term='cross_twice_covariance',variance=cross,share=cross/total)]
    save(pd.DataFrame(component),'真实数据_等权代理方差分解')
    ftrain=factors[split=='train'];vf=float(np.var(ftrain,ddof=1));B=float(w@beta)
    factor_terms=[dict(root=n,weighted_beta=w[i]*beta[i],factor_variance_contribution=float(w[i]*beta[i]*B*vf),share_of_total_variance=float(w[i]*beta[i]*B*vf/total)) for i,n in enumerate(NAMES)]
    save(pd.DataFrame(factor_terms),'真实数据_等权代理共同因子方差贡献')
    a=train[:,:2].mean(axis=1);b0=train[:,2:].mean(axis=1);h=-np.cov(a,b0,ddof=1)[0,1]/np.var(b0,ddof=1)
    report=dict(train_complete_weeks=len(train),validation_weeks=int(sum(split=='validation')),test_weeks=int(sum(split=='test')),excluded_training_dates=[str(x.date()) for x in wide[wide.isna().any(axis=1)].index.get_level_values('entry_date')],factor_singular_values=s.tolist(),regression_pairs=len(fit),cross_market_hedge_coefficient=float(h),hedge_variance_before=float(np.var(a,ddof=1)),hedge_variance_after=float(np.var(a+h*b0,ddof=1)),warnings=['post-match conditional proxies, not entry-fixed portfolios','no tradeable net returns','slopes are realized cross-sectional projections, not identified risk premia'])
    (OUT/'真实数据_运行摘要.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

def simulation():
    rng=np.random.default_rng(20261222)
    # Explicitly artificial weekly returns of 4 fully funded generic assets, zero risk-free.
    mu=np.array([.0010,.0008,.0012,.0011]);vol=np.array([.018,.015,.022,.017])
    corr=np.array([[1,.65,.25,.20],[.65,1,.20,.25],[.25,.20,1,.45],[.20,.25,.45,1]])
    cov=np.outer(vol,vol)*corr
    if np.linalg.eigvalsh(cov).min()<=0:raise ValueError('simulation covariance not positive')
    returns=rng.multivariate_normal(mu,cov,156);train=returns[:104];test=returns[104:];grid=simplex();gi=grid[(grid[:,2:]==0).all(axis=1)]
    S=np.cov(train,rowvar=False,ddof=1);T=np.diag(np.diag(S));m=train.mean(0);out=[];weights=[];fr=[]
    for gamma in [0.,.5,1.]:
        C=(1-gamma)*S+gamma*T
        for u,G in [('index_like_only',gi),('both_markets',grid)]:
            var=np.einsum('ij,jk,ik->i',G,C,G);w=G[np.argmin(var)]
            for i,x in enumerate(w):weights.append(dict(gamma=gamma,universe=u,asset=f'artificial_{i+1}',weight=x))
            for part,R in [('train',train),('test',test)]:
                r=R@w;sd=float(r.std(ddof=1));mean=float(r.mean())
                out.append(dict(gamma=gamma,universe=u,split=part,weeks=len(r),mean_weekly=mean,sd_weekly=sd,annualized_sharpe_zero_rf=mean/sd*np.sqrt(52),assumption='synthetic gross, zero rates and costs, fixed weekly target weights'))
            for p,v in zip(G,np.sqrt(var)):fr.append(dict(gamma=gamma,universe=u,estimated_sd=v,estimated_mean=float(p@m)))
    save(pd.DataFrame(out),'模拟_组合及夏普');save(pd.DataFrame(weights),'模拟_组合权重');save(pd.DataFrame(fr),'模拟_可行均值方差点')
    rr=pd.DataFrame(returns,columns=[f'artificial_{i+1}' for i in range(4)]);rr.insert(0,'week',np.arange(1,157));rr['split']=np.where(rr.week<=104,'train','test');save(rr,'模拟_完整周收益输入')
    ff=pd.DataFrame(fr);env=grid_frontier(ff);save(env,'模拟_网格有效前沿')
    svg_frontier([(u,ff[(ff.gamma==.5)&(ff.universe==u)][['estimated_sd','estimated_mean']].to_numpy()) for u in ['index_like_only','both_markets']],FIG/'模拟_仅教学_可行集.svg','SYNTHETIC teaching data: feasible set, gamma=0.5')
    svg_frontier([(u,env[(env.gamma==.5)&(env.universe==u)][['estimated_sd','estimated_mean']].to_numpy()) for u in ['index_like_only','both_markets']],FIG/'模拟_仅教学_离散有效前沿.svg','SYNTHETIC teaching data: grid frontier, gamma=0.5')
    # Simulated-only asymptotic Wald demonstration, unrestricted spanning null.
    X=np.column_stack([np.ones(len(test)),test[:,:2]]);Y=test[:,2:];B=np.linalg.lstsq(X,Y,rcond=None)[0];E=Y-X@B
    sigma=E.T@E/(len(test)-X.shape[1]);omega=np.kron(sigma,np.linalg.inv(X.T@X));vec=B.reshape(-1,order='F')
    restriction=np.zeros((4,6));target=np.array([0.,1.,0.,1.])
    for j in range(2):restriction[2*j,3*j]=1;restriction[2*j+1,3*j+1:3*j+3]=1
    delta=restriction@vec-target;wald=float(delta@np.linalg.solve(restriction@omega@restriction.T,delta))
    pvalue=float(np.exp(-wald/2)*(1+wald/2)) # chi-square with 4 degrees of freedom
    save(pd.DataFrame([dict(data='synthetic_only',n=len(test),wald=wald,asymptotic_df=4,asymptotic_p=pvalue,assumptions='i.i.d. normal residuals, unrestricted benchmark portfolios; no finite-sample correction')]),'模拟_无约束张成Wald示范')

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    real_experiment();simulation();print('Finished:',OUT)

if __name__=='__main__':main()
