import os
from pathlib import Path
import pandas as pd,numpy as np,statsmodels.api as sm,json,sys
sys.stdout.reconfigure(encoding='utf-8')
p=Path(os.environ['RESEARCH_PROJECT_ROOT'])/'改动新方向';d=pd.read_csv(p/'结果表/基准事件样本.csv',parse_dates=['date']).set_index('date')
out=[]
def fit(a,label,z='z',y='dq'):
    m=sm.OLS(a[y],sm.add_constant(a[[z,'pre_q','rv']])).fit(cov_type='HC3',use_t=True);ci=m.conf_int().loc[z]
    out.append(dict(spec=label,n=len(a),coef=m.params[z],se=m.bse[z],p=m.pvalues[z],lo=ci.iloc[0],hi=ci.iloc[1]))
c=pd.read_csv(p/'_材料核对/FRBSF_网页图表冲击单位对照.csv',parse_dates=['Date']).set_index('Date')
a=d.join(c[['Orthogonalized Surprise']]).dropna();a['chart_z']=(a['Orthogonalized Surprise']-a['Orthogonalized Surprise'].mean())/a['Orthogonalized Surprise'].std();fit(a,'网页图表序列同事件',z='chart_z')
# 已核对的大幅变化案例及官方记录；为事后诊断，不能替代全样本财报日历。
earn=[('AAPL','2016-01-26','2016-01-27','https://www.apple.com/newsroom/2016/01/26Apple-Reports-Record-First-Quarter-Results/'),('AAPL','2018-05-01','2018-05-02','https://www.apple.com/in/newsroom/2018/05/apple-reports-second-quarter-results/'),('TSLA','2018-08-01','2018-08-01','https://www.sec.gov/Archives/edgar/data/1318605/000156459018018490/tsla-8k_20180801.htm'),('AAPL','2021-04-28','2021-04-28','https://www.apple.com/ae/newsroom/2021/04/apple-reports-second-quarter-results/')]
pd.DataFrame(earn,columns=['symbol','earnings_date','event_date','source']).to_csv(p/'数据处理/已核对财报重叠案例.csv',index=False,encoding='utf-8-sig')
fit(d[~d.index.isin(pd.to_datetime([x[2] for x in earn]))],'剔除四次已核对重叠事件')
fit(d[d.index.year<=2019],'2016至2019');fit(d[d.index.year>=2021],'2021至2023')
# 绝对冲击探索不是事前主检验，与有符号线性效应不同。
a=d.copy();a['abs_z']=a.z.abs();fit(a,'绝对标准化冲击_探索',z='abs_z')
pd.DataFrame(out).to_csv(p/'结果表/补充估计.csv',index=False,encoding='utf-8-sig')
# 独立复算一个事件，以直接的合约行平均校验看涨/看跌平衡聚合。
raw=pd.read_csv(p/'数据处理/AAPL_事件窗口原始字段.csv.gz');b=raw[raw.QUOTE_DATE=='2023-01-31'].copy();f=raw[raw.QUOTE_DATE=='2023-02-01'].copy()
for frame in [b,f]:
    for col in ['UNDERLYING_LAST','STRIKE','C_BID','C_ASK','P_BID','P_ASK']:frame[col]=pd.to_numeric(frame[col],errors='coerce')
b['dte']=(pd.to_datetime(b.EXPIRE_DATE)-pd.to_datetime(b.QUOTE_DATE)).dt.days;b=b[b.dte.between(30,90)&(b.STRIKE/b.UNDERLYING_LAST).between(.9,1.1)]
v=[]
for cp in ['C','P']:
    q=b[(b[f'{cp}_BID']>0)&(b[f'{cp}_ASK']>=b[f'{cp}_BID'])&((b[f'{cp}_ASK']+b[f'{cp}_BID'])/2>=.5)].merge(f,on=['EXPIRE_DATE','STRIKE'],suffixes=('_b','_f'))
    q=q[(q[f'{cp}_BID_f']>0)&(q[f'{cp}_ASK_f']>=q[f'{cp}_BID_f'])]
    v.append((10000*((q[f'{cp}_ASK_f']-q[f'{cp}_BID_f'])-(q[f'{cp}_ASK_b']-q[f'{cp}_BID_b']))/q.UNDERLYING_LAST_b).mean())
r=pd.read_csv(p/'数据处理/全部事件结果.csv');expected=r[(r.symbol=='AAPL')&(r.date=='2023-02-01')&(r.window=='h0')&(r.premium==.5)].dq.iloc[0]
assert abs(np.mean(v)-expected)<1e-10
assert d.index.is_unique and len(d)==57
check={'replication_AAPL_20230201':float(np.mean(v)),'script_value':float(expected),'chart_corr_actual':float(d.z.corr((d.join(c)['Orthogonalized Surprise']))),'min_candidate':int(r[(r.window=='h0')&(r.premium==.5)].n.min())}
(p/'结果表/复核记录.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8');print(pd.DataFrame(out).to_string(index=False));print(check)
