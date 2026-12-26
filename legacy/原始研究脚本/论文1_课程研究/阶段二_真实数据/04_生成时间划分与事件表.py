"""Generate a provisional timeline from existing aggregate coverage; no prices used."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'2022H2_受限样本评估'
d=pd.read_csv(OUT/'2022H2_周度候选覆盖_汇总.csv',parse_dates=['entry_date','exit_date'])
a=d[['entry_date','exit_date']].drop_duplicates().sort_values('entry_date').reset_index(drop=True)
assert len(a)==26
a['early_close_affected']=a.entry_date.eq('2022-11-25')|a.exit_date.eq('2022-11-25')
a['tsla_split_crossing']=(a.entry_date<pd.Timestamp('2022-08-25'))&(a.exit_date>=pd.Timestamp('2022-08-25'))
a['status']='regular_candidate'
a.loc[a.early_close_affected,'status']='exclude_early_close_candidate'
idx=a.index[~a.early_close_affected]
labels=['train']*14+['embargo']+['validation']*4+['embargo']+['test']*4
assert len(idx)==len(labels)
a['tentative_split']='not_used_early_close'
a.loc[idx,'tentative_split']=labels
assert (a.loc[a.tentative_split=='train','exit_date'].max()<a.loc[a.tentative_split=='validation','entry_date'].min())
assert (a.loc[a.tentative_split=='validation','exit_date'].max()<a.loc[a.tentative_split=='test','entry_date'].min())
a.to_csv(OUT/'2022H2_候选时间划分与事件.csv',index=False,encoding='utf-8-sig')
print(a.groupby('tentative_split').agg(weeks=('entry_date','size'),first=('entry_date','min'),last=('entry_date','max')).to_string())
