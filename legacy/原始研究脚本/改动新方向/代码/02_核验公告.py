import os
from pathlib import Path
import pandas as pd, requests, concurrent.futures,re,json,sys
from bs4 import BeautifulSoup
sys.stdout.reconfigure(encoding='utf-8')
p=Path(os.environ['RESEARCH_PROJECT_ROOT'])/'改动新方向'
e=pd.read_csv(p/'_材料核对/FOMC_2016_2023_事件初核.csv');e=e[(e.Unscheduled==0)&e.MPS_ORTH.notna()]
def get(d):
    key=d.replace('-',''); url=f'https://www.federalreserve.gov/newsevents/pressreleases/monetary{key}a.htm'
    try:
        r=requests.get(url,timeout=35);s=BeautifulSoup(r.content,'html.parser').get_text(' ',strip=True)
        at=re.search(r'For release at.{0,100}',s,re.I)
        return {'date':d,'url':url,'status':r.status_code,'release':at.group(0) if at else '', 'title_fomc':'FOMC' in s or 'Federal Open Market Committee' in s}
    except Exception as ex:return {'date':d,'url':url,'status':str(ex),'release':''}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex: rows=list(ex.map(get,e.Date))
pd.DataFrame(rows).to_csv(p/'数据处理/官方公告日期核验.csv',index=False,encoding='utf-8-sig'); print(pd.DataFrame(rows).to_string(index=False))
