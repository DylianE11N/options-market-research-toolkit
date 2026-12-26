"""列出压缩包文件，提取2023年1—3月，3月用于2月底仓位的退出配对。"""
from pathlib import Path, PurePosixPath
import csv
import re
import py7zr

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[1]/'数据'/'OptionsDX'
PILOT=ROOT/'试运行_2023年1至2月'/'输入文件'
PILOT.mkdir(parents=True,exist_ok=True)
rows=[]
for p in sorted(SOURCE.rglob('*.7z')):
    symbol,year=p.relative_to(SOURCE).parts[:2]
    with py7zr.SevenZipFile(p,'r') as z:
        for item in z.list():
            if item.is_directory:continue
            name=item.filename
            safe=PurePosixPath(name)
            if safe.is_absolute() or '..' in safe.parts or len(safe.parts)!=1:
                raise ValueError(f'Unexpected archive member path: {name}')
            m=re.fullmatch(r'([a-z]+)_eod_(\d{6})\.txt',name.lower())
            rows.append({'symbol':symbol,'year':year,'archive':str(p.relative_to(SOURCE)),
                         'member':name,'month':m.group(2) if m else '',
                         'size':item.uncompressed,'crc32':item.crc32})
            if m and (m.group(1).upper()!=symbol or m.group(2)[:4]!=year):
                raise ValueError(f'Archive identity mismatch: {p} {name}')
        targets=[i.filename for i in z.list() if not i.is_directory and
                 re.fullmatch(fr'{symbol.lower()}_eod_20230[123]\.txt',i.filename.lower())]
        if year=='2023' and targets:
            z.extract(path=PILOT,targets=targets)
manifest=ROOT/'压缩包与月份清单.csv'
with manifest.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
from collections import Counter
counts=Counter((x['symbol'],x['month']) for x in rows if x['month'])
expected={(s,f'{y}{m:02d}') for s in ['SPX','AAPL','NVDA','TSLA'] for y in range(2016,2024) for m in range(1,13)}
print('archives',len(list(SOURCE.rglob('*.7z'))),'members',len(rows),'missing',sorted(expected-set(counts)))
print('overlapping members',[(k,v) for k,v in counts.items() if v>1])
print('pilot files',[p.name for p in sorted(PILOT.glob('*.txt'))])
