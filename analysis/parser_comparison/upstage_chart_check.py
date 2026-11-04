"""Upstage chart 요소(차트 인식 결과)의 값이 원문 텍스트 레이어에 있는지 확인. 단위 글자 제거 후 비교. API 호출 없음."""
import json,re,sys,pymupdf
from pathlib import Path
sys.path.insert(0,'analysis/parser_comparison')
from score_cells import parse_tables, squash
tot=bad=charts=0; per={}
for f in sorted(Path('analysis/parser_comparison/outputs/upstage').glob('*.raw.json')):
    cid=f.name.replace('.raw.json','')
    page=squash(pymupdf.open(f'analysis/parser_comparison/sample_pdfs/{cid}.pdf')[0].get_text())
    for e in json.load(open(f,encoding='utf-8'))['elements']:
        if e['category']!='chart': continue
        charts+=1
        for t in parse_tables(e['content'].get('markdown','')):
            for row in t[1:]:
                for c in row[1:]:
                    if not re.search(r'\d',c): continue
                    num=re.sub(r'[^\d.,\-()]','',squash(c))
                    ok = num in page
                    tot+=1; bad+= not ok; per.setdefault(cid,[0,0]); per[cid][0]+=1; per[cid][1]+= not ok
print('chart elements',charts,'value cells',tot,'not in source(after unit strip)',bad)
for k,v in per.items(): print(' ',k,f'{v[1]}/{v[0]}')
