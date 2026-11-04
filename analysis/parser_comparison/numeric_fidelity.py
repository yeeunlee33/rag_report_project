"""숫자 칸 무결성 검사: 출력 표의 숫자 칸이 원문 PDF 텍스트 레이어에 그대로 있는가. API 호출 없음.

정답 셀(74개)은 표본이라 놓치는 오류가 있다. 이 검사는 출력의 모든 표 칸을 본다.
  - 대상: 마크다운 표의 순수 숫자 칸(7.7, -17.9, (32.1), 4.3% 등). <br>로 묶인 칸은 값별로 나눔.
    글자가 섞인 칸(달력 '14 J&J 실적' 등)과 자동 열 이름(Col2)은 제외
  - 통과: 칸 내용(공백 제거)이 해당 페이지 텍스트 레이어(공백 제거)에 부분 문자열로 존재
  - 실패 = 원문에 없는 숫자 칸: 숫자가 깨졌거나(예: '7 7 .'), 단위·쉼표를 바꿨거나('1539십억원'),
    원문에 없는 값을 만든 경우
한계: 칸 위치(행·열)는 보지 않는다. 그건 score_cells.py가 본다.
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_cells import parse_tables, squash  # noqa: E402

HERE = Path(__file__).resolve().parent


def main(parsers):
    sel = json.loads((HERE / 'final_selection.json').read_text(encoding='utf-8'))
    res = {}
    for p in parsers:
        tot = bad = 0
        examples = []
        for s in sel:
            f = HERE / 'outputs' / p / f"{s['id']}.md"
            if not f.exists():
                continue
            page = squash(pymupdf.open(HERE / 'sample_pdfs' / f"{s['id']}.pdf")[0].get_text()).replace('‘', "'").replace('’', "'")
            for t in parse_tables(f.read_text(encoding='utf-8')):
                for row in t:
                    for cell in row:
                        # <br>로 한 칸에 묶인 값은 하나씩 나눠 검사
                        for c in re.split(r'<br\s*/?>', cell, flags=re.I):
                            sc = squash(c).replace('‘', "'").replace('’', "'")
                            # 순수 숫자 칸만: 7.7, -17.9, (32.1), 4.3%, 1,323,933 / 깨진 형태 '77.'도 여기 걸림
                            if not re.fullmatch(r'[-+(]?[\d,.]*\d[\d,.]*%?\.?\)?', sc):   # 끝 '.'은 Upstage식 깨짐('82%.') 포함용
                                continue
                            tot += 1
                            if sc not in page:
                                bad += 1
                                if len(examples) < 400:
                                    examples.append(f"{s['id']}: {c.strip()}")
        res[p] = {'numeric_cells': tot, 'not_in_source': bad, 'rate_ok': round(1 - bad / tot, 3) if tot else None,
                  'examples': examples}
    (HERE / 'outputs' / 'numeric_fidelity.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    for p, r in res.items():
        print(f"{p:12} 숫자 칸 {r['numeric_cells']:5}  원문에 없음 {r['not_in_source']:4}  무결성 {r['rate_ok']:.1%}")
        for e in sorted(set(r['examples']))[:14]:
            print('     ', e)


if __name__ == '__main__':
    main(sys.argv[1:] or ['pymupdf4llm', 'docling', 'upstage'])
