"""정답 없이 전체 페이지에 돌릴 수 있는 자동 검사. API 호출 없음. 프로젝트 .venv에서 실행.

검사 1. 숫자 보존율 (리포트 단위)
  원본 PDF 텍스트 레이어의 '구별되는 숫자'(소수점이나 천 단위 쉼표가 있는 숫자: 7.7, -17.9%, 1,323)가
  각 출력에 남아 있는 비율. 정수(쪽 번호, 연도 등)는 우연히 겹치기 쉬워 뺀다.
  비교 대상
    A_raw   : 현재 Loader 출력(PyMuPDF4LLM, reports_cache.json의 full_text)
    A_clean : 현재 전처리 후 텍스트(data/clean_text/clean_text.json) — 실제로 임베딩되는 A안
    docling : Docling 쪽별 마크다운 + 그래프 속 글자
  한계: 값이 있는지만 본다(위치는 안 봄). 같은 숫자가 여러 번 나오면 한 번만 센다.

검사 2. 열 밀림 의심 칸 (Docling 표)
  Docling 표 칸에는 PDF 좌표가 있다. 열마다 머리 칸의 가로 범위를 기준으로 삼고(없으면 숫자 칸 중앙값),
  본문 칸의 가운데가 자기 열 범위 밖이면서 **다른 열의 머리 칸 범위 안**에 있으면 '열 밀림 의심'으로 센다.
  목적은 사람이 볼 표를 골라내는 것(표 단위 신호)이다. 칸 수는 하한값이다:
    표본 13쪽에서 원전 표(밀린 칸 19개)는 7개를 잡았고, 나머지 12쪽은 오탐 0.
    더 느슨한 규칙(머리 칸과 전혀 안 겹치면 의심)은 원전 표 18/19를 잡지만, 키움 달력 표에서 오탐 22개가 나와 버렸다
    (좁은 가운데 정렬 머리 칸 '월' 아래 왼쪽 정렬 날짜 '13').
  한계: 병합 칸(col_span>1)은 뺀다. 행이 흩어지는 오류(IBK 표의 병합 행 머리)는 못 잡는다.

검사 3. 표 뭉침 (Docling 표)
  칸 하나에 구별되는 숫자가 8개 이상이면 표가 칸 하나로 뭉친 것으로 본다(전체 파싱에서 발견: 유안타 p61, 숫자 69개가 한 칸).
  열이 1개뿐이라 검사 2로는 안 잡힌다.

사용
  python auto_checks.py validate              # 표본 13쪽 Docling 출력으로 검사 2가 알려진 오류를 잡는지 확인
  python auto_checks.py pilot                 # 시험 운영 리포트 25개 → pilot_checks.json
  python auto_checks.py full                  # 전체 파싱 결과 → full_checks.json
"""
import json
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PARSED = ROOT / 'data/parsed_docling'
sys.path.insert(0, str(ROOT))
from src.processing.docling_tables import NUM, column_shift, squash  # noqa: E402  (검사 로직은 전처리와 공유)


def pdf_numbers(pdf_path):
    nums = set()
    for pg in pymupdf.open(pdf_path):
        nums |= {m.group().strip('()+') for m in NUM.finditer(pg.get_text())}
    return nums


def retention(nums, text):
    t = squash(text)
    kept = sum(1 for n in nums if squash(n) in t)
    return kept, len(nums)


def validate():
    pc = ROOT / 'analysis/parser_comparison'
    for f in sorted((pc / 'outputs/docling').glob('*.json')):
        if f.name == 'timing.json':
            continue
        r = column_shift(json.loads(f.read_text(encoding='utf-8')))
        n = sum(x['numeric_cells'] for x in r)
        s = [b for x in r for b in x['suspect']]
        print(f'{f.stem:22} 표 {len(r)}  검사 칸 {n:4}  열 밀림 의심 {len(s):3}', (s[:3] if s else ''))


def pilot():
    run(json.loads((HERE / 'pilot_reports.json').read_text(encoding='utf-8')), 'pilot_checks.json')


def full():
    run(None, 'full_checks.json')


def run(names, out):
    cache = {r['filename']: r for r in json.loads((ROOT / 'data/loader_metadata/reports_cache.json').read_text(encoding='utf-8'))}
    clean = {r['filename']: r['clean_text'] for r in json.loads((ROOT / 'data/clean_text/clean_text.json').read_text(encoding='utf-8'))}
    rows = []
    for pj in sorted(PARSED.glob('*.pages.json')):
        P = json.loads(pj.read_text(encoding='utf-8'))
        if names is not None and P['filename'] not in names:
            continue
        nums = pdf_numbers(P['pdf_path'])
        dtext = '\n'.join(p['markdown'] + '\n' + p['picture_text'] for p in P['pages'])
        doc = json.loads(pj.with_name(pj.name.replace('.pages.json', '.docling.json')).read_text(encoding='utf-8'))
        cs = column_shift(doc)
        rows.append({'filename': P['filename'], 'firm': cache[P['filename']]['source_firm'], 'pages': len(P['pages']),
                     'pdf_numbers': len(nums),
                     'kept': {'A_raw': retention(nums, cache[P['filename']]['full_text'])[0],
                              'A_clean': retention(nums, clean.get(P['filename'], ''))[0],
                              'docling': retention(nums, dtext)[0]},
                     'empty_pages': [p['page_num'] for p in P['pages'] if not p['markdown'].strip()],
                     'tables': len(cs), 'pictures': len(doc.get('pictures', [])),
                     'tables_flagged': sum(1 for x in cs if x['suspect']),
                     'tables_collapsed': sum(1 for x in cs if x['collapsed']),
                     'tables_uncertain': sum(1 for x in cs if x['suspect'] or x['collapsed']),
                     'table_numeric_cells': sum(x['numeric_cells'] for x in cs),
                     'column_shift_suspect': [b for x in cs for b in x['suspect']]})
    tot = sum(r['pdf_numbers'] for r in rows)
    print(f"리포트 {len(rows)}개, {sum(r['pages'] for r in rows)}쪽, 구별되는 숫자 {tot}개")
    for k in ['A_raw', 'A_clean', 'docling']:
        kept = sum(r['kept'][k] for r in rows)
        print(f'  숫자 보존율 {k:8} {kept / tot:.1%}  ({kept}/{tot})')
    ncell = sum(r['table_numeric_cells'] for r in rows)
    nsus = sum(len(r['column_shift_suspect']) for r in rows)
    print(f"  Docling 표 {sum(r['tables'] for r in rows)}개, 검사 칸 {ncell}, 열 밀림 의심 {nsus} ({nsus / max(ncell, 1):.2%})")
    print(f"  의심 칸이 있는 표 {sum(r['tables_flagged'] for r in rows)}개, 리포트 {sum(1 for r in rows if r['column_shift_suspect'])}개")
    print(f"  뭉친 표(칸 하나에 숫자 8개 이상) {sum(r['tables_collapsed'] for r in rows)}개, "
          f"리포트 {sum(1 for r in rows if r['tables_collapsed'])}개")
    print(f"  구조 불확실 표(의심 칸 또는 뭉침) {sum(r['tables_uncertain'] for r in rows)}개")
    print(f"  빈 쪽 {sum(len(r['empty_pages']) for r in rows)}개")
    print('  리포트별 (숫자 수 / A_raw / A_clean / docling 보존율 / 열 밀림 의심) — 최대 30개')
    for r in sorted(rows, key=lambda r: r['kept']['docling'] / max(r['pdf_numbers'], 1))[:30]:
        n = max(r['pdf_numbers'], 1)
        print(f"    {r['firm']:8} {r['pages']:3}쪽 {r['pdf_numbers']:5}  {r['kept']['A_raw'] / n:6.1%} {r['kept']['A_clean'] / n:6.1%} "
              f"{r['kept']['docling'] / n:6.1%}  {len(r['column_shift_suspect'])}")
    (HERE / out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    {'validate': validate, 'pilot': pilot, 'full': full}[sys.argv[1]]()
