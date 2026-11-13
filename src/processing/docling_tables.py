"""Docling 표 구조 검사 (전처리와 analysis/full_parse/auto_checks.py가 함께 씀).

열 밀림: 표 칸에는 PDF 좌표가 있다. 열마다 머리 칸의 가로 범위를 기준으로 삼고(없으면 숫자 칸 중앙값),
  본문 칸의 가운데가 자기 열 범위 밖이면서 다른 열의 머리 칸 범위 안에 있으면 의심으로 센다.
표 뭉침: 칸 하나에 구별되는 숫자가 8개 이상이면 표가 칸 하나로 뭉친 것으로 본다(열이 1개라 열 밀림으로는 안 잡힘).
검증 기록은 analysis/full_parse/README.md 참고.
"""
import re
import statistics

# 구별되는 숫자: 소수점이나 천 단위 쉼표가 있는 숫자 (7.7, -17.9%, 1,323). 정수는 우연히 겹치기 쉬워 뺀다
NUM = re.compile(r'[-+(]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?\)?|[-+(]?\d+\.\d+%?\)?')


def squash(s):
    s = re.sub(r'<br\s*/?>', ' ', s, flags=re.I).replace('**', '')
    s = s.replace('−', '-').replace('–', '-')
    return re.sub(r'\s+', '', s)


def column_shift(doc):
    """Docling 문서 dict → 표마다 {table, numeric_cells, suspect: [...], collapsed: bool}"""
    res = []
    for ti, t in enumerate(doc.get('tables', [])):
        tc = [c for c in t['data']['table_cells'] if c.get('bbox') and c['text'].strip()
              and c['end_col_offset_idx'] - c['start_col_offset_idx'] == 1]
        span = {}
        for c in tc:
            if c.get('column_header'):
                j = c['start_col_offset_idx']
                l, r = c['bbox']['l'], c['bbox']['r']
                span[j] = (min(span[j][0], l), max(span[j][1], r)) if j in span else (l, r)
        body = [c for c in tc if not c.get('column_header')]
        # 열 안의 칸들로만 기준을 잡으면, 한 열에 밀려 들어온 칸만 있을 때 서로 일관돼 보여 놓친다 → 머리 칸 우선
        for j in {c['start_col_offset_idx'] for c in body} - set(span):
            cs = [c for c in body if c['start_col_offset_idx'] == j and NUM.fullmatch(squash(c['text']))]
            if len(cs) >= 3:
                span[j] = (statistics.median(c['bbox']['l'] for c in cs), statistics.median(c['bbox']['r'] for c in cs))
        bad, checked = [], 0
        for c in body:
            j = c['start_col_offset_idx']
            if j not in span:
                continue
            checked += 1
            x = (c['bbox']['l'] + c['bbox']['r']) / 2
            l, r = span[j]
            if l - 2 <= x <= r + 2:
                continue
            others = [k for k, (ol, orr) in span.items() if k != j and ol - 2 <= x <= orr + 2]
            if others:
                bad.append({'table': ti, 'page': t['prov'][0]['page_no'] if t.get('prov') else None,
                            'row': c['start_row_offset_idx'], 'col': j, 'looks_like_col': others[0], 'text': c['text'][:40]})
        most = max((len(NUM.findall(c['text'])) for c in t['data']['table_cells']), default=0)
        res.append({'table': ti, 'numeric_cells': checked, 'suspect': bad, 'collapsed': most >= 8})
    return res
