"""셀 단위 정답(ground_truth_cells.json, 사람이 확정한 셀만)으로 파서 출력을 채점한다. API 호출 없음.

정답 셀 = (행 이름, 열 이름, 값). '>'는 계층(행: 병합 셀·들여쓰기, 열: 다단 머리행).

strict (행·열 일치) — 표 셀에 적용
  출력의 마크다운 표에서 다음을 모두 만족하는 칸이 있으면 정답:
  1. 행: 행 이름의 마지막 단계가 그 행의 한 칸과 같다(또는 한 칸에 전체 계층을 합쳐 썼다).
     상위 단계는 같은 표의 그 행 또는 위쪽 행에 있다.
     (병합 셀을 빈칸으로 두든 반복하든 통과시키기 위한 규칙)
  2. 열: 열 이름의 마지막 단계가 같은 열 위쪽 칸의 한 조각(' - ', 줄바꿈 기준)과 같다.
     상위 단계는 같은 열 위쪽 칸들 어딘가에 있다. (다단 머리행을 합치든 나누든 통과)
  3. 값: 그 칸의 값이 정답과 같다(공백 무시, 마이너스 기호 통일).
loose (값 존재) — 출력 어딘가에 값이 있으면 정답. 그래프·본문 셀은 loose만 의미가 있다.

한계: 표 제목으로 표를 구분하지 않는다(행·열 이름으로만 찾음). 상위 단계 조건이 느슨해 드물게 오답을 통과시킬 수 있다.
"""
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
NON_TABLE = {'graph_2', 'fixed_prose_numbers'}   # 표가 아닌 페이지: loose만 집계


def squash(s):
    s = re.sub(r'<br\s*/?>', ' ', s, flags=re.I).replace('**', '')
    s = s.replace('−', '-').replace('–', '-').replace('ㆍ', '·').replace('・', '·')   # 같은 모양의 다른 문자 통일
    return re.sub(r'\s+', '', s)


def segments(cell):
    parts = re.split(r'\s-\s|<br\s*/?>|\n', cell, flags=re.I)
    # Docling은 다단 머리행을 '사외이사 - 여부'처럼 ' - '로 잇는다 → 이은 형태도 같은 이름으로 인정
    return {squash(p) for p in parts if p.strip()} | {squash(cell), squash(re.sub(r'\s-\s', '', cell))}


class _HtmlTables(HTMLParser):
    """<table> → 2차원 칸 목록. rowspan/colspan으로 병합된 칸은 덮는 모든 자리에 같은 값을 반복해 넣는다
    (마크다운 표에서 병합 셀을 반복해 쓴 것과 같은 모양 → strict_hit 규칙을 그대로 적용)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self.stack = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'table':
            self.stack.append({'rows': [], 'span': {}, 'cell': None})
        elif not self.stack:
            return
        elif tag == 'tr':
            self.stack[-1]['rows'].append([])
        elif tag in ('td', 'th'):
            self.stack[-1]['cell'] = {'text': '', 'rs': int(a.get('rowspan') or 1), 'cs': int(a.get('colspan') or 1)}
        elif tag == 'br' and self.stack[-1]['cell'] is not None:
            self.stack[-1]['cell']['text'] += '<br>'

    def handle_data(self, data):
        if self.stack and self.stack[-1]['cell'] is not None:
            self.stack[-1]['cell']['text'] += data

    def handle_endtag(self, tag):
        if not self.stack:
            return
        t = self.stack[-1]
        if tag in ('td', 'th') and t['cell'] is not None:
            t['rows'][-1].append(t['cell'])
            t['cell'] = None
        elif tag == 'table':
            self.stack.pop()
            grid, span = [], {}   # span[(r, c)] = 위쪽 rowspan이 내려와 차지한 자리
            for r, cells in enumerate(t['rows']):
                row, c = [], 0
                for cell in cells:
                    while (r, c) in span:
                        row.append(span.pop((r, c)))
                        c += 1
                    text = re.sub(r'\s+', ' ', cell['text']).strip()
                    for k in range(cell['cs']):
                        row.append(text)
                        for d in range(1, cell['rs']):
                            span[(r + d, c + k)] = text
                    c += cell['cs']
                while (r, c) in span:
                    row.append(span.pop((r, c)))
                    c += 1
                grid.append(row)
            self.tables.append(grid)


def parse_tables(md):
    """마크다운 파이프 표 + HTML <table>(LlamaParse 출력 형식)을 모두 칸 목록으로 바꾼다."""
    h = _HtmlTables()
    h.feed(md)
    return _parse_pipe_tables(md) + h.tables


def _parse_pipe_tables(md):
    tables, cur = [], []
    for line in md.splitlines():
        if line.count('|') >= 2:
            if re.fullmatch(r'\|?(\s*:?-+:?\s*\|)+\s*', line.strip()):
                continue
            cur.append([c.strip() for c in line.strip().strip('|').split('|')])
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def strict_hit(tables, gt):
    rows = [r.strip() for r in gt['row'].split(' > ')]
    cols = [c.strip() for c in gt['col'].split(' > ')]
    val = squash(gt['value'])
    for t in tables:
        for i, row in enumerate(t):
            # 행 이름 칸: 마지막 단계와 같은 칸, 또는 상위 단계까지 한 칸에 합쳐 쓴 칸('주가수익율 (%) 3M')
            full = squash(''.join(rows))
            if not any(squash(rows[-1]) in segments(c) or squash(c) == full for c in row):
                continue
            above = [squash(c) for r in t[:i + 1] for c in r]
            if not all(any(squash(p) == a or squash(p) in a for a in above) for p in rows[:-1]):
                continue
            for j, cell in enumerate(row):
                if squash(cell) != val:
                    continue
                col_above = [r[j] for r in t[:i] if j < len(r)]
                if not any(squash(cols[-1]) in segments(c) for c in col_above):
                    continue
                joined = ''.join(squash(c) for c in col_above)
                if all(squash(p) in joined for p in cols[:-1]):
                    return True
    return False


def load_text(parser, cid):
    if parser == 'docling+pic':
        md = load_text('docling', cid)
        d = json.loads((HERE / 'outputs/docling' / f'{cid}.json').read_text(encoding='utf-8'))
        pic = [t['text'] for t in d['texts'] if t.get('parent', {}).get('$ref', '').startswith('#/pictures')]
        return md + '\n\n' + '\n'.join(pic)
    return (HERE / 'outputs' / parser / f'{cid}.md').read_text(encoding='utf-8')


def main(parsers):
    gt = json.loads((HERE / 'ground_truth_cells.json').read_text(encoding='utf-8'))
    results = {p: [] for p in parsers}
    for page in gt['pages']:
        cells = [c for c in page['cells'] if c['status'] == 'ok']
        for p in parsers:
            text = load_text(p, page['id'])
            tables = parse_tables(text)
            flat = squash(re.sub(r'<(?!br)[^>]+>', ' ', text))   # HTML 태그 제거(LlamaParse) 후 값 존재 확인
            for c in cells:
                results[p].append({'id': page['id'], 'row': c['row'], 'col': c['col'], 'value': c['value'],
                                   'table_cell': page['id'] not in NON_TABLE,
                                   'strict': page['id'] not in NON_TABLE and strict_hit(tables, c),
                                   'loose': squash(c['value']) in flat})
    summary = {}
    for p, rs in results.items():
        tab = [r for r in rs if r['table_cell']]
        non = [r for r in rs if not r['table_cell']]
        pages = {}
        for r in tab:
            pages.setdefault(r['id'], []).append(r['strict'])
        summary[p] = {'table_cells': len(tab), 'strict': sum(r['strict'] for r in tab),
                      'strict_rate': round(sum(r['strict'] for r in tab) / len(tab), 3),
                      'loose_table': sum(r['loose'] for r in tab),
                      'non_table_cells': len(non), 'loose_non_table': sum(r['loose'] for r in non),
                      'per_page_strict': {k: f'{sum(v)}/{len(v)}' for k, v in pages.items()}}
    (HERE / 'outputs' / 'cell_scores.json').write_text(
        json.dumps({'ground_truth': 'ground_truth_cells.json (status=ok)', 'summary': summary, 'cells': results},
                   ensure_ascii=False, indent=2), encoding='utf-8')
    return summary, results


if __name__ == '__main__':
    parsers = sys.argv[1:] or ['pymupdf4llm', 'docling', 'docling+pic']
    summary, results = main(parsers)
    ids = list(next(iter(summary.values()))['per_page_strict'])
    print(f"{'page':22}" + ''.join(f'{p:>14}' for p in parsers))
    for i in ids:
        print(f'{i:22}' + ''.join(f"{summary[p]['per_page_strict'][i]:>14}" for p in parsers))
    print(f"{'표 셀 strict':22}" + ''.join(f"{summary[p]['strict']}/{summary[p]['table_cells']} ({summary[p]['strict_rate']:.0%})".rjust(14) for p in parsers))
    print(f"{'표 셀 loose':22}" + ''.join(f"{summary[p]['loose_table']}/{summary[p]['table_cells']}".rjust(14) for p in parsers))
    print(f"{'그래프·본문 loose':22}" + ''.join(f"{summary[p]['loose_non_table']}/{summary[p]['non_table_cells']}".rjust(14) for p in parsers))
