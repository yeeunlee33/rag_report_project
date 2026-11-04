"""무료 파서 2개의 표본 결과를 정답 앵커로 비교 (API 호출 없음).

정답 앵커는 원문 이미지(또는 이전 감사)에서 읽고, 값의 존재만 PDF 텍스트 레이어로 확인했다(페이지당 1행 또는 핵심 수치).
(70dpi 이미지만 보고 44,408.0을 44,408.7로 잘못 적은 사례가 있어 텍스트 레이어 대조를 추가함)
  row     : 앵커 값이 모두 '각각 별도의 셀'로 '같은 표 행'에 있어야 통과 (행·열 관계 보존)
  present : 앵커 값이 출력 어딘가에 있으면 통과 (그래프·본문처럼 표 행이 아닌 경우)
앵커는 페이지당 일부 셀만 보므로 셀 정확도 전체를 대신하지 않는다.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARSERS = ['pymupdf4llm', 'docling', 'docling+pic']

ANCHORS = {
    'fixed_lng_table': ('row', ['Papua LNG', 'PNG', '2029', '5.6', '3.2', '57']),
    'packed_1': ('row', ['허경욱', '예']),
    'packed_2': ('row', ['#1,2', '1970~1983', '현대, 동아']),
    'misaligned_1': ('row', ['301,500', '177,000', '28,700', '47.88']),
    'misaligned_2': ('row', ['TOYOTA', '321,242', '20.3', '-0.2', '6.3']),
    'aligned_2': ('row', ['삼천당제약', '648,000', '152,004']),
    'fixed_timeline_table': ('present', ['Lattice', 'CFIUS']),
    'ok_2': ('row', ['글로벌', '1,351', '1,308', '-3.1', '272', '270']),
    'fin_multiheader_3': ('row', ['매출액', '44,408.0', '48,287.0', '46,721.0', '46,839.0']),
    'graph_1': ('row', ['순영업수익', '515.1', '605.6', '628.6', '691.4']),
    'graph_2': ('present', ['1,539', '-342', '-112', '-19', '-265', '-5']),
    'fixed_graph_missing': ('present', ['4,011', '3,987']),
    'fixed_prose_numbers': ('present', ['6,271', '684MW']),
}


def norm(s):
    s = re.sub(r'<[^>]+>', ' ', s).replace('**', '')
    return re.sub(r'\s+', ' ', s.replace('−', '-').replace('–', '-').replace(' ', ' ')).strip()


def cells(line):
    return [norm(c) for c in line.strip().strip('|').split('|')]


def check(md, mode, anchors):
    anchors = [norm(a) for a in anchors]
    if mode == 'present':
        flat = re.sub(r'\s', '', norm(md))
        hits = [a for a in anchors if re.sub(r'\s', '', a) in flat]
        return len(hits) / len(anchors), hits
    best = (0.0, [])
    for line in md.splitlines():
        if line.count('|') < 2:
            continue
        cs = set(cells(line))
        hits = [a for a in anchors if a in cs]
        if len(hits) / len(anchors) > best[0]:
            best = (len(hits) / len(anchors), hits)
    return best


def stats(md):
    lines = md.splitlines()
    return {'tables': sum(bool(re.fullmatch(r'\|?(\s*:?-+:?\s*\|)+\s*', l.strip())) for l in lines),
            'colN': len(re.findall(r'\bCol\d+\b', md)), 'br': len(re.findall(r'<br', md, re.I)),
            'chars': len(md)}


def load(p, cid):
    """docling+pic: 마크다운 + JSON에서 그림(picture) 내부로 분류된 텍스트(축·라벨·값)를 덧붙임."""
    if p != 'docling+pic':
        return (HERE / 'outputs' / p / f'{cid}.md').read_text(encoding='utf-8')
    md = load('docling', cid)
    d = json.loads((HERE / 'outputs/docling' / f'{cid}.json').read_text(encoding='utf-8'))
    pic = [t['text'] for t in d['texts'] if t.get('parent', {}).get('$ref', '').startswith('#/pictures')]
    return md + '\n\n' + '\n'.join(pic)


def main():
    rows, totals = [], {p: [] for p in PARSERS}
    timing = {p: json.loads((HERE / 'outputs' / p.split('+')[0] / 'timing.json').read_text(encoding='utf-8')) for p in PARSERS}
    for cid, (mode, anchors) in ANCHORS.items():
        row = {'id': cid, 'mode': mode, 'anchors': anchors}
        for p in PARSERS:
            md = load(p, cid)
            score, hits = check(md, mode, anchors)
            row[p] = {'score': round(score, 2), 'missing': [a for a in anchors if norm(a) not in hits],
                      'seconds': timing[p]['seconds'][cid], **stats(md)}
            totals[p].append(score)
        rows.append(row)
    summary = {p: {'mean_anchor_score': round(sum(v) / len(v), 3), 'pages_full_pass': sum(s == 1 for s in v),
                   'total_seconds': round(sum(timing[p]['seconds'].values()), 1)} for p, v in totals.items()}
    (HERE / 'outputs' / 'free_comparison.json').write_text(
        json.dumps({'summary': summary, 'pages': rows, 'versions': {p: {k: v for k, v in timing[p].items() if k != 'seconds'} for p in PARSERS}},
                   ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"{'id':22} {'mode':7} " + ' '.join(f'{p:>12}' for p in PARSERS) + '   표수(P/D) ColN(P/D) 초(P/D)')
    for r in rows:
        a, b, c = r['pymupdf4llm'], r['docling'], r['docling+pic']
        print(f"{r['id']:22} {r['mode']:7} {a['score']:12} {b['score']:12} {c['score']:12}   {a['tables']}/{b['tables']}  {a['colN']}/{b['colN']}  {a['seconds']}/{b['seconds']}"
              + (f"   D누락:{c['missing']}" if c['missing'] else ''))


if __name__ == '__main__':
    main()
