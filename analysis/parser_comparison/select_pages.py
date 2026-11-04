"""파서 비교용 표본 페이지 후보 탐색 (API 호출 없음, 기존 데이터 읽기 전용).

입력
  - data/loader_metadata/reports_cache.json   : PyMuPDF4LLM 추출 캐시 (pdf_path 포함)
  - analysis/preprocessing_audit/preserve_comparison/blocks.jsonl : B안 블록 결과
출력 (이 디렉터리에만 기록)
  - candidates.json / candidates.md : 유형별 후보 페이지, 위치 추정 점수
  - pages/<id>.png                 : 후보 페이지 렌더링 (검토용, 저해상도)

페이지 위치: 추출 캐시에는 페이지 번호가 없으므로, 표 블록의 고유 토큰이
PDF 각 페이지 텍스트 레이어에 얼마나 겹치는지로 추정한다(locate_score).
점수가 낮은 후보는 위치가 불확실하므로 최종 선정에서 제외한다.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CACHE = ROOT / 'data/loader_metadata/reports_cache.json'
BLOCKS = ROOT / 'analysis/preprocessing_audit/preserve_comparison/blocks.jsonl'

PER_TYPE = 6          # 유형별 후보 수
MIN_CHARS, MAX_CHARS = 300, 4000   # 너무 작거나(조각) 너무 큰(여러 쪽) 표 제외
MIN_LOCATE = 0.6      # 위치 추정 최소 겹침 비율
SEED = 42

BR = re.compile(r'<br\s*/?>', re.I)
SEP = re.compile(r'\|?(\s*:?-+:?\s*\|)+\s*')
YEAR = re.compile(r'\b20\d{2}[AEFP]?\b')
QUARTER = re.compile(r'\b[1-4]Q\d{0,2}[AEFP]?\b')
TOKEN = re.compile(r'[0-9][0-9,.]*[0-9]|[가-힣A-Za-z]{2,}')

# 이전 감사에서 원문과 대조한 고정 사례 (페이지 번호는 1부터)
FIXED = [
    ('fixed_lng_table', '260331_DS투자증권_조선_보냉재-LNG 시대의 교집합.pdf', 7, '한 셀에 뭉친 LNG 계약 표'),
    ('fixed_timeline_table', '260330_유안타증권_반도체_Semicon China 2026_ 중국의 공급 병목과 한', 8, '정책 연혁 표 (서술형 셀)'),
    ('fixed_graph_missing', '260415_SK증권_반도체_NAND 공급 부족 심화, 우리도 증설이 필요해.pdf', 2, '추출 누락 그래프 수치'),
    ('fixed_prose_numbers', '260423_하나증권_조선_데이터센터향 중속엔진 공급계약 확인.pdf', 1, '본문 수치'),
]

TYPE_LABEL = {
    'packed': '한 셀에 표 전체 (열 구분 불가)',
    'misaligned': '열별 <br> 개수 불일치',
    'aligned': '열별 <br> 정렬 (행 복원 후보)',
    'ok': '정상 표 (기준선)',
    'fin_multiheader': '연도×분기 다단 머리행 재무표',
    'graph': '그래프 캡션 + 수치 누락 의심',
}


def classify(raw):
    rows = [l for l in raw.splitlines() if l.count('|') >= 2 and not SEP.fullmatch(l.strip())]
    widths = {l.strip().strip('|').count('|') for l in rows}
    kinds = set()
    for l in rows:
        cells = [c for c in l.strip().strip('|').split('|')
                 if c.strip() and not re.fullmatch(r'Col\d+', c.strip())]
        brs = [len(BR.findall(c)) for c in cells]
        nz = [b for b in brs if b > 0]
        if not nz:
            kinds.add('clean')
        elif len(nz) == 1:
            kinds.add('packed')
        elif len(set(nz)) == 1:
            kinds.add('aligned')
        else:
            kinds.add('misaligned')
    if 'packed' in kinds:
        return 'packed'
    if 'misaligned' in kinds:
        return 'misaligned'
    if 'aligned' in kinds:
        return 'aligned'
    return 'irregular' if len(widths) > 1 else 'ok'


def tokens(text):
    text = BR.sub(' ', text).replace('|', ' ').replace('*', ' ')
    return {t for t in TOKEN.findall(text) if len(t) >= 2}


def locate(doc, raw):
    toks = tokens(raw)
    # 흔한 토큰(연도 등)에 끌려가지 않도록 길고 숫자가 섞인 토큰 위주로 최대 80개
    toks = sorted(toks, key=lambda t: (not any(ch.isdigit() for ch in t), -len(t)))[:80]
    if not toks:
        return None, 0.0
    best = (None, 0.0)
    for i, page in enumerate(doc):
        ptext = page.get_text()
        score = sum(t in ptext for t in toks) / len(toks)
        if score > best[1]:
            best = (i + 1, score)
    return best


def firm_round_robin(items, k, rng):
    by_firm = defaultdict(list)
    for it in items:
        by_firm[it['firm']].append(it)
    for v in by_firm.values():
        rng.shuffle(v)
    firms = sorted(by_firm)
    rng.shuffle(firms)
    picked = []
    while len(picked) < k and any(by_firm.values()):
        for f in firms:
            if by_firm[f] and len(picked) < k:
                picked.append(by_firm[f].pop())
    return picked


def main():
    rng = random.Random(SEED)
    reports = {r['filename']: r for r in json.loads(CACHE.read_text(encoding='utf-8'))}
    pools = defaultdict(list)
    for line in BLOCKS.open(encoding='utf-8'):
        res = json.loads(line)
        fn = res['filename']
        rep = reports[fn]
        blocks = res['blocks']
        for bi, b in enumerate(blocks):
            base = {'filename': fn, 'firm': rep['source_firm'], 'sector': rep['sector'],
                    'line_start': b['source_line_start'], 'chars': len(b['text'])}
            if b['kind'] == 'table' and MIN_CHARS <= len(b['text']) <= MAX_CHARS:
                t = classify(b['raw_text'])
                if t in TYPE_LABEL:
                    pools[t].append({**base, 'raw': b['raw_text']})
                if len(YEAR.findall(b['raw_text'])) >= 3 and len(QUARTER.findall(b['raw_text'])) >= 4:
                    pools['fin_multiheader'].append({**base, 'raw': b['raw_text']})
            elif b['kind'] == 'visual_context' and re.search(r'추이|전망', b['text']):
                pools['graph'].append({**base, 'raw': b['raw_text']})

    fixed_files = {f[1] for f in FIXED}
    candidates = []
    for t in TYPE_LABEL:
        pool = [p for p in pools[t] if not any(p['filename'].startswith(ff) for ff in fixed_files)]
        picked = firm_round_robin(pool, PER_TYPE * 3, rng)   # 위치 추정 실패 대비 여유분
        n = 0
        for p in picked:
            if n >= PER_TYPE:
                break
            doc = pymupdf.open(reports[p['filename']]['pdf_path'])
            if t == 'graph':
                page, score = locate_caption(doc, p['raw'])
            else:
                page, score = locate(doc, p['raw'])
            if page is None or score < MIN_LOCATE:
                continue
            extra = {}
            if t == 'graph':
                extra = graph_missing(doc[page - 1], reports[p['filename']]['full_text'])
                if extra['page_numbers'] < 8 or extra['missing_ratio'] < 0.3:
                    continue   # 수치가 거의 없거나 대부분 추출된 그래프는 제외
            n += 1
            candidates.append({'id': f'{t}_{n}', 'type': t, 'type_label': TYPE_LABEL[t],
                               'filename': p['filename'], 'firm': p['firm'], 'sector': p['sector'],
                               'page': page, 'locate_score': round(score, 2), 'block_chars': p['chars'],
                               'line_start': p['line_start'], 'preview': p['raw'][:300], **extra})
            render(doc, page, f'{t}_{n}')

    for cid, prefix, page, label in FIXED:
        fn = next(f for f in reports if f.startswith(prefix))
        doc = pymupdf.open(reports[fn]['pdf_path'])
        candidates.append({'id': cid, 'type': 'fixed', 'type_label': label, 'filename': fn,
                           'firm': reports[fn]['source_firm'], 'sector': reports[fn]['sector'],
                           'page': page, 'locate_score': None, 'preview': doc[page - 1].get_text()[:300]})
        render(doc, page, cid)

    (OUT / 'candidates.json').write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding='utf-8')
    write_md(candidates, {t: len(pools[t]) for t in TYPE_LABEL})
    print(f'{len(candidates)} candidates written')
    for c in candidates:
        print(c['id'], c['firm'], c['page'], c['locate_score'], c.get('missing_ratio', ''))


def locate_caption(doc, raw):
    cap = re.sub(r'[#*\s]+', '', raw)[:40]
    if len(cap) < 4:
        return None, 0.0
    for i, page in enumerate(doc):
        if cap in re.sub(r'\s+', '', page.get_text()):
            return i + 1, 1.0
    return None, 0.0


def graph_missing(page, full_text):
    nums = {n for n in re.findall(r'\d[\d,]*\.?\d*', page.get_text()) if len(n.replace(',', '')) >= 3}
    missing = [n for n in nums if n not in full_text]
    return {'page_numbers': len(nums), 'missing_ratio': round(len(missing) / len(nums), 2) if nums else 0.0,
            'missing_examples': sorted(missing)[:10]}


def render(doc, page, name):
    (OUT / 'pages').mkdir(exist_ok=True)
    doc[page - 1].get_pixmap(dpi=70).save(OUT / 'pages' / f'{name}.png')


def write_md(cands, pool_sizes):
    lines = ['# 파서 비교 표본 후보', '',
             '`select_pages.py`가 생성. 유형별 후보 중 최종 표본을 사람이 이미지로 확인해 고른다.', '',
             '| 유형 | 풀 크기 |', '|---|---:|']
    lines += [f'| {TYPE_LABEL[t]} | {n} |' for t, n in pool_sizes.items()]
    lines += ['', '| id | 유형 | 증권사 | 섹터 | 쪽 | 위치점수 | 비고 | 파일 |', '|---|---|---|---|---:|---:|---|---|']
    for c in cands:
        note = f"누락 {c['missing_ratio']:.0%} / 숫자 {c['page_numbers']}" if 'missing_ratio' in c else ''
        lines.append(f"| {c['id']} | {c['type_label']} | {c['firm']} | {c['sector']} | {c['page']} | "
                     f"{c['locate_score'] if c['locate_score'] is not None else '고정'} | {note} | {c['filename']} |")
    (OUT / 'candidates.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
