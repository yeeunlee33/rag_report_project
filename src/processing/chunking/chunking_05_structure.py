"""chunking_05_structure.py
전략 5: Docling 블록 기반 구조 청킹 (표를 살린 새 파이프라인용)

입력은 src/processing/cleaner_docling.py의 출력(data/clean_docling/reports.jsonl)이다.
리포트마다 블록 목록(heading / text / table / chart, 쪽 번호, 소속 제목 section, 표 캡션·출처)이 있다.

기존 chunking_03_hybrid(길이·semantic 기반)와 다른 점
  - 자르는 위치를 문서 구조로 정한다: 제목 경계, 표 경계, (큰 표는) 행 경계.
  - 표는 문단과 섞지 않는다. 최대 길이를 넘으면 행 단위로 나누고 조각마다 머리줄을 다시 붙인다.
  - 청크 앞에 문맥 머리말 [증권사 | 날짜 | 제목 | 섹션 | 캡션]을 붙인다(header=True).
    표 조각에는 증권사·회사명이 없어, 질문의 '하나증권 2026년 …' 같은 단서와 맞출 글자가 없기 때문이다.
  - 청크마다 쪽 번호와 블록 종류를 남긴다.

규칙
  1. 제목(heading)이 나오면 지금까지 모은 문단을 청크로 내보낸다.
     단, 모은 글이 MIN_CHARS 미만이면 이어 붙인다. Docling은 그래프 제목('복합정제마진 추이')도 heading으로
     분류해서, 제목마다 끊으면 50자짜리 청크가 많이 생긴다.
  2. 문단·차트는 같은 청크에 max_chars까지 합친다. 한 블록이 max_chars보다 길면 문장 경계로 나눈다.
  3. 표는 따로 청크로 만든다(캡션 + 표 + 출처). 바로 앞에 모아 둔 글이 제목뿐이면 표 청크 앞에 붙인다.
     max_chars를 넘는 마크다운 표는 행 단위로 나누고 머리줄(첫 행 + 구분선)을 반복한다.
     구조 불확실 표(원문 줄 텍스트)는 머리줄이 없으므로 줄 단위로 나눈다.

비교용 변형 (eval/testset_v2/eval_chunking.py)
  R600           : 블록을 이어 붙인 글을 600자 recursive로 자름(기존 방식, 구조 무시)
  S800           : 구조 청킹, 최대 800자, 머리말 있음
  S2000          : 구조 청킹, 최대 2000자, 머리말 있음
  S800-noheader  : S800에서 머리말만 뺌
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / 'data/clean_docling/reports.jsonl'
MIN_CHARS = 200
SENT_END = re.compile(r'(?<=[다요음임됨함]\.)\s+|(?<=[.!?])\s+(?=[가-힣A-Z\[(\-•·])')
RECURSIVE_SEPARATORS = ["\n\n\n", "\n\n", "\n", "다.\n", "습니다.\n", "한다.\n", ". ", "다. ", "습니다. ", " ", ""]

VARIANTS = {
    'R600': {'kind': 'recursive', 'size': 600, 'overlap': 90},
    'S800': {'kind': 'structure', 'max_chars': 800, 'header': True},
    'S2000': {'kind': 'structure', 'max_chars': 2000, 'header': True},
    'S800-noheader': {'kind': 'structure', 'max_chars': 800, 'header': False},
}


def load_reports(path=CLEAN):
    return [r for r in (json.loads(l) for l in open(path, encoding='utf-8')) if not r.get('duplicate_of')]


def render(b):
    """블록을 글자로: 캡션 + 본문 + 출처"""
    return '\n'.join(x for x in (b.get('caption', ''), b['text'], b.get('source', '')) if x)


def _split_long_text(text, max_chars):
    """max_chars보다 긴 문단을 문장 경계로 나눈다. 문장 하나가 더 길면 그대로 자른다."""
    parts, cur = [], ''
    for s in SENT_END.split(text):
        while len(s) > max_chars:
            if cur:
                parts.append(cur)
                cur = ''
            parts.append(s[:max_chars])
            s = s[max_chars:]
        if cur and len(cur) + 1 + len(s) > max_chars:
            parts.append(cur)
            cur = s
        else:
            cur = f'{cur} {s}' if cur else s
    if cur:
        parts.append(cur)
    return parts


def _split_table(b, max_chars):
    """표 블록 → 조각 목록. 마크다운 표는 행 단위로 나누고 머리줄을 반복한다."""
    cap, src = b.get('caption', ''), b.get('source', '')
    lines = b['text'].split('\n')
    is_md = len(lines) >= 2 and lines[0].startswith('|') and lines[1].startswith('|-')
    head = lines[:2] if is_md else []
    body = lines[2:] if is_md else lines
    fixed = len(cap) + len(src) + sum(len(h) + 1 for h in head) + 2
    if len(render(b)) <= max_chars:
        return [render(b)]
    budget = max(max_chars - fixed, 200)  # 머리줄이 아주 길면 조각이 max_chars를 넘을 수 있다(머리줄은 자르지 않음)
    pieces, cur = [], []
    for ln in body:
        while len(ln) > budget:          # 한 행이 예산보다 길면 그 행만 잘라 낸다
            if cur:
                pieces.append(cur)
                cur = []
            pieces.append([ln[:budget]])
            ln = ln[budget:]
        if cur and sum(len(x) + 1 for x in cur) + len(ln) > budget:
            pieces.append(cur)
            cur = []
        cur.append(ln)
    if cur:
        pieces.append(cur)
    n = len(pieces)
    out = []
    for i, p in enumerate(pieces, 1):
        tag = f' ({i}/{n})' if n > 1 else ''
        out.append('\n'.join(x for x in ([cap + tag if cap else (f'(표 {i}/{n})' if n > 1 else '')] + head + p + [src]) if x))
    return out


def _header(r, section, caption=''):
    parts = [r.get('source_firm') or '', r.get('report_date') or '', (r.get('title') or '').strip()]
    if section:
        parts.append(f'섹션: {section}')
    if caption:
        parts.append(f'표/그림: {caption}')
    return '[' + ' | '.join(p for p in parts if p) + ']'


def chunk_report_structure(r, max_chars=800, header=True):
    """리포트 1개 → 청크 dict 목록"""
    chunks = []
    buf, buf_pages, buf_types, buf_section = [], [], [], ''

    def emit(text, pages, types, section, caption=''):
        if not text.strip():
            return
        body = text.strip()
        embed = f'{_header(r, section, caption)}\n{body}' if header else body
        chunks.append({'text': embed, 'body': body, 'page_start': min(pages), 'page_end': max(pages),
                       'block_types': sorted(set(types)), 'section': section})

    def flush():
        nonlocal buf, buf_pages, buf_types
        if buf and any(t != 'heading' for t in buf_types):
            emit('\n'.join(buf), buf_pages, buf_types, buf_section)
            buf, buf_pages, buf_types = [], [], []

    for b in r['blocks']:
        t, txt = b['type'], render(b)
        if t == 'heading':
            if sum(len(x) for x in buf) >= MIN_CHARS:
                flush()
            if not buf:
                buf_section = b['section'] or txt
            buf.append(txt)
            buf_pages.append(b['page'])
            buf_types.append(t)
        elif t == 'table':
            flush()
            lead = '\n'.join(buf)          # 남은 것이 제목뿐이면 표 앞에 붙인다
            lead_pages = buf_pages
            buf, buf_pages, buf_types = [], [], []
            pieces = _split_table(b, max_chars - len(lead) - 1 if lead else max_chars)
            for k, p in enumerate(pieces):
                emit(f'{lead}\n{p}' if lead and k == 0 else p, [b['page']] + (lead_pages if k == 0 else []),
                     ['table'] + (['heading'] if lead and k == 0 else []), b['section'], b.get('caption', ''))
        else:  # text, chart
            if not buf:
                buf_section = b['section']
            parts = _split_long_text(txt, max_chars) if len(txt) > max_chars else [txt]
            for p in parts:
                if buf and sum(len(x) + 1 for x in buf) + len(p) > max_chars:
                    flush()
                    buf_section = b['section']
                buf.append(p)
                buf_pages.append(b['page'])
                buf_types.append(t)
    flush()
    if buf:  # 리포트 끝에 제목만 남은 경우
        emit('\n'.join(buf), buf_pages, buf_types, buf_section)
    return chunks


def chunk_report_recursive(r, size=600, overlap=90):
    """기존 방식: 블록을 이어 붙인 글을 길이 기준으로 자름(구조·쪽 번호 무시)"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, separators=RECURSIVE_SEPARATORS,
                                        length_function=len, is_separator_regex=False)
    text = '\n\n'.join(render(b) for b in r['blocks'])
    return [{'text': t, 'body': t, 'page_start': None, 'page_end': None, 'block_types': [], 'section': ''}
            for t in sp.split_text(text) if t.strip()]


META = ('filename', 'source_firm', 'report_date', 'sector', 'title', 'analyst', 'rating', 'target_price', 'report_type')


def chunk_reports(reports, variant='S800'):
    cfg = VARIANTS[variant]
    out = []
    for r in reports:
        if cfg['kind'] == 'recursive':
            cs = chunk_report_recursive(r, cfg['size'], cfg['overlap'])
        else:
            cs = chunk_report_structure(r, cfg['max_chars'], cfg['header'])
        for i, c in enumerate(cs):
            out.append({'chunk_id': f"{variant}:{r['filename']}:{i}", 'chunk_index': i, 'total_chunks': len(cs),
                        'strategy': f'chunking_05_structure/{variant}', **{k: r.get(k) for k in META}, **c})
    return out


if __name__ == '__main__':
    import statistics
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    reports = load_reports()
    for v in VARIANTS:
        cs = chunk_reports(reports, v)
        n = [len(c['text']) for c in cs]
        print(f'{v:14} 청크 {len(cs):6,}  평균 {statistics.mean(n):5.0f}자  중간 {statistics.median(n):5.0f}  최대 {max(n):5}  '
              f'합계 {sum(n):,}')
