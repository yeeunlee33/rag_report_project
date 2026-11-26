"""
cleaner_docling.py
Docling 파싱 결과(.docling.json) → 청킹용 블록 목록. 기존 cleaner.py(정규식으로 표까지 삭제)를 대체한다.

원칙
  1. 표와 숫자는 지우지 않는다.
  2. 규칙은 사람이 미리 적지 않고 데이터에서 찾는다(레이아웃 라벨, 리포트 간 반복 빈도).
  3. 지울 때는 이유를 남긴다(removed.jsonl).

처리
  0. 내용이 완전히 같은 리포트는 하나만 남긴다(날짜 빠른 쪽).
  1. Docling 읽기 순서대로 블록을 만든다. 머리글·바닥글은 Docling이 furniture로 분류해 이미 빠져 있다.
     블록: heading / text / table / chart. 블록마다 쪽 번호와 소속 제목(section).
  2. 표: 캡션(Docling 연결값, 없으면 바로 앞 caption 블록)과 출처(바로 뒤 '자료:', '주:' 줄)를 붙인다.
     구조 불확실 표(열 밀림 의심 또는 표 뭉침, docling_tables.py)는 PDF 원문을 줄 단위로 꺼내 넣는다.
  3. 차트: 캡션 + 그래프 속 글자 중 글자가 있는 것(제목·범례·단위). 숫자만 있는 축 눈금은 뺀다.
  4. 법적 고지: 3개 이상 리포트에 똑같이 나온 문장 중 법적 단어가 있는 것 + 애널리스트 연락처 줄.
     빈도만 쓰면 주간 리포트 시리즈의 반복 본문까지 지워지므로 법적 단어 조건을 함께 건다.
  5. 같은 제목이 연달아 나오면 하나로.
  6. 제목·본문 속 기사 링크 주소(https://…, iii.ad/…)는 지운다. 주소만 남은 블록은 버린다(2단 뉴스 요약에서 섹션 이름을 덮어씀).
  7. 2단 편집 쪽에서 Docling이 좌우 단을 줄마다 번갈아 읽은 구간은 단 순서(왼쪽 단 → 오른쪽 단)로 다시 줄 세운다(_fix_two_column).

출력 (data/clean_docling/, gitignore)
  reports.jsonl     : 리포트마다 {메타데이터, blocks: [...]}
  removed.jsonl     : 지운 것과 이유
  boilerplate.json  : 법적 고지로 판정한 문장 목록(반복 리포트 수 포함) → 사람이 훑어보는 용도

사용
  python -m src.processing.cleaner_docling
"""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import pymupdf

from src.processing.docling_tables import column_shift

ROOT = Path(__file__).resolve().parents[2]
PARSED = ROOT / 'data/parsed_docling'
CACHE = ROOT / 'data/loader_metadata/reports_cache.json'
OUT = ROOT / 'data/clean_docling'
META_KEYS = ('filename', 'source_firm', 'report_date', 'sector', 'title', 'analyst', 'rating', 'target_price', 'report_type')

BOILER_MIN_REPORTS = 3
BOILER_MIN_CHARS = 10
BOILER_SHARE = 0.7  # 블록 글자 중 법적 고지 문장 비율이 이 이상이면 블록을 지운다
# 법적 고지·투자의견 기준표에 나오는 단어. 반복 빈도 조건과 '둘 다' 만족해야 지운다
LEGAL = re.compile(
    r'당사|본\s*(자료|조사|보고서)|동\s*자료|이\s*자료|조사\s*분석|조사자료|사전\s*제공|보유하고\s*있지|보유\s*하고\s*있지'
    r'|복제|배포|전재|저작권|법적\s*책임|투자\s*의견|투자\s*등급|목표\s*주가|이해\s*관계|확인합니다|신뢰할\s*(만한|수)'
    r'|정확성|완전성|유가증권\s*발행|계열회사|사칭|투자\s*판단|최종\s*책임|compliance|disclaimer|disclosure',
    re.I)
LEGAL_MIN_CHARS = 40  # 넓은 법적 단어만 걸린 문장은 이 길이 이상일 때만 지운다('한화시스템 목표주가 산출' 같은 제목 보호)
# 투자의견 기준 설명('BUY(매수): 목표주가가 현주가 대비 15% 이상 상승여력')
# 등급 이름 바로 뒤에 ':' 또는 '_'가 와야 한다. 없으면 '재고 매수해 ... 감축 추진 예상' 같은 본문까지 걸린다
RATING_DEF = re.compile(
    r'(buy|hold|sell|overweight|underweight|neutral|outperform|marketperform|underperform|reduce|매수|중립|매도|비중\s*(확대|축소))'
    r'\s*(\([^)]{1,12}\))?\s*[:：_].{0,40}(상승|하락|수익률|대비|예상|기대|%)', re.I)
# 숫자만 다른 문장('3월 20일 현재 ... 1% 이상 보유')은 이 '고지에만 나오는 단어'가 있을 때만 지운다.
# 투자의견·목표주가는 본문 핵심 문장('투자의견 매수, 목표주가 85,000원으로 상향')에도 나오므로 여기서는 쓰지 않는다
LEGAL_STRONG = re.compile(
    r'사전\s*제공|보유하고\s*있지|이상\s*보유|이해\s*관계|부당한\s*압력|간섭\s*없이|복제|배포|전재|저작권|법적\s*책임'
    r'|정확성|완전성|유가증권\s*발행|계열회사|사칭|확인합니다|확인함|신의\s*성실|투자\s*등급\s*비율|의견\s*비율',
    re.I)
# 링크 주소: http(s)://… 또는 소문자 도메인/경로('iii.ad/42832d', 'vo.la/t2W6pGZ'). 'EV/EBITDA', '3/27'은 점이 없어 안 걸린다
URL = re.compile(r'https?://[^\s)\]>]+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}/[A-Za-z0-9_\-]+')
CONTACT = re.compile(r'[\w.\-]+@[\w\-]+\.[\w.]+|\b0\d{1,2}[)\-.\s]\s*\d{3,4}[\-.\s]\d{4}\b')
SOURCE = re.compile(r'^\s*[\[(]?\s*(자료|출처|source|주|note|단위)\s*[:：)\]]', re.I)
LETTER = re.compile(r'[가-힣A-Za-z]')
NUMERIC_ONLY = re.compile(r"[\d\s,.\-+%()/'~:=×$]+")
DATE_TOKEN = re.compile(r"'?\d{2}([./]\d{1,2})?|\d{4}[EF]?|\d[QH]\d{2}|\d{1,2}[QH]")
norm = lambda s: re.sub(r'\s+', '', s)
# 반복을 셀 때 쓰는 문장 키. exact: 앞머리 기호만 뗀 것, masked: 숫자까지 가린 것(날짜만 다른 고지를 한 문장으로)
exact_key = lambda s: re.sub(r'^[^0-9A-Za-z가-힣]+', '', norm(s))
masked_key = lambda s: re.sub(r'\d+', '#', exact_key(s))


def _sentences(text):
    return [s for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]


def _num(tok):
    try:
        return float(tok.replace(',', '').replace('%', '').replace('$', '').strip('()+'))
    except ValueError:
        return None


def _arith(vals):
    if len(vals) < 3 or any(v is None for v in vals):
        return False
    d = vals[1] - vals[0]
    return d != 0 and all(abs((b - a) - d) <= abs(d) * 0.01 + 1e-9 for a, b in zip(vals, vals[1:]))


def _axis_ticks(items):
    """그래프 속 숫자 글자 중 축 눈금 위치(index) 집합.
    눈금 = 같은 간격으로 3개 이상 이어지는 숫자(1,000 / 1,200 / 1,400) 또는 날짜 축 묶음('17 18 19 20', '25.04 25.07').
    그 밖의 숫자(막대 위 값 68.4, -11.6 등)는 실제 값이라 남긴다."""
    ticks = set()
    single = [(i, _num(s)) for i, s in items if len(s.split()) == 1]
    for i, s in items:
        toks = s.split()
        if len(toks) >= 3 and (all(DATE_TOKEN.fullmatch(t) for t in toks) or _arith([_num(t) for t in toks])):
            ticks.add(i)
    k = 0
    while k < len(single):
        j = k + 1
        while j < len(single) and _arith([v for _, v in single[k:j + 1]]):
            j += 1
        if j - k >= 3:
            ticks.update(i for i, _ in single[k:j])
            k = j
        else:
            k += 1
    return ticks


def _resolve(doc, ref):
    _, kind, idx = ref.split('/')
    return kind, doc[kind][int(idx)]


def _table_markdown(t):
    grid = t['data'].get('grid') or []
    rows = [[re.sub(r'\s*\n\s*', ' ', c.get('text', '')).replace('|', '/').strip() for c in row] for row in grid]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ''
    out = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '---|' * len(rows[0])]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]
    return '\n'.join(out)


def _line_text(pdf, doc, t):
    """구조 불확실 표: 표 영역의 PDF 원문 글자를 인쇄된 줄 순서대로 꺼낸다(칸 구분 없음, 값은 원문 그대로)."""
    pv = t['prov'][0]
    h = doc['pages'][str(pv['page_no'])]['size']['height']
    b = pv['bbox']
    rect = pymupdf.Rect(b['l'] - 1, h - b['t'] - 1, b['r'] + 1, h - b['b'] + 1)
    words = sorted(pdf[pv['page_no'] - 1].get_text('words', clip=rect), key=lambda w: (w[1] + w[3]) / 2)
    lines, cur, y = [], [], None
    for w in words:
        yc = (w[1] + w[3]) / 2
        if cur and abs(yc - y) > 3:
            lines.append(cur)
            cur = []
        cur.append(w)
        y = yc if len(cur) == 1 else y
    if cur:
        lines.append(cur)
    return '\n'.join(' '.join(w[4] for w in sorted(l, key=lambda w: w[0])) for l in lines)


def _page(item):
    return item['prov'][0]['page_no'] if item.get('prov') else None


def build_blocks(doc, pdf):
    """Docling 문서 → (blocks, removed). 법적 고지 제거 전 단계."""
    flags = {f['table']: f for f in column_shift(doc)}
    blocks, removed, consumed = [], [], set()
    section = None

    def text_block(item, label):
        nonlocal section
        txt = item['text'].strip()
        if not txt:
            return
        pg = _page(item)
        # 기사 링크 주소는 지운다. 2단 뉴스 요약(키움 Weekly)에서 왼쪽 기사 줄 끝의 주소가 오른쪽 기사 제목과
        # 한 제목으로 합쳐지거나('iii.ad/42832d ★ CJ제일제당…'), 주소 혼자 제목이 돼 섹션 이름을 덮어썼다('iii.ad/dc92eb').
        # '자료: https://…' 같은 출처 줄의 주소는 출처 정보라 남긴다
        urls = [] if SOURCE.match(txt) else URL.findall(txt)
        if urls:
            txt = re.sub(r'\(\s*\)|\[\s*\]', '', URL.sub('', txt)).strip(' \t-–·|')
            removed.append({'reason': 'url', 'page': pg, 'label': label, 'text': ' '.join(urls)})
            if not LETTER.search(txt):
                return
        if label == 'section_header':
            if blocks and blocks[-1]['type'] == 'heading' and norm(blocks[-1]['text']) == norm(txt):
                removed.append({'reason': 'duplicate_heading', 'page': pg, 'text': txt})
                return
            section = txt
            blocks.append({'type': 'heading', 'page': pg, 'section': section, 'text': txt, 'label': label})
            return
        prev = blocks[-1] if blocks else None
        # 표·차트 바로 뒤 '자료:', '주:', '(단위:' 줄은 그 표·차트의 출처로 붙인다
        if prev and prev['type'] in ('table', 'chart') and prev['page'] == pg and SOURCE.match(txt):
            prev['source'] = (prev.get('source', '') + '\n' + txt).strip()
            return
        if label == 'list_item':
            txt = '- ' + txt.lstrip('-•·ㆍ ').strip()
        blocks.append({'type': 'text', 'page': pg, 'section': section, 'text': txt, 'label': label})

    def take_caption(item, pg):
        caps = []
        for c in item.get('captions', []):
            consumed.add(c['$ref'])
            caps.append(_resolve(doc, c['$ref'])[1]['text'].strip())
        # Docling이 연결하지 못한 경우(표 83%): 같은 쪽 바로 앞의 caption 블록, 또는 짧은 제목줄(문장이 아닌 80자 이하 text)
        # 예: '업종지수(전일 종가 기준)'. section_header는 블록의 section 필드로 이미 따라간다
        if not caps and blocks and blocks[-1]['type'] == 'text' and blocks[-1]['page'] == pg:
            p = blocks[-1]
            if p['label'] == 'caption' or (p['label'] == 'text' and len(p['text']) <= 80 and not re.search(r'[다요]\.?\s*$', p['text'])):
                caps.append(blocks.pop()['text'])
        for f in item.get('footnotes', []):
            consumed.add(f['$ref'])
        return ' '.join(caps), '\n'.join(_resolve(doc, f['$ref'])[1]['text'].strip() for f in item.get('footnotes', []))

    def walk(ref):
        if ref in consumed:
            return
        kind, item = _resolve(doc, ref)
        if item.get('content_layer') == 'furniture':
            return
        if kind == 'texts':
            if item.get('parent', {}).get('$ref', '').startswith('#/pictures'):
                return
            text_block(item, item['label'])
        elif kind == 'tables':
            ti = int(ref.split('/')[-1])
            pg = _page(item)
            cap, src = take_caption(item, pg)
            f = flags.get(ti, {})
            uncertain = bool(f.get('suspect')) or f.get('collapsed', False)
            body = _line_text(pdf, doc, item) if uncertain and item.get('prov') else _table_markdown(item)
            if not body.strip() and item.get('prov'):
                # 표 영역은 찾았는데 칸이 비어 있는 경우(유안타 p57: 숫자 533개 누락) → 원문 줄 텍스트로 살린다
                body, uncertain = _line_text(pdf, doc, item), True
            if not body.strip():
                removed.append({'reason': 'empty_table', 'page': pg, 'text': cap})
                return
            blk = {'type': 'table', 'page': pg, 'section': section, 'caption': cap, 'text': body,
                   'flags': ['structure_uncertain'] if uncertain else []}
            if src:
                blk['source'] = src
            blocks.append(blk)
        elif kind == 'pictures':
            pg = _page(item)
            cap, src = take_caption(item, pg)
            items = []
            for c in item.get('children', []):
                k2, t = _resolve(doc, c['$ref'])
                if k2 == 'texts' and c['$ref'] not in consumed and t['text'].strip():
                    items.append(t['text'].strip())
            numeric = [(i, s) for i, s in enumerate(items) if NUMERIC_ONLY.fullmatch(s) and not LETTER.search(s)]
            ticks = _axis_ticks(numeric)
            numeric_idx = {i for i, _ in numeric}
            words, values, seen = [], [], set()
            for i, s in enumerate(items):
                if i in ticks:
                    continue
                if i in numeric_idx:
                    values.append(s)  # 같은 값이 여러 막대에 나올 수 있으므로 중복 제거하지 않음
                elif norm(s) not in seen:
                    seen.add(norm(s))
                    words.append(s)
            if ticks:
                removed.append({'reason': 'chart_axis_ticks', 'page': pg, 'count': len(ticks)})
            if not cap and not words and not values:
                return
            body = ' / '.join(words)
            if values:
                # 축 눈금을 뺀 나머지 숫자 = 그래프에 적힌 값. 어느 항목의 값인지는 모르므로 표시만 해 둔다
                body = (body + '\n' if body else '') + '그래프 수치: ' + ' '.join(values)
            blk = {'type': 'chart', 'page': pg, 'section': section, 'caption': cap, 'text': body, 'flags': []}
            if src:
                blk['source'] = src
            blocks.append(blk)

    leaves = []

    def collect(ref):
        kind, item = _resolve(doc, ref)
        if kind == 'groups' and item.get('content_layer') != 'furniture':
            for c in item['children']:
                collect(c['$ref'])
        else:
            leaves.append(ref)

    for c in doc['body']['children']:
        collect(c['$ref'])
    for ref in _fix_two_column(doc, leaves, removed):
        walk(ref)
    return blocks, removed


ZIGZAG_MIN_CHARS = 25  # 이 길이 이상인 문장끼리 좌우로 번갈아야 지그재그로 센다(차트 라벨·'자료:' 줄 제외)
ZIGZAG_MIN_COUNT = 2   # 한 구간에서 지그재그가 이 횟수 이상이면 단 순서로 다시 줄 세운다
COLUMN_WIDTH_RATIO = 0.6  # 왼쪽·오른쪽 단 문장 폭(중앙값)의 비율이 이 이상이어야 2단으로 본다


def _fix_two_column(doc, refs, removed):
    """2단 편집 쪽에서 Docling이 왼쪽·오른쪽 단을 줄마다 번갈아 읽은 구간을 단 순서(왼쪽 단 전체 → 오른쪽 단)로 바로잡는다.

    예: 키움 음식료 Weekly 1쪽은 기사 상자가 좌우 2단인데, Docling이 '오리온(왼쪽) → 삼양식품(오른쪽) → 오리온(왼쪽)'처럼
    같은 높이의 줄을 좌우로 번갈아 읽어 두 기사의 문장이 한 섹션에 섞였다.
    구간 = 같은 쪽에서 연달아 나오는 '한 단 폭(쪽 폭 55% 미만)' 글 블록. 표·그림·전체 폭 글이 나오면 끊긴다.
    지그재그 = 좌·우·좌(또는 우·좌·우)로 이어지는 25자 이상 문장 3개 중 앞의 둘이 같은 줄 높이.
    '기사 제목 | 언론사'처럼 한쪽이 짧은 행(IBK Daily)은 줄 단위 읽기가 맞으므로 세지 않는다."""
    def info(ref):
        kind, it = _resolve(doc, ref)
        # 한 단 폭의 그림(표지 로고 등)도 구간에 넣어 위치대로 줄 세운다. 그림이 구간을 끊으면 첫 줄 기사가 재정렬에서 빠진다
        if it.get('content_layer') == 'furniture' or not it.get('prov') or not (
                (kind == 'texts' and it['label'] in ('text', 'list_item', 'section_header')) or kind == 'pictures'):
            return None
        p = it['prov'][0]
        b, w = p['bbox'], doc['pages'][str(p['page_no'])]['size']['width']
        if b['r'] - b['l'] >= 0.55 * w:
            return None
        txt = URL.sub('', it.get('text', '')).strip() if kind == 'texts' else ''
        return {'page': p['page_no'], 'left': (b['l'] + b['r']) / 2 < w / 2, 'top': b['t'], 'yc': (b['t'] + b['b']) / 2, 'w': b['r'] - b['l'],
                'h': abs(b['t'] - b['b']), 'long': len(txt) >= ZIGZAG_MIN_CHARS and not SOURCE.match(txt)}

    out, run = [], []

    def flush():
        I = [x for _, x in run]
        zig = sum(1 for a, b, c in zip(I, I[1:], I[2:])
                  if a['long'] and b['long'] and c['long'] and a['left'] != b['left'] and a['left'] == c['left']
                  and abs(a['yc'] - b['yc']) < max(a['h'], b['h']) * 1.5 + 2)
        # 두 단 폭이 비슷해야 진짜 2단이다. '왼쪽 좁은 요약 + 오른쪽 넓은 본문'(SK증권 등, 폭 약 1:3)은
        # 요약과 그 옆 문단을 번갈아 읽는 게 맞으므로 건드리지 않는다
        wl = sorted(x['w'] for x in I if x['left'] and x['long'])
        wr = sorted(x['w'] for x in I if not x['left'] and x['long'])
        similar = bool(wl and wr) and min(wl[len(wl) // 2], wr[len(wr) // 2]) / max(wl[len(wl) // 2], wr[len(wr) // 2]) >= COLUMN_WIDTH_RATIO
        if zig >= ZIGZAG_MIN_COUNT and similar:
            # 두 단이 함께 있는 높이(위·아래 경계)만 단 순서로 바꾸고, 그 위(표지 제목)·아래(다음 절 제목)는 원래 순서를 지킨다
            ys = lambda left: [x['yc'] for x in I if x['left'] == left]
            top = min(max(ys(True)), max(ys(False))) + 2
            bottom = max(min(ys(True)), min(ys(False))) - 2
            above = [t for t in run if t[1]['yc'] > top]
            below = [t for t in run if t[1]['yc'] < bottom]
            middle = [t for t in run if bottom <= t[1]['yc'] <= top]
            fixed = [r for r, _ in above] + [r for r, _ in sorted(middle, key=lambda t: (not t[1]['left'], -t[1]['top']))] \
                + [r for r, _ in below]
            removed.append({'reason': 'two_column_reordered', 'page': I[0]['page'], 'count': len(run), 'zigzags': zig})
            out.extend(fixed)
        else:
            out.extend(r for r, _ in run)
        run.clear()

    for ref in refs:
        x = info(ref)
        if x is None or (run and run[-1][1]['page'] != x['page']):
            if run:
                flush()
        if x is None:
            out.append(ref)
        else:
            run.append((ref, x))
    if run:
        flush()
    return out


def main():
    cache = {r['filename']: r for r in json.loads(CACHE.read_text(encoding='utf-8'))}
    reports, seen_hash = [], {}
    for pj in sorted(PARSED.glob('*.pages.json'), key=lambda p: json.loads(p.read_text(encoding='utf-8'))['filename']):
        P = json.loads(pj.read_text(encoding='utf-8'))
        doc = json.loads(pj.with_name(pj.name.replace('.pages.json', '.docling.json')).read_text(encoding='utf-8'))
        h = hashlib.sha1(''.join(t['text'] for t in doc['texts']).encode('utf-8')).hexdigest()
        meta = {k: cache.get(P['filename'], {}).get(k) for k in META_KEYS}
        meta['filename'] = P['filename']
        if h in seen_hash:
            reports.append({**meta, 'duplicate_of': seen_hash[h], 'blocks': [], 'removed': [{'reason': 'duplicate_report'}]})
            continue
        seen_hash[h] = P['filename']
        with pymupdf.open(P['pdf_path']) as pdf:
            blocks, removed = build_blocks(doc, pdf)
        reports.append({**meta, 'blocks': blocks, 'removed': removed})
        print(f"  {len(reports):3} {P['filename'][:50]}  블록 {len(blocks)}", flush=True)

    # 법적 고지: 리포트 간 반복 빈도 × 법적 단어
    # Docling이 고지 문장 여러 개를 한 블록으로 합치는 경우가 있어(조합이 리포트마다 다름) 문장 단위로 센다
    exact, masked = collections.Counter(), collections.Counter()
    for r in reports:
        ss = [s for b in r['blocks'] if b['type'] in ('text', 'heading') for s in _sentences(b['text'])]
        for counter, key in ((exact, exact_key), (masked, masked_key)):
            for k in {key(s) for s in ss}:
                if len(k) >= BOILER_MIN_CHARS:
                    counter[k] += 1
    is_legal = lambda k: LEGAL_STRONG.search(k) or RATING_DEF.search(k) or (LEGAL.search(k) and len(k) >= LEGAL_MIN_CHARS)
    boiler = {('exact', k): c for k, c in exact.items() if c >= BOILER_MIN_REPORTS and is_legal(k)}
    boiler.update({('masked', k): c for k, c in masked.items() if c >= BOILER_MIN_REPORTS and LEGAL_STRONG.search(k)})

    def sentence_reports(s):
        return max(boiler.get(('exact', exact_key(s)), 0), boiler.get(('masked', masked_key(s)), 0))

    def boiler_share(text):
        ss = _sentences(text)
        hit = sum(len(norm(s)) for s in ss if sentence_reports(s))
        return hit / max(sum(len(norm(s)) for s in ss), 1), max((sentence_reports(s) for s in ss), default=0)

    for r in reports:
        keep = []
        for b in r['blocks']:
            share, nrep = boiler_share(b['text']) if b['type'] in ('text', 'heading') else (0, 0)
            if share >= BOILER_SHARE:
                r['removed'].append({'reason': 'legal_boilerplate', 'page': b['page'], 'text': b['text'],
                                     'boiler_share': round(share, 2), 'reports': nrep})
            elif b['type'] == 'text' and CONTACT.search(b['text']) and len(k) < 120:
                r['removed'].append({'reason': 'analyst_contact', 'page': b['page'], 'text': b['text']})
            else:
                keep.append(b)
        r['blocks'] = keep

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'reports.jsonl', 'w', encoding='utf-8') as f:
        for r in reports:
            f.write(json.dumps({k: v for k, v in r.items() if k != 'removed'}, ensure_ascii=False) + '\n')
    with open(OUT / 'removed.jsonl', 'w', encoding='utf-8') as f:
        for r in reports:
            for x in r['removed']:
                f.write(json.dumps({'filename': r['filename'], **x}, ensure_ascii=False) + '\n')
    (OUT / 'boilerplate.json').write_text(json.dumps(
        sorted(({'reports': c, 'match': m, 'text': k} for (m, k), c in boiler.items()), key=lambda x: -x['reports']),
        ensure_ascii=False, indent=1), encoding='utf-8')

    kinds = collections.Counter(b['type'] for r in reports for b in r['blocks'])
    reasons = collections.Counter(x['reason'] for r in reports for x in r['removed'])
    print(f"\n리포트 {len(reports)}개 (중복 제외 {sum(1 for r in reports if r.get('duplicate_of'))}개)")
    print('블록', dict(kinds), '/ 구조 불확실 표', sum('structure_uncertain' in b.get('flags', []) for r in reports for b in r['blocks']))
    print('제거', dict(reasons), '/ 법적 고지 문장 종류', len(boiler))
    print('저장', OUT)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
