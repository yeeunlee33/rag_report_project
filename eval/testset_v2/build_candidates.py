"""평가 질문 v2 후보 만들기. 프로젝트 .venv에서 실행. OpenAI API 사용(gpt-4o, 이미지 입력).

왜 새로 만드나
  기존 testset.csv(14문항)는 RAGAS가 '표를 지운 기존 청크'에서 생성했다. 표·그래프에서만 답할 수 있는 질문이 0개라
  표를 살린 새 파이프라인(Docling + cleaner_docling)의 청킹·임베딩·검색 설정을 고르고 성능을 재는 데 쓸 수 없다.

원칙
  - 쪽 선택은 코드가 무작위로 한다(seed 고정). 파서·청커 출력을 보지 않는다(특정 청킹 설정에 맞춘 질문이 되지 않게).
  - 질문은 GPT-4o가 '원본 페이지 이미지'만 보고 만든다(파서 출력 텍스트를 주지 않음).
  - 정답은 페이지에 인쇄된 그대로 짧게 쓰게 하고, PDF 텍스트 레이어에 실제로 있는지 코드로 확인한다.
    텍스트 레이어에 없는 정답(이미지로 된 차트 등)은 OCR을 끈 파이프라인이 찾을 수 없으므로 뺀다.
  - 최종 채택은 사람이 검토 페이지(build_review.py)에서 한다.

질문 유형 (GPT가 페이지를 보고 판단)
  table: 표에서만 답할 수 있는 숫자 질문
  chart: 그래프에 적힌 값이나 그래프 제목에서 답하는 질문
  prose: 본문 문장에서 답하는 질문

출력: data/eval/testset_v2/
  pages.json        : 뽑힌 쪽 목록
  raw/<n>.json      : 쪽마다 GPT 응답(이어 돌리기용 캐시)
  candidates.json   : 자동 확인을 통과한 후보
  img/<n>.png       : 검토용 페이지 이미지

사용: python eval/testset_v2/build_candidates.py [--pages 160]
"""
import argparse
import base64
import json
import random
import re
import sys
from pathlib import Path

import pymupdf
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.processing.docling_tables import squash  # noqa: E402

OUT = ROOT / 'data/eval/testset_v2'
SEED = 0
MODEL = 'gpt-4o'
LEGAL = re.compile(r'사전\s*제공한\s*사실|1%\s*이상\s*보유|부당한\s*압력|Compliance', re.I)

PROMPT = """당신은 증권사 리서치 리포트 검색 시스템(RAG)을 평가할 질문을 만드는 사람입니다.
아래는 리포트 한 쪽의 이미지입니다.
리포트 정보: 증권사={firm}, 발행일={date}, 제목={title}

이 쪽을 보고 평가 질문을 최대 3개 만드세요. 가능하면 서로 다른 유형으로 만드세요.
- table: 표 안의 특정 칸 값을 묻는 질문 (행 이름과 열 이름이 모두 있어야 답이 정해지는 질문)
- chart: 그래프에 적힌 값 또는 그래프가 보여주는 사실을 묻는 질문
- prose: 본문 문장에 적힌 사실을 묻는 질문

규칙
1. 질문만 읽어도 405개 리포트 중 이 내용을 찾을 수 있게, 증권사 이름과 대상(회사명·업종·지표)과 시점(연도·분기)을 질문에 넣으세요.
2. 정답은 이 쪽에 인쇄된 글자를 그대로 옮긴 짧은 값(숫자, 고유명사, 짧은 구)이어야 합니다. 계산하거나 바꿔 쓰지 마세요.
   숫자는 쉼표·소수점·% 표기를 인쇄된 그대로 쓰세요.
   그래프 눈금을 보고 값을 어림하지 마세요('약 120' 금지). 그래프 질문은 그래프 위에 숫자로 적힌 값이나 그래프 제목·범례에서만 만드세요.
3. 이 쪽만 보고 답이 하나로 정해져야 합니다. 애매하면 만들지 마세요.
   anchor에는 정답과 같은 행(표) 또는 같은 문장(본문)에 인쇄된 구별되는 단어 하나를 그대로 적으세요(예: 행 이름 '파마리서치', '영업이익').
   정답 숫자가 다른 곳에도 우연히 나올 수 있어서, 채점할 때 정답과 anchor가 함께 있는지 봅니다.
4. 법적 고지, 투자의견 기준 설명, 애널리스트 연락처, 표지 로고는 질문 대상이 아닙니다.
5. 질문은 한국어로, 실제 투자자가 물을 법한 자연스러운 문장으로 쓰세요.
6. 만들 만한 내용이 없으면 빈 목록을 돌려주세요.

JSON으로만 답하세요:
{{"questions": [{{"type": "table|chart|prose", "question": "...", "answer": "...", "anchor": "...",
  "evidence": "정답이 있는 행·열 이름 또는 문장 일부", "answer_unit": "단위(없으면 빈 문자열)"}}]}}"""


def sample_pages(n):
    reports = [json.loads(l) for l in open(ROOT / 'data/clean_docling/reports.jsonl', encoding='utf-8')]
    reports = [r for r in reports if not r.get('duplicate_of')]
    cache = {r['filename']: r for r in json.loads((ROOT / 'data/loader_metadata/reports_cache.json').read_text(encoding='utf-8'))}
    rng = random.Random(SEED)
    rng.shuffle(reports)
    pages = []
    # 리포트마다 1쪽씩(다양성). 글자가 거의 없는 쪽, 법적 고지 쪽은 다시 뽑는다
    for r in reports:
        if len(pages) >= n:
            break
        pdf = pymupdf.open(cache[r['filename']]['pdf_path'])
        order = list(range(pdf.page_count))
        rng.shuffle(order)
        for p in order:
            text = pdf[p].get_text()
            if len(squash(text)) < 200 or LEGAL.search(text):
                continue
            pages.append({'n': len(pages), 'filename': r['filename'], 'pdf_path': cache[r['filename']]['pdf_path'],
                          'page': p + 1, 'firm': r['source_firm'], 'date': r['report_date'], 'title': r['title']})
            break
    return pages


NEAR_PT = 120  # 정답과 anchor 사이 최대 거리(pt). 같은 줄이면 거리와 상관없이 통과
NUMERIC_WORD = re.compile(r'[-+]?\(?\d[\d,]*(\.\d+)?%?\)?')


def _val(s):
    try:
        return float(s.replace(',', '').replace('%', '').strip('()+'))
    except ValueError:
        return None


def axis_ticks(page):
    """그래프 축 눈금 숫자(공백 제거 문자열) 집합.
    같은 세로줄(오른쪽 끝 x가 같음) 또는 같은 가로줄(y가 같음)에 같은 간격으로 3개 이상 늘어선 숫자.
    GPT가 눈금을 읽어 '현대건설 P/E 25'처럼 답한 후보를 거르는 데 쓴다."""
    words = [w for w in page.get_text('words') if NUMERIC_WORD.fullmatch(w[4])]
    ticks = set()
    for key, pos in ((lambda w: round(w[2]), lambda w: (w[1] + w[3]) / 2), (lambda w: round((w[1] + w[3]) / 2), lambda w: w[0])):
        groups = {}
        for w in words:
            groups.setdefault(key(w), []).append(w)
        for g in groups.values():
            g = sorted(g, key=pos)
            vals = [_val(w[4]) for w in g]
            # 늘어선 숫자 중 같은 간격으로 이어지는 구간(3개 이상)
            k = 0
            while k < len(g) - 2:
                d = vals[k + 1] - vals[k] if None not in vals[k:k + 2] else None
                j = k + 1
                while d and j + 1 < len(g) and vals[j + 1] is not None and abs((vals[j + 1] - vals[j]) - d) <= abs(d) * 0.01:
                    j += 1
                if d and j - k >= 2:
                    ticks.update(squash(w[4]) for w in g[k:j + 1])
                    k = j + 1
                else:
                    k += 1
    return ticks


def proximity(page, answer, anchor):
    """정답과 anchor가 페이지에서 같은 줄에 있거나 가까운지.
    GPT가 그래프 축 눈금('25')을 값으로 읽은 경우처럼, 둘 다 페이지에 있지만 서로 먼 경우를 거른다.
    위치를 못 찾으면(줄바꿈 걸침 등) None → 사람이 검토."""
    a, b = page.search_for(answer), page.search_for(anchor)
    if not a or not b:
        return None
    best = None
    for ra in a:
        for rb in b:
            same_row = abs((ra.y0 + ra.y1) / 2 - (rb.y0 + rb.y1) / 2) < 4
            d = 0 if same_row else ((ra.x0 + ra.x1 - rb.x0 - rb.x1) ** 2 / 4 + (ra.y0 + ra.y1 - rb.y0 - rb.y1) ** 2 / 4) ** 0.5
            best = d if best is None else min(best, d)
    return round(best, 1)


def ask(client, page_img_png, meta):
    b64 = base64.b64encode(page_img_png).decode()
    resp = client.chat.completions.create(
        model=MODEL, temperature=0, response_format={'type': 'json_object'},
        messages=[{'role': 'user', 'content': [
            {'type': 'text', 'text': PROMPT.format(firm=meta['firm'], date=meta['date'], title=meta['title'])},
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}', 'detail': 'high'}}]}])
    msg = resp.choices[0].message
    if not msg.content:  # 거절 등으로 빈 응답 → 질문 0개로 기록
        return {'questions': [], 'refusal': msg.refusal or resp.choices[0].finish_reason}, resp.usage.model_dump()
    return json.loads(msg.content), resp.usage.model_dump()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages', type=int, default=160)
    ap.add_argument('--limit', type=int, default=None, help='앞에서부터 이 쪽 수까지만 API 호출(시험용)')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    load_dotenv(ROOT / '.env')
    from openai import OpenAI
    client = OpenAI()

    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    (OUT / 'img').mkdir(exist_ok=True)
    pf = OUT / 'pages.json'
    if pf.exists():
        pages = json.loads(pf.read_text(encoding='utf-8'))
    else:
        pages = sample_pages(args.pages)
        pf.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'쪽 {len(pages)}개', flush=True)

    usage = {'prompt_tokens': 0, 'completion_tokens': 0}
    cands, rejected = [], {k: 0 for k in ('empty_answer', 'not_in_pdf_text', 'anchor_not_in_pdf_text', 'answer_is_axis_tick', 'answer_far_from_anchor')}
    for pg in pages[:args.limit]:
        page = pymupdf.open(pg['pdf_path'])[pg['page'] - 1]
        img_path = OUT / 'img' / f"{pg['n']}.png"
        if not img_path.exists():
            page.get_pixmap(dpi=150).save(img_path)
        raw_path = OUT / 'raw' / f"{pg['n']}.json"
        if raw_path.exists():
            out = json.loads(raw_path.read_text(encoding='utf-8'))
        else:
            res, u = ask(client, page.get_pixmap(dpi=144).tobytes('png'), pg)
            out = {'response': res, 'usage': u}
            raw_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
            print(f"  {pg['n']:3} {pg['firm']} p{pg['page']}  질문 {len(res.get('questions', []))}", flush=True)
        for k in usage:
            usage[k] += out['usage'].get(k, 0)
        layer = squash(page.get_text())
        ticks = axis_ticks(page)
        for q in out['response'].get('questions', []):
            ans = str(q.get('answer', '')).strip()
            if not ans:
                rejected['empty_answer'] += 1
                continue
            # 정답이 텍스트 레이어에 없으면(이미지 속 글자, GPT의 계산·바꿔 쓰기) 어느 파이프라인도 찾을 수 없다 → 제외
            if squash(ans) not in layer:
                rejected['not_in_pdf_text'] += 1
                continue
            anchor = str(q.get('anchor', '')).strip()
            if not anchor or squash(anchor) not in layer:
                rejected['anchor_not_in_pdf_text'] += 1
                continue
            if squash(ans) in ticks:
                rejected['answer_is_axis_tick'] += 1
                continue
            dist = proximity(page, ans, anchor)
            if dist is not None and dist > NEAR_PT:
                rejected['answer_far_from_anchor'] += 1
                continue
            cands.append({'id': f"{pg['n']}-{len(cands)}", **{k: pg[k] for k in ('n', 'filename', 'page', 'firm', 'date', 'title')},
                          'type': q.get('type'), 'question': q['question'], 'answer': ans, 'anchor': anchor, 'anchor_dist': dist,
                          'evidence': q.get('evidence', ''), 'answer_unit': q.get('answer_unit', '')})
    (OUT / 'candidates.json').write_text(json.dumps(cands, ensure_ascii=False, indent=1), encoding='utf-8')
    from collections import Counter
    print(f"\n후보 {len(cands)}개 {dict(Counter(c['type'] for c in cands))} / 제외 {rejected}")
    print(f"토큰 입력 {usage['prompt_tokens']:,} 출력 {usage['completion_tokens']:,}")


if __name__ == '__main__':
    main()
