"""유료 파서 실행 (Upstage Document Parse Standard / LlamaParse Agentic). 과금 발생.

안전장치
  - 실행 전 보낼 쪽수와 예상 금액을 출력하고, MAX_PAGES를 넘으면 중단한다.
  - outputs/<parser>/<id>.raw.json이 이미 있으면 그 페이지는 다시 호출하지 않는다(재과금 방지).
  - --only <id>로 1쪽만 시험 호출할 수 있다.
  - 응답 원본을 그대로 저장하고, 분석은 저장 파일만 읽는다.
  - 설정은 기본값 위주로 고정하고 timing.json에 기록한다.

사용
  python run_paid_parsers.py upstage --only fixed_prose_numbers   # 1쪽 시험
  python run_paid_parsers.py upstage                               # 나머지
"""
import argparse
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parents[1] / '.env')
SEL = json.loads((HERE / 'final_selection.json').read_text(encoding='utf-8'))
PDFS = HERE / 'sample_pdfs'
MAX_PAGES = 16

PRICE = {'upstage': 0.011, 'upstage_nochart': 0.011, 'llamaparse': 0.015}   # USD/쪽 (Upstage는 VAT 10% 포함, LlamaParse는 PAYG)

UPSTAGE_URL = 'https://api.upstage.ai/v1/document-digitization'
UPSTAGE_FIELDS = {'model': 'document-parse', 'mode': 'standard', 'ocr': 'auto',
                  'output_formats': "['html', 'markdown']", 'coordinates': 'true'}


# 차트 인식만 끈 변형: 차트 영역을 표로 바꾸지 않는다(API 기본값은 chart_recognition=true)
UPSTAGE_NOCHART_FIELDS = {**UPSTAGE_FIELDS, 'chart_recognition': 'false'}


def call_upstage(pdf, fields=UPSTAGE_FIELDS):
    with open(pdf, 'rb') as f:
        r = requests.post(UPSTAGE_URL, headers={'Authorization': f"Bearer {os.environ['UPSTAGE_API_KEY']}"},
                          files={'document': f}, data=fields, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f'HTTP {r.status_code}: {r.text[:300]}')
    raw = r.json()
    return raw, raw.get('content', {}).get('markdown', ''), raw.get('usage', {}).get('pages')


LLAMA_BASE = 'https://api.cloud.llamaindex.ai'
LLAMA_SETTINGS = {'tier': 'agentic', 'version': 'latest'}   # 기본 설정. 추가 옵션(레이아웃 추출 등) 사용 안 함


def call_llamaparse(pdf):
    h = {'Authorization': f"Bearer {os.environ['LLAMA_CLOUD_API_KEY']}"}
    with open(pdf, 'rb') as f:
        up = requests.post(f'{LLAMA_BASE}/api/v1/beta/files', headers=h, files={'file': f}, data={'purpose': 'parse'}, timeout=120)
    if up.status_code not in (200, 201):
        raise RuntimeError(f'upload HTTP {up.status_code}: {up.text[:300]}')
    file_id = up.json()['id']
    st = requests.post(f'{LLAMA_BASE}/api/v2/parse', headers=h, json={'file_id': file_id, **LLAMA_SETTINGS}, timeout=60)
    if st.status_code not in (200, 201):
        raise RuntimeError(f'parse HTTP {st.status_code}: {st.text[:300]}')
    job_id = st.json()['id']
    for _ in range(200):   # 최대 약 10분 대기
        time.sleep(3)
        r = requests.get(f'{LLAMA_BASE}/api/v2/parse/{job_id}', headers=h, params={'expand': 'markdown'}, timeout=60)
        raw = r.json()
        status = (raw.get('job') or {}).get('status')
        if status in ('COMPLETED', 'FAILED', 'CANCELLED'):
            break
    if status != 'COMPLETED':
        raise RuntimeError(f'job {job_id} status={status}: {str(raw)[:300]}')
    md = raw.get('markdown')
    if isinstance(md, dict):
        md = '\n\n'.join(pg.get('markdown', '') for pg in md.get('pages', []))
    return raw, md or '', 1


CALL = {'upstage': (call_upstage, UPSTAGE_FIELDS),
        'upstage_nochart': (lambda pdf: call_upstage(pdf, UPSTAGE_NOCHART_FIELDS), UPSTAGE_NOCHART_FIELDS),
        'llamaparse': (call_llamaparse, LLAMA_SETTINGS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('parser', choices=list(CALL))
    ap.add_argument('--only')
    args = ap.parse_args()
    out = HERE / 'outputs' / args.parser
    out.mkdir(parents=True, exist_ok=True)
    ids = args.only.split(',') if args.only else None   # 쉼표로 여러 쪽 지정 가능
    targets = [s for s in SEL if (not ids or s['id'] in ids)]
    todo = [s for s in targets if not (out / f"{s['id']}.raw.json").exists()]
    est = len(todo) * PRICE[args.parser]
    print(f'{args.parser}: 대상 {len(targets)}쪽, 이미 받은 쪽 {len(targets) - len(todo)}, 이번 호출 {len(todo)}쪽, 예상 ${est:.3f}')
    if len(todo) > MAX_PAGES:
        raise SystemExit(f'상한 {MAX_PAGES}쪽 초과 — 중단')
    tfile = out / 'timing.json'
    timing = json.loads(tfile.read_text(encoding='utf-8')) if tfile.exists() else {
        'parser': args.parser, 'settings': CALL[args.parser][1], 'price_usd_per_page': PRICE[args.parser], 'seconds': {}, 'billed_pages': {}}
    for s in todo:
        t0 = time.perf_counter()
        raw, md, pages = CALL[args.parser][0](PDFS / f"{s['id']}.pdf")
        sec = round(time.perf_counter() - t0, 2)
        (out / f"{s['id']}.raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding='utf-8')
        (out / f"{s['id']}.md").write_text(md, encoding='utf-8')
        timing['seconds'][s['id']] = sec
        timing['billed_pages'][s['id']] = pages
        timing['model_version'] = raw.get('model') or (raw.get('job') or {}).get('version') or LLAMA_SETTINGS['version']
        tfile.write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding='utf-8')
        print(s['id'], f'{sec}s', 'usage.pages=', pages, 'model=', raw.get('model'))
    billed = sum(v or 0 for v in timing['billed_pages'].values())
    print(f"누적 과금 쪽수 {billed} → 약 ${billed * PRICE[args.parser]:.3f}")


if __name__ == '__main__':
    main()
