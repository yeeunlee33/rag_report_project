"""청킹 방식 비교 (검색 단계만). 프로젝트 .venv에서 실행. OpenAI 임베딩 API 사용.

비교 대상: src/processing/chunking/chunking_05_structure.py의 VARIANTS (R600, S800, S2000, S800-noheader)
임베딩: text-embedding-3-small로 고정(청커만 바꿔 비교). 검색: 코사인 유사도 상위 k개(전체 리포트 대상).
시험지: data/eval/testset_v2/testset_v2.json (99문항)

정답 청크 판정
  - strict(주 지표): 정답 리포트의 청크이고, 청크 본문(머리말 제외)에 정답과 anchor가 모두 있음
    (같은 숫자가 리포트 여러 곳에 나와도, 질문이 가리키는 행·문장 단서가 함께 있어야 인정)
  - loose: 정답 리포트의 청크이고 본문에 정답만 있음
  비교는 공백을 모두 지운 문자열 포함 여부로 한다.
지표: Hit@1/5/10, MRR@10, 정답 청크가 아예 없는 질문 수(청킹이 정답과 anchor를 갈라놓은 경우),
      상위 5개 청크 평균 글자 수(LLM에 넘길 분량), 청크 수, 임베딩 토큰.
신뢰구간: 질문을 복원 추출하는 bootstrap(1만 번)으로 Hit@5의 95% 구간과 R600 대비 차이 구간.

출력: data/chunks_v2/<variant>/chunks.jsonl, emb.npy(float16)  (임베딩 캐시, gitignore)
      eval/testset_v2/chunking_results.json
사용: python eval/testset_v2/eval_chunking.py [--variants S800 R600 ...]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.processing.chunking.chunking_05_structure import VARIANTS, chunk_reports, load_reports  # noqa: E402

MODEL = 'text-embedding-3-small'
CACHE = ROOT / 'data/chunks_v2'
TESTSET = ROOT / 'data/eval/testset_v2/testset_v2.json'
KS = (1, 5, 10)
BATCH = 100


def squash(s):
    return re.sub(r'\s+', '', s or '')


TPM = 800_000  # 분당 토큰 한도(조직 한도 1M 추정)보다 조금 낮게 맞춘다


def embed(client, texts, model=MODEL, tpm=TPM):
    """순서대로 100개씩 임베딩. 분당 토큰이 TPM을 넘지 않게 속도를 맞추고, 429면 기다렸다 다시 보낸다."""
    import time
    batches = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)]
    vecs, tokens, window = [], 0, []   # window: (보낸 시각, 토큰 수) 최근 60초
    for bi, batch in enumerate(batches, 1):
        est = int(sum(len(t) for t in batch) * 0.9) + 1
        while True:
            now = time.time()
            window = [(t, n) for t, n in window if now - t < 60]
            if sum(n for _, n in window) + est <= tpm:
                break
            time.sleep(1)
        for attempt in range(10):
            try:
                r = client.embeddings.create(model=model, input=batch)
                break
            except Exception as e:
                if 'insufficient_quota' in str(e) or not ('429' in str(e) or 'Connection' in type(e).__name__ or 'Timeout' in type(e).__name__) or attempt == 9:  # 한도 초과·연결 끊김만 재시도
                    raise
                time.sleep(10 * (attempt + 1))
        window.append((time.time(), r.usage.total_tokens))
        vecs += [d.embedding for d in r.data]
        tokens += r.usage.total_tokens
        if bi % 50 == 0:
            print(f'    {bi}/{len(batches)}', flush=True)
    a = np.array(vecs, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True), tokens


def build(client, variant, reports):
    d = CACHE / variant
    if (d / 'emb.npy').exists():
        chunks = [json.loads(l) for l in open(d / 'chunks.jsonl', encoding='utf-8')]
        meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
        return chunks, np.load(d / 'emb.npy').astype(np.float32), meta['tokens']
    print(f'  {variant}: 청킹', flush=True)
    chunks = chunk_reports(reports, variant)
    print(f'  {variant}: 임베딩 {len(chunks):,}개', flush=True)
    emb, tokens = embed(client, [c['text'] for c in chunks])
    d.mkdir(parents=True, exist_ok=True)
    with open(d / 'chunks.jsonl', 'w', encoding='utf-8') as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    np.save(d / 'emb.npy', emb.astype(np.float16))
    (d / 'meta.json').write_text(json.dumps({'tokens': tokens, 'model': MODEL}), encoding='utf-8')
    return chunks, emb, tokens


def first_rank(order, chunks, q, strict):
    a, n = squash(q['answer']), squash(q['anchor'])
    for rank, i in enumerate(order, 1):
        c = chunks[i]
        if c['filename'] == q['filename'] and a in squash(c['body']) and (not strict or n in squash(c['body'])):
            return rank
    return None


def boot(xs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs, dtype=float)
    m = xs[rng.integers(0, len(xs), (n, len(xs)))].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    load_dotenv(ROOT / '.env')
    from openai import OpenAI
    client = OpenAI(max_retries=0)

    T = json.loads(TESTSET.read_text(encoding='utf-8'))
    T = [q for q in T if q.get('verdict', 'ok') == 'ok']
    qemb, qtok = embed(client, [q['question'] for q in T])
    reports = load_reports()

    res, per_q = {}, {}
    for v in args.variants:
        chunks, emb, tokens = build(client, v, reports)
        sims = qemb @ emb.T
        top = np.argsort(-sims, axis=1)[:, :max(KS)]
        ranks = {s: [first_rank(top[j], chunks, q, s == 'strict') for j, q in enumerate(T)] for s in ('strict', 'loose')}
        # 정답 청크가 아예 없는 질문(청킹이 정답과 anchor를 다른 청크로 갈라놓음)
        no_gold = sum(not any(c['filename'] == q['filename'] and squash(q['answer']) in squash(c['body'])
                              and squash(q['anchor']) in squash(c['body']) for c in chunks) for q in T)
        r = {'chunks': len(chunks), 'avg_chars': round(float(np.mean([len(c['text']) for c in chunks]))),
             'embed_tokens': tokens, 'no_gold_strict': no_gold,
             'top5_avg_chars': round(float(np.mean([len(chunks[i]['text']) for row in top for i in row[:5]])))}
        for s, rk in ranks.items():
            for k in KS:
                r[f'{s}_hit@{k}'] = round(float(np.mean([x is not None and x <= k for x in rk])), 3)
            r[f'{s}_mrr@10'] = round(float(np.mean([1 / x if x else 0 for x in rk])), 3)
        r['strict_hit@5_ci95'] = boot([x is not None and x <= 5 for x in ranks['strict']])
        for t in ('table', 'chart', 'prose'):
            idx = [j for j, q in enumerate(T) if q['type'] == t]
            r[f'strict_hit@5_{t}'] = f"{sum(ranks['strict'][j] is not None and ranks['strict'][j] <= 5 for j in idx)}/{len(idx)}"
        res[v] = r
        per_q[v] = ranks['strict']
        print(f"{v:14} 청크 {r['chunks']:6,} | strict Hit@1 {r['strict_hit@1']:.2f} @5 {r['strict_hit@5']:.2f} "
              f"@10 {r['strict_hit@10']:.2f} MRR {r['strict_mrr@10']:.2f} | 표 {r['strict_hit@5_table']} "
              f"차트 {r['strict_hit@5_chart']} 본문 {r['strict_hit@5_prose']} | 정답청크없음 {no_gold}", flush=True)

    if 'R600' in per_q:
        base = np.array([x is not None and x <= 5 for x in per_q['R600']], dtype=float)
        for v, rk in per_q.items():
            if v != 'R600':
                diff = np.array([x is not None and x <= 5 for x in rk], dtype=float) - base
                res[v]['strict_hit@5_diff_vs_R600_ci95'] = boot(diff)
    out = {'model': MODEL, 'questions': len(T), 'question_embed_tokens': qtok, 'results': res,
           'per_question_rank_strict': {v: {q['id']: r for q, r in zip(T, rk)} for v, rk in per_q.items()}}
    (Path(__file__).with_name('chunking_results.json')).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
