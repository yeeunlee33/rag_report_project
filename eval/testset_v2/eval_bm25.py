"""키워드 검색(BM25)과 벡터 검색 결합 비교. 프로젝트 .venv에서 실행. API 호출 없음(무료).

고정: S800 청크, text-embedding-3-small, 증권사 사전 필터(pre). 청크·임베딩은 eval_chunking.py, 질문 임베딩은 eval_filter.py가 저장한 것을 쓴다.
BM25 색인 대상: 청크 text(머리말 포함). IDF는 전체 청크로 계산하고, 증권사 필터는 점수에 덮어씌운다.

비교 (가중치·상수는 미리 정한 값만 쓴다. 이 시험지로 값을 고르면 시험지에 맞춘 점수가 된다)
  vector       : 벡터 검색만 (현재 채택안)
  bm25_old     : BM25만, 기존 retriever_01 토크나이저
  bm25_new     : BM25만, 새 토크나이저(src/retriever/bm25.py)
  rrf          : 순위 결합(RRF), 두 검색 각각 상위 100개, 점수 = Σ 1/(60+순위), 가중치 같게
  rrf_0.2/0.8  : 기존 EnsembleRetriever 설정(BM25 0.2, 벡터 0.8 가중 RRF)
  convex_0.5   : 점수 결합, 필터 범위 안에서 각 점수를 0~1로 맞춘 뒤 0.5:0.5 평균

사용: python eval/testset_v2/eval_bm25.py          → bm25_results.json
      python eval/testset_v2/eval_bm25.py --para   → bm25_results_para.json
        바꿔 말한 질문(paraphrase.py → paraphrased.json)으로 검색한다. 정답·anchor 판정은 원래 질문 기준 그대로.
        질문 임베딩을 새로 만든다(94문항 약 2,000토큰, 1원 미만, 처음 한 번만).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_chunking import CACHE, KS, TESTSET, boot, first_rank  # noqa: E402
from eval.testset_v2.eval_filter import question_embeddings  # noqa: E402
from src.retriever.bm25 import BM25Index, tokenize  # noqa: E402
from src.retriever.metadata_filter import extract_firms, firm_mask  # noqa: E402

VARIANT = 'S800'
TOP_N = 100   # RRF에 넣는 각 검색의 후보 수
RRF_C = 60


def doc_tokens(chunks, method):
    f = CACHE / VARIANT / f'bm25_tokens_{method}.json'
    if f.exists():
        return json.loads(f.read_text(encoding='utf-8'))
    t0 = time.time()
    toks = tokenize([c['text'] for c in chunks], method)
    print(f'토큰화({method}) {len(chunks):,}청크 {time.time() - t0:.0f}초')
    f.write_text(json.dumps(toks, ensure_ascii=False), encoding='utf-8')
    return toks


def rrf(rank_lists, weights):
    s = {}
    for order, w in zip(rank_lists, weights):
        for r, i in enumerate(order[:TOP_N], 1):
            s[i] = s.get(i, 0) + w / (RRF_C + r)
    return np.array(sorted(s, key=lambda i: -s[i]))


def minmax(x, m):
    v = x[m]
    lo, hi = v.min(), v.max()
    out = np.full_like(x, -np.inf, dtype=float)
    out[m] = (v - lo) / (hi - lo) if hi > lo else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--para', action='store_true')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    T = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    if args.para:
        para = {x['id']: x['question_para'] for x in json.loads((TESTSET.parent / 'paraphrased.json').read_text(encoding='utf-8'))}
        T = [{**q, 'question': para[q['id']]} for q in T]
        qemb = question_embeddings(T, name='questions_para')
    else:
        qemb = question_embeddings(T)
    chunks = [json.loads(l) for l in open(CACHE / VARIANT / 'chunks.jsonl', encoding='utf-8')]
    emb = np.load(CACHE / VARIANT / 'emb.npy').astype(np.float32)
    sims = qemb @ emb.T
    masks = [np.array(firm_mask(chunks, extract_firms(q['question']))) for q in T]

    bm = {}
    for method in ('old', 'new'):
        t0 = time.time()
        idx = BM25Index(doc_tokens(chunks, method))
        qt = tokenize([q['question'] for q in T], method)
        bm[method] = np.array([idx.scores(t) for t in qt])
        print(f'BM25({method}) 색인+검색 {time.time() - t0:.0f}초')

    K = max(KS)
    orders = {m: [] for m in ('vector', 'bm25_old', 'bm25_new', 'rrf', 'rrf_0.2/0.8', 'convex_0.5')}
    for j in range(len(T)):
        m = masks[j]
        v = np.argsort(-np.where(m, sims[j], -np.inf))
        b_old = np.argsort(-np.where(m, bm['old'][j], -np.inf))
        b_new = np.argsort(-np.where(m, bm['new'][j], -np.inf))
        orders['vector'].append(v[:K])
        orders['bm25_old'].append(b_old[:K])
        orders['bm25_new'].append(b_new[:K])
        orders['rrf'].append(rrf([b_new, v], [0.5, 0.5])[:K])
        orders['rrf_0.2/0.8'].append(rrf([b_new, v], [0.2, 0.8])[:K])
        cv = 0.5 * minmax(sims[j], m) + 0.5 * minmax(bm['new'][j], m)
        orders['convex_0.5'].append(np.argsort(-cv)[:K])

    res, hits = {}, {}
    for mode, ords in orders.items():
        rk = [first_rank(o, chunks, q, True) for o, q in zip(ords, T)]
        hits[mode] = np.array([x is not None and x <= 5 for x in rk], float)
        r = {f'hit@{k}': round(float(np.mean([x is not None and x <= k for x in rk])), 3) for k in KS}
        r['mrr@10'] = round(float(np.mean([1 / x if x else 0 for x in rk])), 3)
        r['hit@5_ci95'] = boot(hits[mode])
        for t in ('table', 'chart', 'prose'):
            idx = [j for j, q in enumerate(T) if q['type'] == t]
            r[f'hit@5_{t}'] = f"{int(hits[mode][idx].sum())}/{len(idx)}"
        r['rank_strict'] = {q['id']: x for q, x in zip(T, rk)}
        res[mode] = r
        print(f"{mode:12} Hit@1 {r['hit@1']:.3f} @5 {r['hit@5']:.3f} {r['hit@5_ci95']} @10 {r['hit@10']:.3f} "
              f"MRR {r['mrr@10']:.3f} | 표 {r['hit@5_table']} 차트 {r['hit@5_chart']} 본문 {r['hit@5_prose']}")

    res['paired_hit@5_ci95'] = {}
    for a, b in [('bm25_new', 'bm25_old'), ('bm25_new', 'vector'), ('rrf', 'vector'),
                 ('rrf_0.2/0.8', 'vector'), ('convex_0.5', 'vector'), ('rrf', 'rrf_0.2/0.8'),
                 ('convex_0.5', 'bm25_new'), ('convex_0.5', 'rrf'), ('rrf', 'bm25_new')]:
        d = hits[a] - hits[b]
        res['paired_hit@5_ci95'][f'{a} - {b}'] = {'diff': round(float(d.mean()), 3), 'ci95': boot(d),
                                                  'only_a': int((d > 0).sum()), 'only_b': int((d < 0).sum())}
        print(f"  {a} - {b}: {d.mean():+.3f} {boot(d)}  ({a}만 {int((d > 0).sum())}, {b}만 {int((d < 0).sum())})")
    Path(__file__).with_name('bm25_results_para.json' if args.para else 'bm25_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
