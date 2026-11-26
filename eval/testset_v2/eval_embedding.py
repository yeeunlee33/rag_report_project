"""임베딩 모델 비교. 프로젝트 .venv에서 실행. API 호출 없음(임베딩은 미리 만들어 둔 파일을 읽는다).

고정: S800 청크, 증권사 사전 필터, 새 토크나이저 BM25(eval_bm25.py와 같음).
비교 대상(파일이 있는 것만)
  openai-small : text-embedding-3-small (eval_chunking.py가 만든 emb.npy, questions_emb.npy)
  bge-m3, kure, e5 : 로컬 모델 (embed_local.py, .venv-embed에서 만든 emb_<model>.npy)
  openai-large, upstage : 유료 모델 (embed_paid.py가 만든 emb_<model>.npy)
두 검색 방식 × 두 시험지
  vector     : 벡터 검색만
  convex_0.5 : 벡터 + BM25 점수 결합(채택안)
  원래 질문 / 바꾼 질문(paraphrased.json)

사용: python eval/testset_v2/eval_embedding.py            → embedding_results.json
      python eval/testset_v2/eval_embedding.py --subset   → embedding_results_subset.json
        OpenAI 3-large는 크레딧이 떨어져 청크 24,000개(26,328개 중)에서 멈췄다(emb_openai-large.partial/).
        --subset은 모든 모델을 같은 범위로 줄여 비교한다: 3-large가 임베딩한 청크 중 리포트가 통째로 들어 있는 것
        (끝에서 잘린 리포트 1개 제외 → 23,973청크, 리포트 378개), 질문도 정답 리포트가 이 범위에 있는 것만(88/94).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_bm25 import doc_tokens, minmax  # noqa: E402
from eval.testset_v2.eval_chunking import CACHE, KS, TESTSET, boot, first_rank  # noqa: E402
from src.retriever.bm25 import BM25Index, tokenize  # noqa: E402
from src.retriever.metadata_filter import extract_firms, firm_mask  # noqa: E402

MODELS = ['openai-small', 'bge-m3', 'kure', 'e5', 'openai-large', 'upstage']
BASE = 'openai-small'


def load_emb(model, f):
    if f.exists():
        return np.load(f).astype(np.float32)
    part = f.with_suffix('.partial')
    if part.is_dir() and any(part.iterdir()):
        return np.concatenate([np.load(x) for x in sorted(part.glob('*.npy'))]).astype(np.float32)
    return None


def files(model, qset):
    if model == BASE:
        return CACHE / 'S800/emb.npy', CACHE / f'{qset}_emb.npy'
    return CACHE / f'S800/emb_{model}.npy', CACHE / f'{qset}_emb_{model}.npy'


def score(orders, chunks, T):
    rk = [first_rank(o, chunks, q, True) for o, q in zip(orders, T)]
    h5 = np.array([x is not None and x <= 5 for x in rk], float)
    r = {f'hit@{k}': round(float(np.mean([x is not None and x <= k for x in rk])), 3) for k in KS}
    r['mrr@10'] = round(float(np.mean([1 / x if x else 0 for x in rk])), 3)
    r['hit@5_ci95'] = boot(h5)
    for t in ('table', 'chart', 'prose'):
        idx = [j for j, q in enumerate(T) if q['type'] == t]
        r[f'hit@5_{t}'] = f"{int(h5[idx].sum())}/{len(idx)}"
    return r, h5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', action='store_true')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    T0 = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    para = {x['id']: x['question_para'] for x in json.loads((TESTSET.parent / 'paraphrased.json').read_text(encoding='utf-8'))}
    sets = {'questions': T0, 'questions_para': [{**q, 'question': para[q['id']]} for q in T0]}
    chunks = [json.loads(l) for l in open(CACHE / 'S800/chunks.jsonl', encoding='utf-8')]
    all_tokens = doc_tokens(chunks, 'new')
    keep = np.arange(len(chunks))
    if args.subset:
        n = len(load_emb('openai-large', files('openai-large', 'questions')[0]))
        cut = {c['filename'] for c in chunks[:n]} & {c['filename'] for c in chunks[n:]}
        keep = np.array([i for i in range(n) if chunks[i]['filename'] not in cut])
        chunks = [chunks[i] for i in keep]
        inside = {c['filename'] for c in chunks}
        sets = {k: [q for q in v if q['filename'] in inside] for k, v in sets.items()}
        print(f'부분 비교: 청크 {len(chunks):,}, 질문 {len(sets["questions"])}')
    idx = BM25Index([all_tokens[i] for i in keep])
    K = max(KS)

    res, hits = {}, {}
    for qset, T in sets.items():
        masks = [np.array(firm_mask(chunks, extract_firms(q['question']))) for q in T]
        bm = [idx.scores(t) for t in tokenize([q['question'] for q in T], 'new')]
        for model in MODELS:
            fe, fq = files(model, qset)
            E = load_emb(model, fe)
            if E is None or not fq.exists() or (len(E) < len(keep) and not args.subset) or len(E) <= keep[-1]:
                continue
            Q = np.load(fq).astype(np.float32)
            if args.subset:
                ids = {q['id'] for q in sets[qset]}
                Q = Q[[j for j, q in enumerate(T0) if q['id'] in ids]]
            sims = Q @ E[keep].T
            vec, cvx = [], []
            for j in range(len(T)):
                m = masks[j]
                vec.append(np.argsort(-np.where(m, sims[j], -np.inf))[:K])
                cvx.append(np.argsort(-(0.5 * minmax(sims[j], m) + 0.5 * minmax(bm[j], m)))[:K])
            for mode, ords in (('vector', vec), ('convex_0.5', cvx)):
                r, h = score(ords, chunks, T)
                res.setdefault(qset, {}).setdefault(model, {})[mode] = r
                hits[qset, model, mode] = h
                print(f"{qset:15} {model:13} {mode:10} Hit@1 {r['hit@1']:.3f} @5 {r['hit@5']:.3f} {r['hit@5_ci95']} "
                      f"@10 {r['hit@10']:.3f} MRR {r['mrr@10']:.3f} | 표 {r['hit@5_table']} 차트 {r['hit@5_chart']} 본문 {r['hit@5_prose']}")

    res['paired_hit@5_vs_openai-small'] = {}
    for (qset, model, mode), h in hits.items():
        if model == BASE:
            continue
        d = h - hits[qset, BASE, mode]
        res['paired_hit@5_vs_openai-small'][f'{qset} {mode} {model}'] = {
            'diff': round(float(d.mean()), 3), 'ci95': boot(d), 'only_model': int((d > 0).sum()), 'only_base': int((d < 0).sum())}
        print(f"  {qset:15} {mode:10} {model} - {BASE}: {d.mean():+.3f} {boot(d)}")
    Path(__file__).with_name('embedding_results_subset.json' if args.subset else 'embedding_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
