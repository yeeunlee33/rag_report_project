"""정제 데이터 수정(URL 제거, 2단 기사 순서) 전후의 검색 점수 비교. 프로젝트 .venv에서 실행. 무료(API 호출 없음).

  전 : data/chunks_v2/S800        (11-17 청크) + emb_kure.npy (Colab, 11-18)
  후 : data/chunks_v2/S800_fixed  (prepare_final.py) + emb_kure.npy (colab_embed_kure.ipynb)
모두 KURE-v1, 증권사 사전 필터, 새 토크나이저 BM25. 질문 벡터는 각 폴더와 같은 Colab 실행에서 만든 것.
검색 방식: vector / convex_0.5 / convex_v0.8 (벡터 0.8 + BM25 0.2, 임시 채택안)
결과: eval/testset_v2/serving/final_results.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_bm25 import minmax  # noqa: E402
from eval.testset_v2.eval_chunking import CACHE, KS, TESTSET, boot  # noqa: E402
from eval.testset_v2.eval_embedding import score  # noqa: E402
from src.retriever.bm25 import BM25Index, tokenize  # noqa: E402
from src.retriever.metadata_filter import extract_firms, firm_mask  # noqa: E402

SETS = {'before': (CACHE / 'S800', CACHE / 'questions_emb_kure.npy', CACHE / 'questions_para_emb_kure.npy'),
        'after': (CACHE / 'S800_fixed', CACHE / 'S800_fixed/questions_emb_kure.npy', CACHE / 'S800_fixed/questions_para_emb_kure.npy')}
MODES = {'vector': 1.0, 'convex_0.5': 0.5, 'convex_v0.8': 0.8}


def tokens(d, chunks):
    f = d / 'bm25_tokens_new.json'
    if f.exists():
        return json.loads(f.read_text(encoding='utf-8'))
    t = tokenize([c['text'] for c in chunks], 'new')
    f.write_text(json.dumps(t, ensure_ascii=False), encoding='utf-8')
    return t


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    T0 = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    para = {x['id']: x['question_para'] for x in json.loads((TESTSET.parent / 'paraphrased.json').read_text(encoding='utf-8'))}
    qsets = {'questions': T0, 'questions_para': [{**q, 'question': para[q['id']]} for q in T0]}
    res, hits = {}, {}
    for name, (d, fq, fqp) in SETS.items():
        chunks = [json.loads(l) for l in open(d / 'chunks.jsonl', encoding='utf-8')]
        E = np.load(d / 'emb_kure.npy').astype(np.float32)
        idx = BM25Index(tokens(d, chunks))
        for qs, T in qsets.items():
            Q = np.load(fq if qs == 'questions' else fqp).astype(np.float32)
            sims = Q @ E.T
            bm = [idx.scores(t) for t in tokenize([q['question'] for q in T], 'new')]
            masks = [np.array(firm_mask(chunks, extract_firms(q['question']))) for q in T]
            for mode, w in MODES.items():
                orders = []
                for j, m in enumerate(masks):
                    s = np.where(m, sims[j], -np.inf) if w == 1.0 else w * minmax(sims[j], m) + (1 - w) * minmax(bm[j], m)
                    orders.append(np.argsort(-s)[:max(KS)])
                r, h = score(orders, chunks, T)
                res.setdefault(name, {}).setdefault(qs, {})[mode] = r
                hits[name, qs, mode] = h
                print(f"{name:6} {qs:15} {mode:11} Hit@1 {r['hit@1']:.3f} @5 {r['hit@5']:.3f} {r['hit@5_ci95']} @10 {r['hit@10']:.3f} "
                      f"MRR {r['mrr@10']:.3f} | 표 {r['hit@5_table']} 차트 {r['hit@5_chart']} 본문 {r['hit@5_prose']}")
    res['paired_hit@5_after_minus_before'] = {}
    for qs in qsets:
        for mode in MODES:
            dlt = hits['after', qs, mode] - hits['before', qs, mode]
            ids_up = [T0[j]['id'] for j in np.where(dlt > 0)[0]]
            ids_down = [T0[j]['id'] for j in np.where(dlt < 0)[0]]
            res['paired_hit@5_after_minus_before'][f'{qs} {mode}'] = {'diff': round(float(dlt.mean()), 3), 'ci95': boot(dlt),
                                                                     'up': ids_up, 'down': ids_down}
            print(f'  {qs:15} {mode:11} 후-전 {dlt.mean():+.3f} {boot(dlt)}  좋아짐 {ids_up}  나빠짐 {ids_down}')
    Path(__file__).with_name('final_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
