"""증권사 메타데이터 필터 비교 (검색 단계). 프로젝트 .venv에서 실행.

청크·임베딩은 eval_chunking.py가 저장한 data/chunks_v2/<variant>/를 그대로 쓴다(추가 비용 없음).
질문 임베딩만 새로 만든다(99문항, 약 2,000토큰, text-embedding-3-small → 약 $0.00004). 한 번 만들면 저장해 다시 쓴다.

비교
  none : 필터 없음 (전체 405개 리포트에서 검색)
  post : 기존 router.py 방식 — 전체에서 상위 40개를 뽑은 뒤 질문 속 증권사 청크만 남김(남는 게 없으면 원래 결과)
  pre  : 새 방식 — 질문 속 증권사 청크로 범위를 먼저 좁힌 뒤 상위 k개
증권사 추출은 두 방식 모두 src/retriever/metadata_filter.extract_firms(규칙)를 써서, 차이가 '거르는 시점'에서만 나게 했다.
(기존 router.py는 LLM으로 추출하고 '대신증권'을 'DS투자증권'으로 바꾸는 오류가 있다. 이 차이는 따로 센다.)

사용: python eval/testset_v2/eval_filter.py → filter_results.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_chunking import CACHE, KS, TESTSET, boot, embed, first_rank  # noqa: E402
from src.retriever.metadata_filter import extract_firms, firm_mask  # noqa: E402

VARIANTS = ['R600', 'S800']
POST_K = 40


def question_embeddings(T, field='question', name='questions'):
    f = CACHE / f'{name}_emb.npy'
    meta = CACHE / f'{name}.json'
    qs = [q[field] for q in T]
    if f.exists() and json.loads(meta.read_text(encoding='utf-8')) == qs:
        return np.load(f)
    load_dotenv(ROOT / '.env')
    from openai import OpenAI
    e, tok = embed(OpenAI(max_retries=0), qs)
    print(f'질문 임베딩 {tok:,}토큰')
    np.save(f, e)
    meta.write_text(json.dumps(qs, ensure_ascii=False), encoding='utf-8')
    return e


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    T = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    qemb = question_embeddings(T)
    firms = [extract_firms(q['question']) for q in T]
    ext = {'correct_single': sum(f == [q['firm']] for f, q in zip(firms, T)),
           'none_found': sum(not f for f in firms),
           'wrong': [(q['id'], q['firm'], f) for f, q in zip(firms, T) if f and q['firm'] not in f]}
    print(f"증권사 추출: 정확 {ext['correct_single']}/{len(T)}, 못 찾음 {ext['none_found']}, 틀림 {len(ext['wrong'])}")

    res = {'firm_extraction': ext}
    for v in VARIANTS:
        d = CACHE / v
        chunks = [json.loads(l) for l in open(d / 'chunks.jsonl', encoding='utf-8')]
        emb = np.load(d / 'emb.npy').astype(np.float32)
        sims = qemb @ emb.T
        firm_of = np.array([c['source_firm'] for c in chunks])
        orders = {'none': [], 'post': [], 'pre': []}
        for j in range(len(T)):
            full = np.argsort(-sims[j])
            orders['none'].append(full[:max(KS)])
            top = full[:POST_K]
            kept = [i for i in top if not firms[j] or firm_of[i] in firms[j]]
            orders['post'].append(np.array(kept if kept else top)[:max(KS)])
            m = np.array(firm_mask(chunks, firms[j]))
            s = np.where(m, sims[j], -np.inf)
            orders['pre'].append(np.argsort(-s)[:max(KS)])
        res[v] = {}
        hits = {}
        for mode, ords in orders.items():
            rk = [first_rank(o, chunks, q, True) for o, q in zip(ords, T)]
            hits[mode] = np.array([x is not None and x <= 5 for x in rk], float)
            r = {f'hit@{k}': round(float(np.mean([x is not None and x <= k for x in rk])), 3) for k in KS}
            r['mrr@10'] = round(float(np.mean([1 / x if x else 0 for x in rk])), 3)
            r['hit@5_ci95'] = boot(hits[mode])
            for t in ('table', 'chart', 'prose'):
                idx = [j for j, q in enumerate(T) if q['type'] == t]
                r[f'hit@5_{t}'] = f"{int(hits[mode][idx].sum())}/{len(idx)}"
            # 상위 5개 중 정답 리포트가 아닌 다른 리포트에서 온 청크 비율
            r['top5_wrong_report'] = round(float(np.mean([chunks[i]['filename'] != q['filename']
                                                          for o, q in zip(ords, T) for i in o[:5]])), 3)
            res[v][mode] = r
            print(f"{v:5} {mode:4} Hit@1 {r['hit@1']:.2f} @5 {r['hit@5']:.2f} @10 {r['hit@10']:.2f} MRR {r['mrr@10']:.2f} "
                  f"| 표 {r['hit@5_table']} 차트 {r['hit@5_chart']} 본문 {r['hit@5_prose']} | 상위5 다른리포트 {r['top5_wrong_report']:.2f}")
        res[v]['pre_minus_none_hit@5_ci95'] = boot(hits['pre'] - hits['none'])
        res[v]['pre_minus_post_hit@5_ci95'] = boot(hits['pre'] - hits['post'])
    Path(__file__).with_name('filter_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
