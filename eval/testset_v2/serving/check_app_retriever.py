"""앱에 붙인 검색(src/retriever/retriever_03_kure_hybrid.py)이 평가 점수와 같은지 확인. 프로젝트 .venv에서 실행. 무료.

평가 스크립트와 다른 점은 앱과 똑같이 동작한다는 것뿐이다:
  질문 벡터를 미리 만든 파일이 아니라 ONNX로 그 자리에서 만들고, ChromaDB(search_ef 400)에서 후보 300개를 받아,
  BM25 후보 300개와 합친 뒤 두 점수를 실제로 계산해 벡터 0.8 + BM25 0.2로 결합한다.
기대값(eval_final.py, 정확 계산): 벡터 0.8 결합 Hit@5 0.830 / 0.830
  python eval/testset_v2/serving/check_app_retriever.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_chunking import CACHE, TESTSET  # noqa: E402
from eval.testset_v2.eval_embedding import score  # noqa: E402
from src.retriever import retriever_03_kure_hybrid as R  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    chunks = [json.loads(l) for l in open(CACHE / 'S800_fixed/chunks.jsonl', encoding='utf-8')]
    pos = {c['chunk_id']: i for i, c in enumerate(chunks)}
    T0 = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    para = {x['id']: x['question_para'] for x in json.loads((TESTSET.parent / 'paraphrased.json').read_text(encoding='utf-8'))}
    qsets = {'questions': T0, 'questions_para': [{**q, 'question': para[q['id']]} for q in T0]}

    t0 = time.perf_counter()
    r = R.build(k=10)
    print(f'리트리버 준비 {time.perf_counter() - t0:.1f}초, 청크 {len(r):,}개')
    res = {}
    for qs, T in qsets.items():
        orders, times = [], []
        for q in T:
            t0 = time.perf_counter()
            docs = r.search(q['question'])
            times.append(time.perf_counter() - t0)
            orders.append([pos[d.metadata['chunk_id']] for d in docs])
        s = score(orders, chunks, T)[0]
        res[qs] = {'hit@1': s['hit@1'], 'hit@5': s['hit@5'], 'hit@10': s['hit@10'], 'mrr@10': s['mrr@10'],
                   'search_ms_median': round(statistics.median(times[3:]) * 1000), 'search_ms_p95': round(float(np.percentile(times, 95)) * 1000)}
        print(qs, res[qs])
    Path(__file__).with_name('app_retriever_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
