"""벡터 DB 비교: ChromaDB vs Qdrant(로컬 모드, 서버 없음). 프로젝트 .venv에서 실행. 무료(API 호출 없음).

  python eval/testset_v2/serving/bench_vectordb.py --db chroma
  python eval/testset_v2/serving/bench_vectordb.py --db qdrant
  python eval/testset_v2/serving/bench_vectordb.py --db chroma --ef 200   (ChromaDB 근사 검색 정확도 올리기)
  (DB마다 따로 실행한다: 메모리를 따로 재고, 서로의 캐시 영향을 없애려고)
데이터: data/chunks_v2/S800_fixed (청크 26,333개, Colab KURE 벡터), 질문 188개(원래 94 + 바꾼 94, Colab KURE 벡터)
시험용 DB 위치: data/vectordb_bench/<db>/ (매번 지우고 새로 만든다)

잰 것
  1. 적재 : 26,333개를 넣는 시간, 디스크 크기, 다시 열기 시간, 열 때 늘어난 메모리
  2. 정확도 : 증권사 사전 필터를 건 벡터 검색 상위 10·100개가 정확 계산(numpy로 전부 곱하기)과 몇 % 같은가(재현율)
  3. 점수 : Hit@5
     vector       DB 벡터 검색만
     cand_0.8     DB 벡터 상위 100 + BM25 상위 100을 합친 후보 안에서 벡터 0.8 + BM25 0.2 결합(앱에서 쓸 방식)
                  (평가 때는 증권사 범위 전체 청크로 결합했다 → 기준 'exact_convex_0.8'과 비교)
     Qdrant만 : 키워드 검색을 DB 안에 넣은 경우
       q_sparse        Qdrant 희소 벡터(Kiwi 단어, BM25 방식 가중치 + Qdrant의 IDF)만
       q_cand_0.8      DB 벡터 상위 100 + Qdrant 희소 상위 100을 우리 코드로 결합
       q_dbsf / q_rrf  Qdrant 안에서 결합(가중치 없음, DBSF=점수 분포 정규화, RRF=순위 결합)
  4. 속도 : 질문 1개 검색 시간(원래 질문 94개, 앞 3개 제외) 중앙값
  5. 추가·삭제 : 리포트 1개의 청크를 지우고 다시 넣는 시간. ChromaDB는 BM25 색인을 메모리에서 다시 만들어야 한다(그 시간도 잰다)
결과: eval/testset_v2/serving/vectordb_results.json (DB별로 합쳐 저장)
"""
import argparse
import json
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_bm25 import minmax  # noqa: E402
from eval.testset_v2.eval_chunking import CACHE, TESTSET  # noqa: E402
from eval.testset_v2.eval_embedding import score  # noqa: E402
from src.retriever.bm25 import BM25Index, tokenize  # noqa: E402
from src.retriever.metadata_filter import extract_firms, firm_mask  # noqa: E402

D = CACHE / 'S800_fixed'
OUT = ROOT / 'data/vectordb_bench'
RES = Path(__file__).with_name('vectordb_results.json')
TOP = 100
W = 0.8
K1, B = 1.5, 0.75
META = ('chunk_id', 'filename', 'source_firm', 'report_date', 'sector', 'title', 'report_type', 'chunk_index')


def dir_mb(p):
    return round(sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file()) / 1e6)


def fuse(vec, kw, w=W):
    """후보 합집합 안에서 min-max 정규화 후 가중합. vec/kw: {청크번호: 점수}. 한쪽에 없는 후보는 그쪽 최저점(정규화 0)"""
    ids = list(set(vec) | set(kw))
    def norm(d):
        if not d:
            return np.zeros(len(ids))
        lo, hi = min(d.values()), max(d.values())
        return np.array([(d[i] - lo) / (hi - lo) if i in d and hi > lo else 0.0 for i in ids])
    s = w * norm(vec) + (1 - w) * norm(kw)
    return [ids[j] for j in np.argsort(-s)]


def recall(a, b, k):
    return len(set(a[:k]) & set(b[:k])) / max(1, min(k, len(a)))


class Chroma:
    name = 'chroma'

    def __init__(self, path, ef=None):
        import chromadb
        self.path = path
        self.c = chromadb.PersistentClient(path=str(path))
        meta = {'hnsw:space': 'cosine'}
        if ef:
            meta['hnsw:search_ef'] = ef  # 기본 10. 검색할 때 살펴보는 후보 수(클수록 정확, 느림)
        self.col = self.c.get_or_create_collection('reports', metadata=meta)

    def add(self, idx, chunks, E):
        for s in range(0, len(idx), 1000):
            ii = idx[s:s + 1000]
            self.col.add(ids=[str(i) for i in ii], embeddings=E[ii].tolist(), documents=[chunks[i]['text'] for i in ii],
                         metadatas=[{k: chunks[i][k] for k in META if chunks[i].get(k) is not None} for i in ii])

    def count(self):
        return self.col.count()

    def search(self, q, firms, k=TOP):
        where = {'source_firm': {'$in': firms}} if firms else None
        r = self.col.query(query_embeddings=[q.tolist()], n_results=k, where=where, include=['distances'])
        return {int(i): 1 - d for i, d in zip(r['ids'][0], r['distances'][0])}

    def delete_file(self, fn):
        self.col.delete(where={'filename': fn})


class Qdrant:
    name = 'qdrant'

    def __init__(self, path, vocab=None):
        from qdrant_client import QdrantClient, models
        self.m = models
        self.path = path
        self.c = QdrantClient(path=str(path))
        self.vocab = vocab
        if not self.c.collection_exists('reports'):
            self.c.create_collection('reports', vectors_config={'dense': models.VectorParams(size=1024, distance=models.Distance.COSINE)},
                                     sparse_vectors_config={'bm25': models.SparseVectorParams(modifier=models.Modifier.IDF)})

    def sparse_doc(self, toks, avgdl):
        tf = Counter(t for t in toks if t in self.vocab)
        dl = len(toks)
        ids = [self.vocab[t] for t in tf]
        vals = [n * (K1 + 1) / (n + K1 * (1 - B + B * dl / avgdl)) for n in tf.values()]
        return self.m.SparseVector(indices=ids, values=vals)

    def sparse_query(self, toks):
        tf = Counter(t for t in toks if t in self.vocab)
        return self.m.SparseVector(indices=[self.vocab[t] for t in tf], values=[float(n) for n in tf.values()])

    def add(self, idx, chunks, E, tokens, avgdl):
        m = self.m
        for s in range(0, len(idx), 512):
            ii = idx[s:s + 512]
            self.c.upsert('reports', [m.PointStruct(id=int(i), vector={'dense': E[i].tolist(), 'bm25': self.sparse_doc(tokens[i], avgdl)},
                                                    payload={**{k: chunks[i][k] for k in META if chunks[i].get(k) is not None}, 'text': chunks[i]['text']})
                                      for i in ii])

    def count(self):
        return self.c.count('reports').count

    def _filter(self, firms):
        m = self.m
        return m.Filter(must=[m.FieldCondition(key='source_firm', match=m.MatchAny(any=firms))]) if firms else None

    def search(self, q, firms, k=TOP):
        r = self.c.query_points('reports', query=q.tolist(), using='dense', query_filter=self._filter(firms), limit=k)
        return {p.id: p.score for p in r.points}

    def sparse(self, toks, firms, k=TOP):
        r = self.c.query_points('reports', query=self.sparse_query(toks), using='bm25', query_filter=self._filter(firms), limit=k)
        return {p.id: p.score for p in r.points}

    def fused(self, q, toks, firms, fusion, k=10):
        m, f = self.m, self._filter(firms)
        r = self.c.query_points('reports', prefetch=[m.Prefetch(query=q.tolist(), using='dense', filter=f, limit=TOP),
                                                     m.Prefetch(query=self.sparse_query(toks), using='bm25', filter=f, limit=TOP)],
                                query=m.FusionQuery(fusion=fusion), query_filter=f, limit=k)
        return [p.id for p in r.points]

    def delete_file(self, fn):
        m = self.m
        self.c.delete('reports', m.FilterSelector(filter=m.Filter(must=[m.FieldCondition(key='filename', match=m.MatchValue(value=fn))])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True, choices=['chroma', 'qdrant'])
    ap.add_argument('--ef', type=int, help='ChromaDB hnsw:search_ef (기본 10)')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')

    chunks = [json.loads(l) for l in open(D / 'chunks.jsonl', encoding='utf-8')]
    E = np.load(D / 'emb_kure.npy').astype(np.float32)
    tokens = json.loads((D / 'bm25_tokens_new.json').read_text(encoding='utf-8'))
    T0 = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    para = {x['id']: x['question_para'] for x in json.loads((TESTSET.parent / 'paraphrased.json').read_text(encoding='utf-8'))}
    qsets = {'questions': T0, 'questions_para': [{**q, 'question': para[q['id']]} for q in T0]}
    Qv = {qs: np.load(D / f'{qs}_emb_kure.npy').astype(np.float32) for qs in qsets}
    qtok = {qs: tokenize([q['question'] for q in T], 'new') for qs, T in qsets.items()}
    firms = {qs: [extract_firms(q['question']) for q in T] for qs, T in qsets.items()}
    N = len(chunks)
    res = {}

    # 기준: 정확 계산 + 우리 BM25(메모리)
    t0 = time.perf_counter()
    bm = BM25Index(tokens)
    res['bm25_rebuild_s'] = round(time.perf_counter() - t0, 1)
    exact, ours_bm = {}, {}
    for qs, T in qsets.items():
        rows = {'vector': [], 'convex': [], 'cand': []}
        exact[qs], ours_bm[qs] = [], []
        for j, q in enumerate(T):
            m = np.array(firm_mask(chunks, firms[qs][j]))
            vs = np.where(m, E @ Qv[qs][j], -np.inf)
            bs = bm.scores(qtok[qs][j])
            vo = list(np.argsort(-vs)[:TOP])
            bo = list(np.argsort(-np.where(m, bs, -np.inf))[:TOP])
            exact[qs].append(vo)
            ours_bm[qs].append({int(i): float(bs[i]) for i in bo})
            rows['vector'].append(vo[:10])
            rows['convex'].append(np.argsort(-(W * minmax(E @ Qv[qs][j], m) + (1 - W) * minmax(bs, m)))[:10])
            rows['cand'].append(fuse({int(i): float(vs[i]) for i in vo}, ours_bm[qs][-1])[:10])
        res.setdefault('exact', {})[qs] = {'vector': score(rows['vector'], chunks, T)[0]['hit@5'],
                                           'exact_convex_0.8': score(rows['convex'], chunks, T)[0]['hit@5'],
                                           'exact_cand_0.8': score(rows['cand'], chunks, T)[0]['hit@5'],
                                           'bm25_ours': score([list(d)[:10] for d in ours_bm[qs]], chunks, T)[0]['hit@5']}
    print('기준(정확 계산)', res['exact'], f"| BM25 색인 다시 만들기 {res['bm25_rebuild_s']}초", flush=True)

    # 1. 적재
    key = args.db + (f'_ef{args.ef}' if args.ef else '')
    path = OUT / key
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    vocab = {t: i for i, t in enumerate(sorted({t for ts in tokens for t in ts}))}
    avgdl = sum(map(len, tokens)) / N
    proc = psutil.Process()
    db = Chroma(path, args.ef) if args.db == 'chroma' else Qdrant(path, vocab)
    t0 = time.perf_counter()
    if args.db == 'chroma':
        db.add(list(range(N)), chunks, E)
    else:
        db.add(list(range(N)), chunks, E, tokens, avgdl)
    res['build_s'] = round(time.perf_counter() - t0, 1)
    res['count'] = db.count()
    del db
    import gc
    gc.collect()
    res['disk_mb'] = dir_mb(path)
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    db = Chroma(path, args.ef) if args.db == 'chroma' else Qdrant(path, vocab)
    db.count()
    res['open_s'] = round(time.perf_counter() - t0, 1)
    db.search(Qv['questions'][0], [])
    res['open_mem_mb'] = round((proc.memory_info().rss - rss0) / 1e6)
    print(f"적재 {res['build_s']}초, {res['count']:,}개, 디스크 {res['disk_mb']}MB, 다시 열기 {res['open_s']}초, 메모리 +{res['open_mem_mb']}MB", flush=True)

    # 2~4. 정확도, 점수, 속도
    for qs, T in qsets.items():
        r = {}
        rows, times = {'vector': [], 'cand_0.8': []}, []
        rec10, rec100 = [], []
        if args.db == 'qdrant':
            rows.update({'q_sparse': [], 'q_cand_0.8': [], 'q_dbsf': [], 'q_rrf': []})
            stimes, ftimes, sp_overlap = [], [], []
        for j in range(len(T)):
            t0 = time.perf_counter()
            v = db.search(Qv[qs][j], firms[qs][j])
            times.append(time.perf_counter() - t0)
            vo = sorted(v, key=lambda i: -v[i])
            rec10.append(recall(exact[qs][j], vo, 10))
            rec100.append(recall(exact[qs][j], vo, 100))
            rows['vector'].append(vo[:10])
            rows['cand_0.8'].append(fuse(v, ours_bm[qs][j])[:10])
            if args.db == 'qdrant':
                t0 = time.perf_counter()
                s = db.sparse(qtok[qs][j], firms[qs][j])
                stimes.append(time.perf_counter() - t0)
                so = sorted(s, key=lambda i: -s[i])
                sp_overlap.append(recall(list(ours_bm[qs][j]), so, 10))
                rows['q_sparse'].append(so[:10])
                rows['q_cand_0.8'].append(fuse(v, s)[:10])
                t0 = time.perf_counter()
                rows['q_dbsf'].append(db.fused(Qv[qs][j], qtok[qs][j], firms[qs][j], db.m.Fusion.DBSF))
                ftimes.append(time.perf_counter() - t0)
                rows['q_rrf'].append(db.fused(Qv[qs][j], qtok[qs][j], firms[qs][j], db.m.Fusion.RRF))
        r['recall@10'] = round(float(np.mean(rec10)), 4)
        r['recall@100'] = round(float(np.mean(rec100)), 4)
        r['hit@5'] = {mode: score(o, chunks, T)[0]['hit@5'] for mode, o in rows.items()}
        if qs == 'questions':
            r['vector_ms_median'] = round(statistics.median(times[3:]) * 1000, 1)
            if args.db == 'qdrant':
                r['sparse_ms_median'] = round(statistics.median(stimes[3:]) * 1000, 1)
                r['fused_ms_median'] = round(statistics.median(ftimes[3:]) * 1000, 1)
        if args.db == 'qdrant':
            r['sparse_top10_overlap_with_ours'] = round(float(np.mean(sp_overlap)), 3)
        res[qs] = r
        print(qs, r, flush=True)

    # 5. 추가·삭제: 청크가 가장 많은 리포트 1개
    fn = Counter(c['filename'] for c in chunks).most_common(1)[0][0]
    idx = [i for i, c in enumerate(chunks) if c['filename'] == fn]
    t0 = time.perf_counter()
    db.delete_file(fn)
    res['delete_s'] = round(time.perf_counter() - t0, 2)
    after_del = db.count()
    t0 = time.perf_counter()
    if args.db == 'chroma':
        db.add(idx, chunks, E)
    else:
        db.add(idx, chunks, E, tokens, avgdl)
    res['readd_s'] = round(time.perf_counter() - t0, 2)
    res['readd'] = {'report': fn, 'chunks': len(idx), 'count_after_delete': after_del, 'count_after_readd': db.count()}
    print(f"리포트 1개({len(idx)}청크) 삭제 {res['delete_s']}초, 다시 넣기 {res['readd_s']}초, 개수 {N:,}→{after_del:,}→{db.count():,}", flush=True)

    allres = json.loads(RES.read_text(encoding='utf-8')) if RES.exists() else {}
    allres[key] = res
    RES.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
