"""
retriever_03_kure_hybrid.py
KURE 벡터 검색 + 키워드(BM25) 검색 결합 리트리버. eval/testset_v2에서 고른 설정을 그대로 앱에 옮겼다.

동작 (질문 1개)
  1. 증권사 사전 필터: 질문에 증권사 이름이 있으면 그 증권사 청크 안에서만 찾는다(metadata_filter, LLM 호출 없음).
     그 증권사 청크가 없으면 전체에서 찾는다.
  2. 벡터 검색: 질문을 KURE(ONNX)로 임베딩 → ChromaDB에서 상위 300개
  3. 키워드 검색: Kiwi 단어로 BM25 점수(메모리) → 상위 300개
  4. 결합: 두 후보를 합친 뒤, 모든 후보의 벡터 점수와 BM25 점수를 실제로 계산해
     각각 0~1로 맞추고(min-max) 벡터 0.8 + BM25 0.2로 더해 순위를 매긴다.
     (한쪽에만 나온 후보를 0점 처리하면 Hit@5가 0.830 → 0.798로 떨어졌다. 300개씩 실제 점수면 평가와 같은 0.830)
  5. 상위 k개를 LangChain Document로 돌려준다. metadata에 vector_score, bm25_score, retrieval_score를 넣는다.

평가 (94문항, Hit@5, 원래 / 바꿔 말한 질문): 벡터만 0.766 / 0.766, 이 결합 0.830 / 0.830.
  결합 가중치 0.8은 이 94문항으로 고른 임시값이라 새 시험지로 확정해야 한다.

기존 router.py와 함께 쓰는 법
  router.retrieve_with_meta / select_and_retrieve는 (ret1, ret2, all_docs, vectorstore) 튜플을 받아
  ret1.retrieve(r, q) / ret2.retrieve(r, q)를 부르고, 그 함수들은 r.invoke(q)만 쓴다.
  그래서 build_app_backend()가 이 리트리버를 ret1·ret2 자리에 넣은 튜플을 만들어 준다(라우터·보고서 코드는 그대로).

저장소: pipeline/ingest_kure.py가 만든 ChromaDB(data/vectorstore/chroma/kure_onnx/chunking_05_structure_S800)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from langchain_core.documents import Document

try:
    from .bm25 import BM25Index, tokenize
    from .metadata_filter import extract_firms
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.retriever.bm25 import BM25Index, tokenize
    from src.retriever.metadata_filter import extract_firms

# ── 설정 ──────────────────────────────────────────────────────────────────────
STRATEGY_NAME   = "retriever_03_kure_hybrid"
CHUNKING_NAME   = "chunking_05_structure_S800"
DB_PATH         = Path(__file__).resolve().parents[2] / "data" / "vectorstore" / "chroma" / "kure_onnx" / CHUNKING_NAME
COLLECTION_NAME = "research_reports"
TOKENS_FILE     = "bm25_tokens.json"
HNSW_SEARCH_EF  = 400
META_KEYS       = ("chunk_id", "filename", "source_firm", "report_date", "sector", "title", "analyst",
                   "rating", "target_price", "report_type", "chunk_index", "total_chunks", "section")
VECTOR_WEIGHT   = 0.8
CANDIDATES      = 300
DEFAULT_K       = 40
EXACT_MAX       = 2000   # 보고서 코드가 좁힌 범위가 이보다 작으면 ChromaDB 근사 검색 대신 전부 계산


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class KureHybridRetriever:
    def __init__(self, collection, embeddings, k: int = DEFAULT_K):
        import json
        self.col = collection
        self.emb = embeddings
        self.k = k
        data = collection.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.texts = data["documents"]
        self.metas = data["metadatas"]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.firm = np.array([m.get("source_firm") or "" for m in self.metas])
        tf = DB_PATH / TOKENS_FILE
        saved = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else {}
        missing = [i for i, cid in enumerate(self.ids) if cid not in saved]
        if missing:
            print(f"  BM25 단어 파일에 없는 청크 {len(missing):,}개를 나누는 중...")
            for i, t in zip(missing, tokenize([self.texts[i] for i in missing], "new")):
                saved[self.ids[i]] = t
        self.bm25 = BM25Index([saved[cid] for cid in self.ids])

    def __len__(self):
        return len(self.ids)

    def documents(self) -> list[Document]:
        return [self._doc(i) for i in range(len(self.ids))]

    def _doc(self, i: int, **scores) -> Document:
        m = dict(self.metas[i])
        m.setdefault("pdf_path", m.get("filename", ""))  # ret1의 중복 제거 키(pdf_path, chunk_index)
        m.update({k: float(v) for k, v in scores.items()})
        return Document(page_content=self.texts[i], metadata=m)

    def search(self, query: str, k: int | None = None, firms: list[str] | None = None,
               allowed: np.ndarray | None = None) -> list[Document]:
        """allowed: 이 청크들 안에서만 찾는다(True/False 배열). 보고서 코드가 섹터·기간·증권사로 먼저 좁힌 범위."""
        k = k or self.k
        base = allowed if allowed is not None else np.ones(len(self.ids), bool)
        firms = extract_firms(query) if firms is None else firms
        mask = base & np.isin(self.firm, firms) if firms else base
        if firms and not mask.any():
            print(f"  ⚠️  {firms} 청크가 없어 증권사 필터 없이 찾습니다")
            firms, mask = [], base
        if not mask.any():
            return []
        n = int(min(CANDIDATES, mask.sum()))

        q = np.asarray(self.emb.embed_query(query), dtype=np.float32)
        if allowed is not None and mask.sum() <= EXACT_MAX:
            # 좁은 범위: 벡터를 가져와 전부 계산(정확)
            ids = [self.ids[p] for p in np.where(mask)[0]]
            g = self.col.get(ids=ids, include=["embeddings"])
            sims = {self.pos[cid]: float(np.asarray(e, dtype=np.float32) @ q) for cid, e in zip(g["ids"], g["embeddings"])}
            vec_pos = sorted(sims, key=lambda p: -sims[p])[:n]
            vec_emb = {p: None for p in vec_pos}
        else:
            if allowed is not None:
                where = {"chunk_id": {"$in": [self.ids[p] for p in np.where(mask)[0]]}}
            else:
                where = {"source_firm": {"$in": firms}} if firms else None
            r = self.col.query(query_embeddings=[q.tolist()], n_results=n, where=where, include=["embeddings"])
            vec_pos = [self.pos[cid] for cid in r["ids"][0]]
            vec_emb = {p: np.asarray(e, dtype=np.float32) for p, e in zip(vec_pos, r["embeddings"][0])}
            sims = None

        bm_all = self.bm25.scores(tokenize([query], "new")[0])
        bm_pos = np.argsort(-np.where(mask, bm_all, -np.inf))[:n]

        cand = list(dict.fromkeys([*vec_pos, *map(int, bm_pos)]))
        if sims is not None:
            vs = np.array([sims[p] for p in cand])
        else:
            need = [self.ids[p] for p in cand if p not in vec_emb]
            if need:  # 키워드로만 나온 후보의 벡터를 가져와 벡터 점수를 실제로 계산
                g = self.col.get(ids=need, include=["embeddings"])
                vec_emb.update({self.pos[cid]: np.asarray(e, dtype=np.float32) for cid, e in zip(g["ids"], g["embeddings"])})
            vs = np.array([vec_emb[p] @ q for p in cand])
        bs = np.array([bm_all[p] for p in cand])
        total = VECTOR_WEIGHT * _minmax(vs) + (1 - VECTOR_WEIGHT) * _minmax(bs)
        order = np.argsort(-total)[:k]
        return [self._doc(cand[j], vector_score=vs[j], bm25_score=bs[j], retrieval_score=total[j]) for j in order]

    def invoke(self, query: str) -> list[Document]:
        return self.search(query)

    def restrict(self, docs: list[Document], k: int | None = None) -> "_Restricted":
        """docs(보고서 코드가 섹터·기간·증권사로 먼저 거른 청크) 안에서만 찾는 리트리버.
        예전 방식은 이 자리에서 LangChain BM25+벡터 앙상블을 새로 만들었다(reportcreator/retrieval.py)."""
        mask = np.zeros(len(self.ids), bool)
        for d in docs:
            p = self.pos.get(d.metadata.get("chunk_id"))
            if p is not None:
                mask[p] = True
        return _Restricted(self, mask, k or self.k)


class _Restricted:
    def __init__(self, parent: KureHybridRetriever, mask: np.ndarray, k: int):
        self.parent, self.mask, self.k = parent, mask, k

    def invoke(self, query: str) -> list[Document]:
        return self.parent.search(query, k=self.k, allowed=self.mask)


def exists() -> bool:
    return DB_PATH.exists() and any(DB_PATH.iterdir())


def build(k: int = DEFAULT_K) -> KureHybridRetriever:
    import chromadb
    from src.embedding.embedding_05_kure_onnx import get_embeddings
    if not exists():
        raise FileNotFoundError(f"KURE ChromaDB가 없습니다: {DB_PATH}\n먼저 uv run python pipeline/ingest_kure.py build 를 실행하세요.")
    col = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION_NAME)
    return KureHybridRetriever(col, get_embeddings(), k=k)


def build_app_backend(k: int = DEFAULT_K):
    """router.py가 받는 (ret1, ret2, all_docs, vectorstore) 튜플과 청크 수.
    ret1(점수 기반)·ret2(증권사별 균등) 자리에 모두 이 리트리버를 넣는다. ret2.retrieve는 결과를 증권사별로 나눠 담는다."""
    r = build(k=k)
    return (r, r, r.documents(), r.col), len(r)
