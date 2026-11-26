"""
pipeline/ingest_kure.py
KURE 검색용 ChromaDB 만들기 / 리포트 추가. 기존 pipeline/ingest.py(OpenAI 등 임베딩 비교용)와 별개다.

  1) 처음 만들기: Colab에서 만든 벡터를 그대로 넣는다(임베딩 계산 없음, 약 1분)
     uv run python pipeline/ingest_kure.py build
       입력: data/chunks_v2/S800_fixed/chunks.jsonl, emb_kure.npy, bm25_tokens_new.json
             (eval/testset_v2/serving/prepare_final.py → colab_embed_kure.ipynb)
  2) 리포트 추가·교체: 새 청크 파일을 받아 이 PC에서 ONNX로 임베딩해 넣는다
     uv run python pipeline/ingest_kure.py add <chunks.jsonl>
       같은 리포트(filename)의 기존 청크는 지우고 새로 넣는다(같은 리포트를 다시 넣어도 중복되지 않음).
       청크 파일은 src/processing/chunking/chunking_05_structure.chunk_reports(reports, 'S800') 형식.
       리포트 10개(청크 약 650개)에 20~30분. 수백 개 이상이면 Colab으로 만들어 build를 다시 하는 편이 빠르다.
  3) 리포트 삭제
     uv run python pipeline/ingest_kure.py delete <filename> [<filename> ...]

저장 위치: data/vectorstore/chroma/kure_onnx/chunking_05_structure_S800/
  - ChromaDB 컬렉션 research_reports: id = chunk_id, 문서 = 청크 글(머리말 포함), 메타데이터 = 리포트 정보
    거리: 코사인. hnsw:search_ef 400 — 기본값(10)은 증권사 필터 검색에서 정답을 놓쳐 Hit@5가 5점 떨어졌다
    (eval/testset_v2/README.md "벡터 DB 비교").
  - bm25_tokens.json: 청크별 키워드 검색용 단어(Kiwi). 앱이 켜질 때마다 2만여 청크를 다시 나누지 않으려고 저장해 둔다.
실행 비용: 없음
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever.retriever_03_kure_hybrid import (  # noqa: E402
    COLLECTION_NAME, DB_PATH, HNSW_SEARCH_EF, META_KEYS, TOKENS_FILE,
)

SOURCE = PROJECT_ROOT / "data" / "chunks_v2" / "S800_fixed"
BATCH = 1000


def open_collection(create: bool = False):
    import chromadb
    DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_PATH))
    if create:
        return client.get_or_create_collection(
            COLLECTION_NAME, metadata={"hnsw:space": "cosine", "hnsw:search_ef": HNSW_SEARCH_EF})
    return client.get_collection(COLLECTION_NAME)


def meta(c: dict) -> dict:
    # ChromaDB는 None 값을 받지 않는다
    return {k: c[k] for k in META_KEYS if c.get(k) is not None}


def put(col, chunks: list[dict], emb: np.ndarray):
    for s in range(0, len(chunks), BATCH):
        part = chunks[s:s + BATCH]
        col.add(ids=[c["chunk_id"] for c in part], embeddings=emb[s:s + BATCH].tolist(),
                documents=[c["text"] for c in part], metadatas=[meta(c) for c in part])


def load_tokens() -> dict:
    f = DB_PATH / TOKENS_FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save_tokens(tokens: dict):
    (DB_PATH / TOKENS_FILE).write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")


def build():
    import chromadb
    chunks = [json.loads(l) for l in open(SOURCE / "chunks.jsonl", encoding="utf-8")]
    emb = np.load(SOURCE / "emb_kure.npy").astype(np.float32)
    toks = json.loads((SOURCE / "bm25_tokens_new.json").read_text(encoding="utf-8"))
    assert len(chunks) == len(emb) == len(toks), "청크·벡터·단어 개수가 다르다"
    if DB_PATH.exists():
        client = chromadb.PersistentClient(path=str(DB_PATH))
        if COLLECTION_NAME in [c.name for c in client.list_collections()]:
            client.delete_collection(COLLECTION_NAME)
            print(f"기존 컬렉션을 지우고 다시 만듭니다: {DB_PATH}")
    col = open_collection(create=True)
    t0 = time.time()
    put(col, chunks, emb)
    save_tokens({c["chunk_id"]: t for c, t in zip(chunks, toks)})
    print(f"완료: {col.count():,}개 청크, {time.time() - t0:.0f}초 → {DB_PATH}")


def delete(col, filenames: list[str]) -> int:
    tokens = load_tokens()
    n = 0
    for fn in filenames:
        ids = col.get(where={"filename": fn}, include=[])["ids"]
        if ids:
            col.delete(ids=ids)
            for i in ids:
                tokens.pop(i, None)
            n += len(ids)
    save_tokens(tokens)
    return n


def add(path: Path):
    from src.embedding.embedding_05_kure_onnx import get_embeddings
    from src.retriever.bm25 import tokenize
    chunks = [json.loads(l) for l in open(path, encoding="utf-8")]
    col = open_collection()
    files = sorted({c["filename"] for c in chunks})
    removed = delete(col, files)
    print(f"리포트 {len(files)}개, 청크 {len(chunks):,}개 (기존 청크 {removed:,}개 교체)")
    t0 = time.time()
    emb = get_embeddings().encode([c["text"] for c in chunks])
    print(f"  임베딩 {time.time() - t0:.0f}초")
    put(col, chunks, emb)
    tokens = load_tokens()
    tokens.update({c["chunk_id"]: t for c, t in zip(chunks, tokenize([c["text"] for c in chunks], "new"))})
    save_tokens(tokens)
    print(f"완료: 전체 {col.count():,}개 청크. 앱을 다시 켜면 반영됩니다.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    a = sub.add_parser("add")
    a.add_argument("chunks", type=Path)
    d = sub.add_parser("delete")
    d.add_argument("filenames", nargs="+")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "build":
        build()
    elif args.cmd == "add":
        add(args.chunks)
    else:
        col = open_collection()
        print(f"{delete(col, args.filenames):,}개 청크 삭제, 전체 {col.count():,}개")


if __name__ == "__main__":
    main()
