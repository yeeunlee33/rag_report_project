"""
embedding_05_kure_onnx.py
KURE-v1(nlpai-lab, bge-m3를 한국어 검색용으로 추가 학습) 임베딩 전략 — ONNX로 앱 안에서 실행

제공:
  - get_embeddings()  → KureOnnxEmbeddings (LangChain Embeddings 인터페이스, 한 번만 불러와 재사용)
  - STRATEGY_NAME

왜 ONNX인가 (eval/testset_v2/README.md "앱에서 질문을 임베딩하는 방법 비교")
  - Windows에서 PyTorch를 프로젝트 패키지와 한 프로그램에 올리면 OpenMP 충돌로 죽는다.
  - 그래서 PyTorch 환경(.venv-embed)에서 한 번 ONNX로 변환해 두고(eval/testset_v2/serving/export_onnx.py),
    앱은 onnxruntime + tokenizers만으로 실행한다. PyTorch와 벡터가 같다(코사인 1.0000).
  - 질문 1개 약 0.1초, 따로 켜 둘 프로그램 없음. 메모리 약 1.5GB.
  - 청크 대량 임베딩(수천 개 이상)은 CPU로 오래 걸리므로 Colab GPU에서 만든다
    (eval/testset_v2/serving/colab_embed_kure.ipynb). 리포트 몇 개 추가 정도는 이 모듈로 충분하다.

모델 파일: data/serving/kure-onnx/ (model.onnx, model.onnx.data, tokenizer.json, info.json, gitignore)
출력: 길이 1로 정규화한 1024차원 벡터(CLS 풀링). 질문·청크 모두 접두어 없음.
실행 비용: 없음(내 컴퓨터 CPU)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

__all__ = ["get_embeddings", "KureOnnxEmbeddings", "STRATEGY_NAME"]

# ── 설정 ────────────────────────────────────────
STRATEGY_NAME = "kure_onnx"
MODEL_DIR     = Path(__file__).resolve().parents[2] / "data" / "serving" / "kure-onnx"
BATCH_SIZE    = 16
# CPU 스레드 수. 비워 두면 onnxruntime 기본값. 이 PC(i5-1340P, 고성능 코어 4개)에서는 4가 가장 빨랐다(95ms vs 기본 125ms).
THREADS       = int(os.getenv("KURE_ONNX_THREADS", "0")) or None


class KureOnnxEmbeddings(Embeddings):
    def __init__(self, model_dir: Path = MODEL_DIR, threads: int | None = THREADS):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not (model_dir / "model.onnx").exists():
            raise FileNotFoundError(
                f"KURE ONNX 모델이 없습니다: {model_dir}\n"
                f"먼저 .venv-embed에서 eval/testset_v2/serving/export_onnx.py를 실행하세요."
            )
        info = json.loads((model_dir / "info.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=info["max_seq_length"])
        self.tok.enable_padding(pad_id=info["pad_id"], pad_token="<pad>")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])

    def encode(self, texts: list[str]) -> np.ndarray:
        """문장 목록 → (개수, 1024) float32, 길이 1"""
        out = []
        for s in range(0, len(texts), BATCH_SIZE):
            enc = self.tok.encode_batch(texts[s:s + BATCH_SIZE])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            out.append(self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        return np.concatenate(out) if out else np.zeros((0, 1024), dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encode([text])[0].tolist()


_instance: KureOnnxEmbeddings | None = None


def get_embeddings() -> KureOnnxEmbeddings:
    """한 번만 불러와 재사용(모델을 불러오는 데 약 2~3초, 메모리 약 1.5GB)"""
    global _instance
    if _instance is None:
        _instance = KureOnnxEmbeddings()
    return _instance
