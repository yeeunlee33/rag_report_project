"""방법 C: KURE 임베딩 전용 작은 서버. .venv-embed(PyTorch 전용 환경)에서 별도 프로그램으로 띄운다.

  .venv-embed/Scripts/python eval/testset_v2/serving/embed_server.py --port 8077
앱(.venv)은 PyTorch를 불러오지 않고 HTTP로 문장을 보내 벡터를 받는다 → OpenMP 충돌이 생기지 않는다.
  GET  /health              → {"ok": true}
  POST /embed {"texts": [...]} → {"embeddings": [[...], ...]}  (길이 1로 정규화, SentenceTransformer와 같음)
"""
import argparse

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI()
model = None


class Req(BaseModel):
    texts: list[str]


@app.get('/health')
def health():
    return {'ok': model is not None}


@app.post('/embed')
def embed(r: Req):
    e = model.encode(r.texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    return {'embeddings': e.tolist()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8077)
    args = ap.parse_args()
    model = SentenceTransformer('nlpai-lab/KURE-v1', device='cpu')
    uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='warning')
