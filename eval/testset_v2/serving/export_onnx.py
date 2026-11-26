"""KURE-v1을 ONNX로 변환하고, 비교 기준이 될 PyTorch 벡터를 저장한다. 무료(내 컴퓨터 CPU).

반드시 .venv-embed(PyTorch 전용 환경)에서 실행한다:
  .venv-embed/Scripts/python eval/testset_v2/serving/export_onnx.py
변환 결과(프로젝트 .venv는 onnxruntime만으로 이 파일을 읽는다)
  data/serving/kure-onnx/model.onnx (+ model.onnx.data, 2GB가 넘어 가중치는 따로 저장됨), tokenizer.json
  한 그래프 안에 모델 + CLS 풀링 + 길이 1 정규화까지 넣었다 → 출력이 곧 SentenceTransformer.encode(normalize) 결과.
기준 벡터(PyTorch CPU fp32, SentenceTransformer): data/serving/ref_<questions|questions_para|chunks>.npy
  chunks는 S800 청크 중 무작위 100개(seed 0, embed_local.py --bench와 같은 표본) → ref_chunk_idx.npy
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / 'data/chunks_v2'
OUT = ROOT / 'data/serving'
HF = 'nlpai-lab/KURE-v1'


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(h, dim=-1)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(HF, device='cpu')
    d = OUT / 'kure-onnx'
    d.mkdir(parents=True, exist_ok=True)

    # 1) 기준 벡터
    texts = [json.loads(l)['text'] for l in open(CACHE / 'S800/chunks.jsonl', encoding='utf-8')]
    idx = np.random.default_rng(0).choice(len(texts), 100, replace=False)
    np.save(OUT / 'ref_chunk_idx.npy', idx)
    sets = {'questions': json.loads((CACHE / 'questions.json').read_text(encoding='utf-8')),
            'questions_para': json.loads((CACHE / 'questions_para.json').read_text(encoding='utf-8')),
            'chunks': [texts[i] for i in idx]}
    for name, xs in sets.items():
        t0 = time.time()
        np.save(OUT / f'ref_{name}.npy', st.encode(xs, batch_size=16, normalize_embeddings=True, convert_to_numpy=True))
        print(f'기준 벡터 {name}: {len(xs)}개 {time.time() - t0:.0f}초')

    # 2) ONNX 변환
    model = st[0].auto_model.eval()
    tok = st.tokenizer
    enc = tok(['삼성전자 목표주가는?', '두 번째 예시 문장입니다 조금 더 길게'], padding=True, return_tensors='pt')
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(Wrap(model), (enc['input_ids'], enc['attention_mask']), str(d / 'model.onnx'),
                          input_names=['input_ids', 'attention_mask'], output_names=['sentence_embedding'],
                          dynamic_shapes={'input_ids': {0: 'batch', 1: 'seq'}, 'attention_mask': {0: 'batch', 1: 'seq'}},
                          dynamo=True, external_data=True, optimize=True)
    print(f'ONNX 변환 {time.time() - t0:.0f}초')
    snap = Path(st[0].auto_model.config._name_or_path)
    src = snap / 'tokenizer.json' if (snap / 'tokenizer.json').exists() else None
    if src is None:
        from huggingface_hub import hf_hub_download
        src = Path(hf_hub_download(HF, 'tokenizer.json'))
    shutil.copy(src, d / 'tokenizer.json')
    json.dump({'source': HF, 'pooling': 'cls', 'normalize': True, 'max_seq_length': st.max_seq_length,
               'pad_id': tok.pad_token_id, 'torch': torch.__version__}, open(d / 'info.json', 'w'), indent=1)
    for f in sorted(d.iterdir()):
        print(f'  {f.name} {f.stat().st_size / 1e6:,.0f}MB')


if __name__ == '__main__':
    main()
