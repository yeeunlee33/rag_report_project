"""앱에서 질문을 임베딩하는 세 방법 비교. 프로젝트 .venv에서 실행. 무료(API 호출 없음).

  A. ONNX   : 앱 프로세스 안에서 onnxruntime으로 실행 (export_onnx.py가 만든 data/serving/kure-onnx)
  B. Ollama : 별도 프로그램 Ollama(llama.cpp)에 HTTP로 요청 (GGUF f16로 직접 변환해 'kure'로 등록)
  C. 작은 서버 : .venv-embed에서 띄운 FastAPI + PyTorch(SentenceTransformer) 서버에 HTTP로 요청 (embed_server.py)
모두 같은 KURE-v1이다. 그래서 검색 점수가 아니라 아래를 잰다.
  1. 벡터 일치 : PyTorch CPU fp32 기준 벡터(export_onnx.py의 ref_*.npy)와 코사인 유사도. 0.999 미만이면 탈락
     + 확인용으로 각 방법의 질문 벡터로 벡터 검색 Hit@5(청크 벡터는 Colab에서 만든 emb_kure.npy, 증권사 사전 필터)
  2. 질문 1개 처리 시간 : 질문 188개(원래 94 + 바꾼 94)를 하나씩 보낸다. 앞 3개는 준비 운동으로 빼고 중앙값·p95
  3. 메모리 : A는 앱 프로세스가 늘어난 양, B는 Ollama 프로세스들(llama-server.exe 포함)이 늘어난 양, C는 서버 프로세스 전체(자식 포함)
     모델을 올린 직후 / 질문만 처리한 뒤 / 청크 대량 처리 뒤로 나눠 잰다
  4. 준비 시간 : A는 세션 만들기, B는 모델을 내린 뒤 첫 요청, C는 서버를 띄워 /health가 답할 때까지
  5. (참고) 대량 임베딩 : 청크 100개(seed 0)를 16개씩 → 전체 26,328청크 예상 시간(글자 수 비례)
사전 준비: export_onnx.py 실행, `ollama serve` 실행 중, Ollama에 kure 등록
결과: eval/testset_v2/serving/bench_results.json
"""
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_chunking import CACHE, TESTSET  # noqa: E402
from eval.testset_v2.eval_embedding import score  # noqa: E402
from src.retriever.metadata_filter import extract_firms, firm_mask  # noqa: E402

OUT = ROOT / 'data/serving'
ONNX_DIR = OUT / 'kure-onnx'
EMBED_PY = ROOT / '.venv-embed/Scripts/python.exe'
PORT = 8077
OLLAMA = 'http://127.0.0.1:11434'  # 'localhost'는 Windows에서 IPv6(::1)를 먼저 시도하다 요청마다 약 2초를 기다린다
BATCH = 16
WARMUP = 3


def post(url, body, timeout=600):
    req = urllib.request.Request(url, method='POST', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def norm(e):
    e = np.asarray(e, dtype=np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


class OnnxEmbedder:
    """방법 A. 앱에 넣을 때도 이 클래스 그대로 쓰면 된다(onnxruntime + tokenizers만 필요)."""

    def __init__(self, d=ONNX_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        info = json.loads((d / 'info.json').read_text())
        self.tok = Tokenizer.from_file(str(d / 'tokenizer.json'))
        self.tok.enable_truncation(max_length=info['max_seq_length'])
        self.tok.enable_padding(pad_id=info['pad_id'], pad_token='<pad>')
        self.sess = ort.InferenceSession(str(d / 'model.onnx'), providers=['CPUExecutionProvider'])

    def __call__(self, texts):
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        return self.sess.run(None, {'input_ids': ids, 'attention_mask': mask})[0]


def ollama_embed(texts):
    return post(f'{OLLAMA}/api/embed', {'model': 'kure', 'input': texts, 'options': {'num_ctx': 8192}})['embeddings']


def server_embed(texts):
    return post(f'http://127.0.0.1:{PORT}/embed', {'texts': texts})['embeddings']


def ollama_rss():
    # 실제 계산은 Ollama가 띄우는 llama-server.exe가 한다
    return sum(p.info['memory_info'].rss for p in psutil.process_iter(['name', 'memory_info'])
               if p.info['name'] and p.info['name'].lower().startswith(('ollama', 'llama-server')) and p.info['memory_info'])


def tree_rss(pid):
    # .venv-embed/Scripts/python.exe는 uv가 만든 실행기라 진짜 Python은 그 자식 프로세스다
    p = psutil.Process(pid)
    return sum(x.memory_info().rss for x in [p, *p.children(recursive=True)])


def measure(name, fn, qsets, ref, chunks, chunk_lens, total_chars, mem=None):
    r = {}
    # 질문 하나씩: 처리 시간 + 벡터
    vecs, times = {}, []
    for qs, texts in qsets.items():
        out = []
        for t in texts:
            t0 = time.perf_counter()
            out.append(norm(fn([t]))[0])
            times.append(time.perf_counter() - t0)
        vecs[qs] = np.array(out)
    times = times[WARMUP:]
    r['query_ms_median'] = round(statistics.median(times) * 1000, 1)
    r['query_ms_p95'] = round(float(np.percentile(times, 95)) * 1000, 1)
    r['query_ms_max'] = round(max(times) * 1000, 1)
    if mem:
        r['mem_after_queries_mb'] = round(mem() / 1e6)
    # 대량: 청크 100개
    t0 = time.perf_counter()
    cv = np.concatenate([norm(fn(chunks[s:s + BATCH])) for s in range(0, len(chunks), BATCH)])
    dt = time.perf_counter() - t0
    r['bulk_100_chunks_s'] = round(dt, 1)
    r['bulk_full_est_min'] = round(dt * total_chars / chunk_lens / 60)
    if mem:
        r['mem_after_bulk_mb'] = round(mem() / 1e6)
    # 벡터 일치
    for qs, v in {**vecs, 'chunks': cv}.items():
        cos = (v * ref[qs]).sum(axis=1)
        r[f'cos_{qs}_min'] = round(float(cos.min()), 5)
        r[f'cos_{qs}_mean'] = round(float(cos.mean()), 5)
    r['vector_ok'] = min(r[k] for k in r if k.startswith('cos_') and k.endswith('_min')) >= 0.999
    print(f'[{name}] 질문 1개 중앙값 {r["query_ms_median"]}ms p95 {r["query_ms_p95"]}ms | 청크 100개 {r["bulk_100_chunks_s"]}초 '
          f'(전체 약 {r["bulk_full_est_min"]}분) | 코사인 최소 '
          + ' '.join(f'{qs} {r[f"cos_{qs}_min"]}' for qs in [*vecs, 'chunks']), flush=True)
    return r, vecs


def hit5(qvecs, E, chunks, T):
    out = {}
    for qs, Q in qvecs.items():
        if qs not in T:
            continue
        Tq = T[qs]
        masks = [np.array(firm_mask(chunks, extract_firms(q['question']))) for q in Tq]
        sims = Q @ E.T
        orders = [np.argsort(-np.where(m, s, -np.inf))[:10] for m, s in zip(masks, sims)]
        out[qs] = score(orders, chunks, Tq)[0]['hit@5']
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    qsets = {k: json.loads((CACHE / f'{k}.json').read_text(encoding='utf-8')) for k in ('questions', 'questions_para')}
    ref = {k: np.load(OUT / f'ref_{k}.npy') for k in ('questions', 'questions_para', 'chunks')}
    all_chunks = [json.loads(l) for l in open(CACHE / 'S800/chunks.jsonl', encoding='utf-8')]
    texts = [c['text'] for c in all_chunks]
    idx = np.load(OUT / 'ref_chunk_idx.npy')
    sample = [texts[i] for i in idx]
    total_chars, sample_chars = sum(map(len, texts)), sum(map(len, sample))

    # Hit@5 확인용 시험지(eval_embedding.py와 같은 94문제, 같은 순서)
    T0 = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    para = {x['id']: x['question_para'] for x in json.loads((TESTSET.parent / 'paraphrased.json').read_text(encoding='utf-8'))}
    T = {'questions': T0, 'questions_para': [{**q, 'question': para[q['id']]} for q in T0]}
    assert [q['question'] for q in T0] == qsets['questions'], 'questions.json 순서가 시험지와 다르다'
    E = np.load(CACHE / 'S800/emb_kure.npy').astype(np.float32)

    res = {'machine': {'cpu': 'Intel Core i5-1340P (12코어 16스레드)', 'ram_gb': 15.6},
           'reference_pytorch': {'hit@5': hit5(ref, E, all_chunks, T)}}
    print('기준(PyTorch) Hit@5', res['reference_pytorch']['hit@5'])
    proc = psutil.Process()

    # A. ONNX
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    a = OnnxEmbedder()
    load = time.perf_counter() - t0
    rss1 = proc.memory_info().rss
    r, v = measure('A ONNX', a, qsets, ref, sample, sample_chars, total_chars, mem=lambda: proc.memory_info().rss - rss0)
    r.update(load_s=round(load, 1), mem_after_load_mb=round((rss1 - rss0) / 1e6), hit5=hit5(v, E, all_chunks, T), extra_programs=0)
    res['A_onnx'] = r
    del a

    # B. Ollama
    subprocess.run(['ollama', 'stop', 'kure'], capture_output=True)
    time.sleep(3)
    rss0 = ollama_rss()
    t0 = time.perf_counter()
    ollama_embed(['준비'])
    load = time.perf_counter() - t0
    rss1 = ollama_rss()
    r, v = measure('B Ollama', ollama_embed, qsets, ref, sample, sample_chars, total_chars, mem=lambda: ollama_rss() - rss0)
    r.update(load_s=round(load, 1), mem_after_load_mb=round((rss1 - rss0) / 1e6), hit5=hit5(v, E, all_chunks, T), extra_programs=1)
    res['B_ollama'] = r
    subprocess.run(['ollama', 'stop', 'kure'], capture_output=True)

    # C. 작은 서버
    t0 = time.perf_counter()
    srv = subprocess.Popen([str(EMBED_PY), str(Path(__file__).with_name('embed_server.py')), '--port', str(PORT)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, 'HF_HUB_OFFLINE': '1'})
    try:
        while True:
            try:
                if json.loads(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).read())['ok']:
                    break
            except OSError:
                pass
            if srv.poll() is not None:
                raise RuntimeError('서버가 시작되지 못했다')
            time.sleep(0.5)
        load = time.perf_counter() - t0
        rss1 = tree_rss(srv.pid)
        r, v = measure('C 작은 서버', server_embed, qsets, ref, sample, sample_chars, total_chars, mem=lambda: tree_rss(srv.pid))
        r.update(load_s=round(load, 1), mem_after_load_mb=round(rss1 / 1e6), hit5=hit5(v, E, all_chunks, T), extra_programs=1)
        res['C_server'] = r
    finally:
        for x in psutil.Process(srv.pid).children(recursive=True):
            x.terminate()
        srv.terminate()

    for k in ('A_onnx', 'B_ollama', 'C_server'):
        r = res[k]
        print(f'{k:9} 벡터일치 {r["vector_ok"]} | Hit@5 {r["hit5"]} | 준비 {r["load_s"]}초 | 메모리 준비 {r["mem_after_load_mb"]} / 질문 뒤 {r["mem_after_queries_mb"]} / 대량 뒤 {r["mem_after_bulk_mb"]}MB')
    Path(__file__).with_name('bench_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
