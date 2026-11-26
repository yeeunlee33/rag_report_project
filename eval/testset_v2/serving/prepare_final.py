"""앱에 넣을 최종 청크를 고친 정제 데이터로 다시 만들고, Colab 입력 파일을 준비한다. 프로젝트 .venv에서 실행. 무료.

왜 다시 만드나
  비교 실험용 S800 청크(data/chunks_v2/S800, 11-17)는 cleaner_docling.py의 URL 제거·2단 기사 순서 수정(11-18) 전에 만들었다.
  비교 결론은 모든 후보가 같은 데이터를 썼으므로 그대로지만, 앱에 넣을 최종 데이터는 고친 정제본으로 다시 만든다.
  기존 S800 폴더는 README의 비교 결과를 다시 낼 수 있도록 그대로 둔다.

  python eval/testset_v2/serving/prepare_final.py
출력
  data/chunks_v2/S800_fixed/chunks.jsonl  : 새 청크 (설정은 S800과 같음: 구조 기반, 최대 800자, 머리말 있음)
  data/colab/embed_input_final.json        : Colab 입력 {chunks: [본문], questions, questions_para}
  → eval/testset_v2/serving/colab_embed_kure.ipynb 로 KURE 임베딩 → embeddings_final.zip → data/chunks_v2/S800_fixed/
확인(화면 출력)
  청크 수, 내용이 바뀐 청크·리포트 수, 남은 URL 수, 정답이 들어 있는 청크가 있는 질문 수(검색 점수의 상한)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.eval_chunking import CACHE, TESTSET, squash  # noqa: E402
from src.processing.chunking.chunking_05_structure import chunk_reports, load_reports  # noqa: E402

OLD = CACHE / 'S800'
NEW = CACHE / 'S800_fixed'
COLAB = ROOT / 'data/colab/embed_input_final.json'
URL = re.compile(r'https?://|\b(?:[a-z0-9-]+\.)+[a-z]{2,}/[A-Za-z0-9_\-]+')


def reachable(chunks, T):
    # 정답과 근거 문장이 함께 들어 있는 청크가 정답 리포트에 있는 질문 수 (first_rank strict와 같은 조건)
    by_file = {}
    for c in chunks:
        by_file.setdefault(c['filename'], []).append(squash(c['body']))
    return sum(any(squash(q['answer']) in b and squash(q['anchor']) in b for b in by_file.get(q['filename'], [])) for q in T)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    reports = load_reports()
    new = chunk_reports(reports, 'S800')
    old = [json.loads(l) for l in open(OLD / 'chunks.jsonl', encoding='utf-8')]

    NEW.mkdir(parents=True, exist_ok=True)
    with open(NEW / 'chunks.jsonl', 'w', encoding='utf-8') as f:
        for c in new:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    old_set = {(c['filename'], c['text']) for c in old}
    changed = [c for c in new if (c['filename'], c['text']) not in old_set]
    T = [q for q in json.loads(TESTSET.read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    para = {x['id']: x['question_para'] for x in json.loads((TESTSET.parent / 'paraphrased.json').read_text(encoding='utf-8'))}
    stats = {
        'reports': len(reports),
        'chunks_old': len(old), 'chunks_new': len(new),
        'chunks_changed': len(changed), 'reports_changed': len({c['filename'] for c in changed}),
        'chunks_with_url_old': sum(bool(URL.search(c['body'])) for c in old),
        'chunks_with_url_new': sum(bool(URL.search(c['body'])) for c in new),
        'answerable_old': reachable(old, T), 'answerable_new': reachable(new, T), 'questions': len(T),
        'chars_new': sum(len(c['text']) for c in new),
    }
    (NEW / 'meta.json').write_text(json.dumps({**stats, 'source': 'data/clean_docling/reports.jsonl', 'variant': 'S800'},
                                              ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in stats.items():
        print(f'{k:22} {v:,}')

    COLAB.write_text(json.dumps({'chunks': [c['text'] for c in new],
                                 'questions': [q['question'] for q in T],
                                 'questions_para': [para[q['id']] for q in T]}, ensure_ascii=False), encoding='utf-8')
    print(f'Colab 입력: {COLAB.relative_to(ROOT)} ({COLAB.stat().st_size / 1e6:.1f}MB)')


if __name__ == '__main__':
    main()
