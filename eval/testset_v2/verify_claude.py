"""평가 질문 v2 재검증: 다른 회사 모델(Claude Sonnet 5.5)로 정답을 모른 채 다시 풀기. 프로젝트 .venv에서 실행. Anthropic API 사용(유료).

왜
  verify.py의 교차 확인은 gpt-4o(출제)와 gpt-4.1(검증), 둘 다 OpenAI 모델이다.
  같은 회사 모델은 같은 곳에서 같이 틀릴 수 있어서, 다른 회사 모델로 한 번 더 푼다.

방법 (verify.py와 같은 조건)
  - 쪽 이미지 + 질문 + 증권사·발행일·제목만 준다. 정답·anchor는 주지 않는다.
  - 지시문(PROMPT)과 일치 판정(match)은 verify.py 것을 그대로 쓴다.
  - Claude 답이 확정 정답(gpt-4o)과 다르면 사람이 다시 볼 목록에 올린다.
  - 생각 깊이는 낮게(effort low): 쪽에서 값을 찾아 옮기는 일이라 깊은 추론이 필요 없다.
  - 응답 형식은 JSON 스키마로 고정(structured outputs).
  - 안전 분류기가 거절하면 서버가 다른 모델로 다시 시도한다(fallbacks: "default").

출력: data/eval/testset_v2/
  verify_claude/<id>.json : 응답 캐시(이어 돌리기)
  claude_verified.json    : 99문항 + Claude 답 + 일치 여부
사용: python eval/testset_v2/verify_claude.py [--limit N]
"""
import argparse
import base64
import json
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.verify import PROMPT, match  # noqa: E402

OUT = ROOT / 'data/eval/testset_v2'
MODEL = 'claude-sonnet-5-5'
PRICE_IN, PRICE_OUT = 2.0, 10.0  # $ / 100만 토큰
SCHEMA = {
    'type': 'object',
    'properties': {'answer': {'type': 'string'},
                   'source': {'type': 'string', 'enum': ['table', 'chart', 'prose', '']},
                   'reason': {'type': 'string'}},
    'required': ['answer', 'source', 'reason'],
    'additionalProperties': False,
}


def ask(client, q, img_path):
    img = base64.standard_b64encode(img_path.read_bytes()).decode()
    text = PROMPT.format(firm=q['firm'], date=q['date'], title=q['title'], question=q['question'])
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000,
        betas=['server-side-fallback-2026-07-01'], fallbacks='default',
        output_config={'effort': 'low', 'format': {'type': 'json_schema', 'schema': SCHEMA}},
        messages=[{'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': img}},
            {'type': 'text', 'text': text}]}])
    usage = {'input_tokens': r.usage.input_tokens, 'output_tokens': r.usage.output_tokens}
    if r.stop_reason == 'refusal':
        return {'answer': '', 'source': '', 'reason': f'refusal: {r.stop_details}'}, usage, r.model
    body = next(b.text for b in r.content if b.type == 'text')
    return json.loads(body), usage, r.model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    load_dotenv(ROOT / '.env')
    import anthropic
    client = anthropic.Anthropic(max_retries=5)

    T = json.loads((OUT / 'testset_v2.json').read_text(encoding='utf-8'))
    sel = {c['id']: c for c in json.loads((OUT / 'selected.json').read_text(encoding='utf-8'))}
    (OUT / 'verify_claude').mkdir(exist_ok=True)
    usage = Counter()
    out = []
    for i, q in enumerate(T[:args.limit], 1):
        f = OUT / 'verify_claude' / f"{q['id']}.json"
        if f.exists():
            v = json.loads(f.read_text(encoding='utf-8'))
        else:
            res, u, served = ask(client, q, OUT / 'img' / f"{sel[q['id']]['n']}.png")
            v = {'response': res, 'usage': u, 'model': served}
            f.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding='utf-8')
            if i % 10 == 0:
                print(f'  {i}/{len(T)}', flush=True)
        usage.update(v['usage'])
        r = v['response']
        out.append({**q, 'claude_answer': r.get('answer', ''), 'claude_source': r.get('source', ''),
                    'claude_reason': r.get('reason', ''), 'claude_model': v.get('model'),
                    'claude_agree': match(q['answer'], r.get('answer', '')),
                    'claude_type_agree': r.get('source') == q['type']})
    (OUT / 'claude_verified.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')

    cost = usage['input_tokens'] / 1e6 * PRICE_IN + usage['output_tokens'] / 1e6 * PRICE_OUT
    agree = sum(x['claude_agree'] for x in out)
    print(f'\nClaude 일치 {agree}/{len(out)}  유형 일치 {sum(x["claude_type_agree"] for x in out)}/{len(out)}')
    print(f'토큰 입력 {usage["input_tokens"]:,} 출력 {usage["output_tokens"]:,}  비용 약 ${cost:.2f}')
    for x in out:
        if not x['claude_agree']:
            print(f"  [{x['id']}] {x['type']} | {x['question'][:70]}\n      확정 정답: {x['answer']} | Claude: {x['claude_answer'][:60]}")


if __name__ == '__main__':
    main()
