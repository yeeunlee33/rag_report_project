"""평가 질문 후보 교차 확인 + 균형 선택. 프로젝트 .venv에서 실행. OpenAI API 사용.

사람이 231개를 다 볼 수 없어서, 사람 검토 전에 두 단계로 줄인다.

1. 교차 확인(blind answer)
   질문을 만든 모델(gpt-4o)과 다른 모델(gpt-4.1)에게 쪽 이미지와 질문만 주고 답하게 한다(정답은 보여주지 않음).
   독립적으로 낸 답이 원래 정답과 같으면 '질문만 보고 답이 하나로 정해지고, 정답이 쪽에 그대로 있다'는 근거가 된다.
   같은지 판단: 공백·쉼표·%·단위 글자를 뺀 숫자 묶음이 같거나, 한쪽 문자열이 다른 쪽에 포함되면 일치.
   유형(table/chart/prose)도 같이 판정하게 해서, 두 모델의 유형이 다르면 표시한다.
2. 균형 선택
   일치한 후보 중에서 유형별 목표 수(table 40, chart 20, prose 40)만큼 무작위로 뽑는다(seed 0).
   한 쪽에서는 1개만 뽑아 특정 쪽·리포트에 몰리지 않게 한다.

출력: data/eval/testset_v2/
  verify/<id>.json    : 교차 확인 응답(캐시)
  verified.json       : 후보 + 교차 확인 결과
  selected.json       : 사람 검토 대상(약 100개)

사용: python eval/testset_v2/verify.py
"""
import base64
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/eval/testset_v2'
MODEL = 'gpt-4.1'
SEED = 0
TARGET = {'table': 40, 'chart': 20, 'prose': 40}

PROMPT = """아래는 증권사 리서치 리포트 한 쪽의 이미지입니다.
리포트 정보: 증권사={firm}, 발행일={date}, 제목={title}

질문: {question}

이 쪽만 보고 답하세요.
- 답은 쪽에 인쇄된 글자를 그대로 옮긴 짧은 값으로 쓰세요(숫자는 인쇄된 표기 그대로). 계산하지 마세요.
- 이 쪽에서 답이 하나로 정해지지 않거나 찾을 수 없으면 answer를 빈 문자열로 두세요.
- source: 답이 있는 곳이 표면 table, 그래프면 chart, 본문 문장이면 prose.
JSON으로만 답하세요: {{"answer": "...", "source": "table|chart|prose", "reason": "한 문장"}}"""


def nums(s):
    return re.findall(r'\d+(?:\.\d+)?', s.replace(',', ''))


def match(a, b):
    sa, sb = re.sub(r'\s', '', a), re.sub(r'\s', '', b)
    if not sa or not sb:
        return False
    na, nb = nums(a), nums(b)
    if na and nb:
        return na == nb or (set(na) <= set(nb) and len(nb) <= len(na) + 1)  # 독립 답에 연도 등 숫자 1개가 더 붙은 경우 허용
    return sa in sb or sb in sa


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    load_dotenv(ROOT / '.env')
    from openai import OpenAI
    client = OpenAI()
    cands = json.loads((OUT / 'candidates.json').read_text(encoding='utf-8'))
    (OUT / 'verify').mkdir(exist_ok=True)
    usage = Counter()
    for i, c in enumerate(cands, 1):
        f = OUT / 'verify' / f"{c['id']}.json"
        if f.exists():
            v = json.loads(f.read_text(encoding='utf-8'))
        else:
            b64 = base64.b64encode((OUT / 'img' / f"{c['n']}.png").read_bytes()).decode()
            resp = client.chat.completions.create(
                model=MODEL, temperature=0, response_format={'type': 'json_object'},
                messages=[{'role': 'user', 'content': [
                    {'type': 'text', 'text': PROMPT.format(**c)},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}', 'detail': 'high'}}]}])
            content = resp.choices[0].message.content
            v = {'response': json.loads(content) if content else {'answer': '', 'source': '', 'reason': 'empty'},
                 'usage': resp.usage.model_dump()}
            f.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding='utf-8')
            if i % 20 == 0:
                print(f'  {i}/{len(cands)}', flush=True)
        usage.update({k: v['usage'].get(k, 0) for k in ('prompt_tokens', 'completion_tokens')})
        r = v['response']
        c['blind_answer'] = str(r.get('answer', ''))
        c['blind_source'] = r.get('source', '')
        c['blind_reason'] = r.get('reason', '')
        c['agree'] = match(c['answer'], c['blind_answer'])
        c['type_agree'] = c['blind_source'] == c['type']
    (OUT / 'verified.json').write_text(json.dumps(cands, ensure_ascii=False, indent=1), encoding='utf-8')

    ok = [c for c in cands if c['agree']]
    rng = random.Random(SEED)
    rng.shuffle(ok)
    # 유형이 드문 것부터 채워야 한 쪽 1개 제한에서 그래프가 밀리지 않는다
    used, sel = set(), []
    for t in sorted(TARGET, key=lambda t: sum(c['type'] == t for c in ok)):
        k = 0
        for c in ok:
            if k < TARGET[t] and c['type'] == t and c['n'] not in used:
                used.add(c['n'])
                sel.append(c)
                k += 1
    sel.sort(key=lambda c: (c['n'], c['id']))
    (OUT / 'selected.json').write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding='utf-8')

    print(f'교차 확인 일치 {len(ok)}/{len(cands)}  유형별 일치 {dict(Counter(c["type"] for c in ok))} / 전체 {dict(Counter(c["type"] for c in cands))}')
    print(f'선택 {len(sel)}개 {dict(Counter(c["type"] for c in sel))}  유형 판정 다름 {sum(not c["type_agree"] for c in sel)}')
    print(f'토큰 입력 {usage["prompt_tokens"]:,} 출력 {usage["completion_tokens"]:,}')


if __name__ == '__main__':
    main()
