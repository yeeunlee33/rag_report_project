"""평가 질문 v2를 '실제 사용자처럼' 바꿔 말한 질문 세트. 프로젝트 .venv에서 실행. OpenAI API 사용(유료, 약 $0.01 미만).

왜
  testset_v2 질문은 쪽 이미지에서 만들었고, 단서(anchor)가 PDF 글자로 있어야 통과시켰다.
  그래서 질문이 리포트의 단어('PER(배)', '전분기 대비', '판매량')를 그대로 쓰고, 키워드 검색(BM25)에 유리하다.
  실제 사용자는 리포트 표현을 모른 채 자기 말로 묻는다. 같은 뜻을 다른 말로 바꾼 질문으로 검색을 다시 잰다.

규칙 (PROMPT)
  - 뜻(가리키는 값)은 그대로. 정답은 넣지 않는다.
  - 증권사 이름은 그대로 둔다(증권사 필터는 따로 쟀고, 여기서는 단어 바꿈의 효과만 보려고).
  - 리포트식 용어·표 제목은 일상어나 다른 표현으로 바꾼다('전분기 대비' → '지난 분기보다', '판매량' → '몇 대 팔렸').
  - 회사·제품 고유명사는 사람들이 흔히 부르는 다른 이름이 있으면 그걸 쓰고, 없으면 그대로 둔다.
  - 날짜는 남기되 형식을 바꿔도 된다('2026년 4월 13일' → '4/13').

입력: data/eval/testset_v2/testset_v2.json (verdict ok 94개)
출력: data/eval/testset_v2/paraphrased.json  (id, question, question_para), 응답 캐시 paraphrase/<id>.json
사용: python eval/testset_v2/paraphrase.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/eval/testset_v2'
MODEL = 'gpt-4.1-mini'
PRICE_IN, PRICE_OUT = 0.40, 1.60  # $ / 100만 토큰

PROMPT = """아래는 증권사 리포트 검색 시스템을 평가하는 질문이다. 리포트 원문의 단어를 그대로 베낀 질문이라, 실제 사용자가 자기 말로 묻는 것처럼 바꾸려고 한다.

규칙
1. 묻는 대상(어떤 값인지)은 정확히 같아야 한다. 정답을 알려주거나 추측해 넣지 않는다.
2. 증권사 이름({firm})은 그대로 남긴다.
3. 리포트식 용어·표 이름·열 이름은 같은 뜻의 일상어나 다른 표현으로 바꾼다.
   예: '전분기 대비' → '지난 분기보다', '판매량' → '몇 대 팔렸', '주가 수익률' → '주가가 얼마나 올랐', 'DRAM' → 'D램', 'YoY' → '작년보다'
   바꿀 말이 없는 전문 용어(예: PER, DPS)는 풀어 쓰거나('주가수익비율') 그대로 둔다.
4. 회사·제품·종목 이름은 사람들이 흔히 부르는 다른 이름이 있으면 그걸 쓰고(예: 'SK 하이닉스' → '하이닉스'), 없으면 그대로 둔다.
5. 날짜·기간은 남기되 표현을 바꿔도 된다(예: '2026년 4월 13일' → '4월 13일자').
6. 짧고 자연스러운 한국어 질문 한 문장.

원래 질문: {question}

JSON으로만 답한다: {{"question": "바꾼 질문"}}"""


# 생성 결과를 사람이(Claude Code) 원래 질문과 하나씩 대조해 고친 것. 94개 중 13개.
# 원인 대부분이 PROMPT의 예시가 새어 들어간 것: 'SK 하이닉스 → 하이닉스' 예시 때문에 다른 회사가 '하이닉스'로,
# '4월 13일자' 예시 때문에 원래 없던 날짜가 붙었다. (id: (고친 질문, 이유))
FIXES = {
    '39-50': ('4월 교보증권 보고서에서 테슬라가 미국에서 1년 동안 만들겠다고 한 태양광 패널 목표량이 얼마인가요?', "'하이' 오타"),
    '55-74': ('교보증권 보고서에서 2026년 1분기 삼성화재 순이익이 얼마나 늘어난다고 예상하나요?', '원래 없던 날짜(4월 13일자) 추가'),
    '67-91': ('4월 둘째 주 교보증권 리포트에서 TTM의 앞으로 24개월 예상 주가순자산비율은 얼마인가요?', "회사명 TTM을 '최근'으로 잘못 바꿈"),
    '78-106': ('2026년 하나증권 보고서에서 에스티팜 목표 주가는 얼마인가요?', '원래 없던 날짜 추가'),
    '89-123': ('2026년 한화투자증권 보고서에서 한화솔루션 지분 비율이 어떻게 되나요?', '원래 없던 날짜 추가'),
    '90-125': ('교보증권 보고서에서 본 효성중공업 2026년 1분기 매출이 얼마인지 알려줘?', '효성중공업을 하이닉스로 바꿈'),
    '97-129': ('4월 8일자 유안타증권 보고서에 나온 3월 26일 기준 SK텔레콤 번호이동 가입자 점유율이 어떻게 되나요?', 'SKT를 하이닉스로 바꿈'),
    '101-135': ('2026년 iM증권 보고서에서 구글 터보퀀트 데이터 압축률이 어떻게 되나요?', '원래 없던 날짜 추가'),
    '114-156': ('3월 30일 기준 현대차 매출이 얼마인지 알려줘', '원래 없던 증권사(교보증권) 추가'),
    '138-191': ('2026년 유안타증권 보고서에서 정몽구 명예회장이 가진 현대차 지분 가치는 얼마인가요?', '원래 없던 날짜 추가'),
    '145-205': ('4월 6일자 SK증권 보고서에 나온 유한양행 렉라자(EGFR 변이 폐암 표적치료제) 개발 일정이 어떻게 되나요?', "'미EGFR' 오역"),
    '148-210': ('교보증권 3월 넷째 주 전기전자 보고서 10번째 그림에서 지난 6개월간 변동폭이 어떻게 되나요?', '3월을 4월로 바꿈'),
    '158-229': ('대신증권 보고서에서 2026년 TSMC의 주가수익비율은 얼마인가요?', 'TSMC를 하이닉스로 바꿈'),
}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    load_dotenv(ROOT / '.env')
    from openai import OpenAI
    client = OpenAI()
    T = [q for q in json.loads((OUT / 'testset_v2.json').read_text(encoding='utf-8')) if q.get('verdict', 'ok') == 'ok']
    (OUT / 'paraphrase').mkdir(exist_ok=True)
    usage, out = Counter(), []
    for q in T:
        f = OUT / 'paraphrase' / f"{q['id']}.json"
        if f.exists():
            v = json.loads(f.read_text(encoding='utf-8'))
        else:
            r = client.chat.completions.create(
                model=MODEL, temperature=0, response_format={'type': 'json_object'},
                messages=[{'role': 'user', 'content': PROMPT.format(firm=q['firm'], question=q['question'])}])
            v = {'response': json.loads(r.choices[0].message.content),
                 'usage': {'input_tokens': r.usage.prompt_tokens, 'output_tokens': r.usage.completion_tokens}}
            f.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding='utf-8')
        usage.update(v['usage'])
        x = {'id': q['id'], 'question': q['question'], 'question_para': v['response']['question']}
        if q['id'] in FIXES:
            x = {**x, 'question_para_raw': x['question_para'], 'question_para': FIXES[q['id']][0], 'fix_reason': FIXES[q['id']][1]}
        out.append(x)
    (OUT / 'paraphrased.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    cost = usage['input_tokens'] / 1e6 * PRICE_IN + usage['output_tokens'] / 1e6 * PRICE_OUT
    print(f"사람 수정 {sum('fix_reason' in x for x in out)}개")
    print(f"{len(out)}개, 토큰 입력 {usage['input_tokens']:,} 출력 {usage['output_tokens']:,}, 비용 약 ${cost:.4f}")


if __name__ == '__main__':
    main()
