"""질문에서 증권사 이름을 찾아 검색 범위를 그 증권사 청크로 좁히는 필터(검색 전 사전 필터).

기존 router.py 방식과 다른 점
  - 증권사 추출: LLM 호출 대신 정해진 이름 목록과 글자 일치(무료, 매번 같은 결과).
    증권사는 데이터에 12곳뿐이라 목록으로 충분하다.
  - 짧은 별칭을 쓰지 않는다. '하나'(하나의), '대신'(~대신), 'SK'(SK하이닉스), '한화'(한화오션),
    'IBK'(IBK기업은행)처럼 증권사가 아닌 말과 겹치기 때문이다.
  - 기존 FIRM_ALIASES의 '대신증권' → 'DS투자증권' 오류를 바로잡았다(대신증권과 DS투자증권은 다른 회사).
  - 검색 '전'에 범위를 좁힌다. 기존은 전체에서 상위 40개를 뽑은 '뒤' 증권사로 걸러서,
    그 증권사 청크가 40개 안에 없으면 남는 게 없었다.
  - 날짜로는 거르지 않는다. 질문 속 날짜는 대부분 발행일이 아니라 데이터 시점('2026년 3월 판매량')이고,
    리포트 전체가 한 달(2026-03-23 ~ 04-23) 안에 있어 좁히는 효과도 작다.
"""
import re

FIRM_NAMES = {
    'DS투자증권': ['DS투자증권', 'DS증권'],
    'IBK투자증권': ['IBK투자증권', 'IBK증권'],
    'iM증권': ['iM증권', 'IM증권', 'im증권', '아이엠증권'],
    'SK증권': ['SK증권', 'sk증권', '에스케이증권'],
    '교보증권': ['교보증권'],
    '대신증권': ['대신증권'],
    '유안타증권': ['유안타증권', '유안타'],
    '유진투자증권': ['유진투자증권', '유진증권'],
    '키움증권': ['키움증권'],  # '키움'만으로는 '역량을 키움' 같은 말과 겹침
    '하나증권': ['하나증권', '하나금융투자'],
    '한국IR협의회': ['한국IR협의회', 'IR협의회'],
    '한화투자증권': ['한화투자증권', '한화증권'],
}
_PATTERNS = [(canon, re.compile('|'.join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))))
             for canon, aliases in FIRM_NAMES.items()]


def extract_firms(query: str) -> list[str]:
    """질문에 나온 증권사(정식 이름) 목록. 없으면 []"""
    q = re.sub(r'\s+', '', query)
    return [canon for canon, pat in _PATTERNS if pat.search(q)]


def firm_mask(chunks, firms):
    """firms에 속한 청크면 True. firms가 비면 전부 True(전체 검색)"""
    if not firms:
        return [True] * len(chunks)
    fs = set(firms)
    return [c.get('source_firm') in fs for c in chunks]
