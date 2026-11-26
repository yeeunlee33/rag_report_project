"""키워드 검색(BM25)용 한국어 토크나이저와 색인.

기존 retriever_01_ensemble.korean_tokenizer(old)와 다른 점 (new)
  - 숫자·한 글자 토큰을 남긴다. old는 길이 1 토큰을 버려서 '3개월'의 '3', '4월'의 '4', '1분기'의 '1'이 사라졌다.
    표 질문은 '3M', '1Q26', 'PER' 같은 짧은 값·기호가 단서인 경우가 많다.
  - 금융 불용어 목록을 쓰지 않는다. old는 '매출', '영업', '수익', '대비', '기준', '분기', '예상'을 지웠는데
    이 말들은 표의 행·열 이름('매출액', '영업이익', '수익률', '전년 대비')이다.
    흔한 말의 가중치는 BM25의 IDF가 이미 낮춘다.
  - 증권사 이름을 사용자 사전에 넣는다. old에서는 '키움증권'이 '키우(동사)+ㅁ+증권'으로 잘렸다.
  - 영문은 소문자로 맞춘다('PER'과 'per', 'iM'과 'IM').
버리는 것: 조사(J*), 어미(E*), 문장부호(SF, SP, SS, SE, SO 등), 지정사·접미사 일부(VCP, XSV, XSA).
"""
import re

from src.retriever.metadata_filter import FIRM_NAMES

_DROP_PREFIX = ('J', 'E')
_KEEP_S = {'SN', 'SL', 'SH', 'SW'}  # 숫자, 영문, 한자, 특수기호(%, ₩ 등)
_DROP = {'VCP', 'XSV', 'XSA'}

_kiwi = None


def get_kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi(num_workers=8)
        for aliases in FIRM_NAMES.values():
            for a in aliases:
                if not re.search(r'[a-z]', a):  # 'im증권', 'sk증권' 같은 소문자 표기는 대문자 표기로 충분
                    _kiwi.add_user_word(a, 'NNP')
    return _kiwi


def _keep(t):
    tag = t.tag
    if tag.startswith(_DROP_PREFIX) or tag in _DROP:
        return False
    if tag.startswith('S') and tag not in _KEEP_S:
        return False
    return True


def tokens_new(tokens):
    return [t.form.lower() for t in tokens if _keep(t)]


def tokenize(texts, method='new'):
    """texts(list[str]) → 토큰 목록의 목록. method: 'new' 또는 'old'(기존 retriever_01 토크나이저)"""
    if method == 'old':
        from src.retriever.retriever_01_ensemble import korean_tokenizer
        return [korean_tokenizer(t) for t in texts]
    return [tokens_new(ts) for ts in get_kiwi().tokenize(texts)]


class BM25Index:
    """rank_bm25.BM25Okapi 감싸기. scores(query_tokens) → 청크마다 점수(np.ndarray)"""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi(docs_tokens, k1=k1, b=b)

    def scores(self, query_tokens):
        return self.bm25.get_scores(query_tokens)
