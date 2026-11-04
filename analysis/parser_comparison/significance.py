"""파서 간 표 셀 strict 차이가 우연인지 확인한다. API 호출 없음. 입력: outputs/cell_scores.json.

1. 맥니마 정확검정(McNemar, 양측): 같은 정답 셀에서 A만 맞힌 수와 B만 맞힌 수를 비교한다.
   p = 실력 차이가 없을 때 이만큼 한쪽으로 치우칠 확률.
2. 페이지 단위 부트스트랩: 13쪽 중 같은 수의 페이지를 복원추출해 다시 채점한다(10,000회, seed 0).
   각 회차의 1등 비율을 본다(동점이면 나눠 셈). "다른 페이지로 시험을 냈다면 누가 1등인가"를 근사한다.
한계: 정답 셀은 무작위가 아니라 사람이 고른 셀이다. 부트스트랩은 페이지 선택의 흔들림만 반영하고, 셀 선택 방식의 치우침은 반영하지 못한다.
"""
import json
import math
import random
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mcnemar(a, b):
    x = sum(1 for u, v in zip(a, b) if u['strict'] and not v['strict'])
    y = sum(1 for u, v in zip(a, b) if v['strict'] and not u['strict'])
    n, k = x + y, min(x, y)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return x, y, p


def main(parsers, n_boot=10000):
    cells = json.loads((HERE / 'outputs' / 'cell_scores.json').read_text(encoding='utf-8'))['cells']
    rows = {p: [c for c in cells[p] if c['table_cell']] for p in parsers}
    pairs = {}
    for a, b in combinations(parsers, 2):
        x, y, p = mcnemar(rows[a], rows[b])
        pairs[f'{a} vs {b}'] = {'only_a': x, 'only_b': y, 'p': round(p, 4)}
        print(f'{a:12} vs {b:12}  {a}만 {x:2}  {b}만 {y:2}  p={p:.4f}')
    pages = sorted({c['id'] for c in rows[parsers[0]]})
    per_page = {p: {g: sum(c['strict'] for c in rows[p] if c['id'] == g) for g in pages} for p in parsers}
    rng = random.Random(0)
    win = dict.fromkeys(parsers, 0.0)
    for _ in range(n_boot):
        s = [rng.choice(pages) for _ in pages]
        sc = {p: sum(per_page[p][g] for g in s) for p in parsers}
        m = max(sc.values())
        w = [p for p in parsers if sc[p] == m]
        for p in w:
            win[p] += 1 / len(w)
    first = {p: round(v / n_boot, 3) for p, v in win.items()}
    print('페이지 부트스트랩 1등 비율:', {p: f'{v:.0%}' for p, v in first.items()})
    (HERE / 'outputs' / 'significance.json').write_text(json.dumps(
        {'mcnemar_exact_two_sided': pairs, 'bootstrap_first_place': first, 'n_boot': n_boot, 'seed': 0},
        ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1:] or ['pymupdf4llm', 'docling', 'upstage', 'llamaparse'])
