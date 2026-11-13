"""시험 운영 리포트 25개 선정 (seed 0, 재현 가능).

- 표본 13쪽의 출처 리포트는 제외한다(이미 본 리포트라 독립적인 확인이 안 됨).
- 증권사마다 1개씩 무작위로 뽑고(12곳), 나머지 13개는 남은 리포트에서 무작위로 뽑는다.
출력: pilot_reports.json (filename 목록)
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
reports = json.loads((ROOT / 'data/loader_metadata/reports_cache.json').read_text(encoding='utf-8'))
used = {s['filename'] for s in json.loads((ROOT / 'analysis/parser_comparison/final_selection.json').read_text(encoding='utf-8'))}
pool = sorted((r for r in reports if r['filename'] not in used), key=lambda r: r['filename'])
rng = random.Random(0)
pick = []
for firm in sorted({r['source_firm'] for r in pool}):
    pick.append(rng.choice([r for r in pool if r['source_firm'] == firm]))
rest = [r for r in pool if r not in pick]
pick += rng.sample(rest, 25 - len(pick))
(Path(__file__).parent / 'pilot_reports.json').write_text(
    json.dumps([r['filename'] for r in pick], ensure_ascii=False, indent=1), encoding='utf-8')
print(f'제외 {len(used)}개, 선정 {len(pick)}개, 총 {sum(int(r["total_pages"]) for r in pick)}쪽')
for r in pick:
    print(f"  {r['source_firm']:8} {r['total_pages']:>3}쪽  {r['sector']}")
