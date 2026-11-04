"""Compare saved baseline A with conservative B; no API or index mutations."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.processing.cleaner_preserve import clean_report

OUT = Path(__file__).resolve().parent / 'preserve_comparison'
NUM = re.compile(r'(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?%?')


def metrics(text):
    return {'chars': len(text), 'numeric_patterns': len(NUM.findall(text)),
            'pipe_lines': sum(l.count('|') >= 2 for l in text.splitlines())}


def main():
    OUT.mkdir(exist_ok=True)
    paths = [ROOT/'data/loader_metadata/reports_cache.json', ROOT/'data/clean_text/clean_text.json']
    inputs = [p.read_bytes() for p in paths]
    reports, cached = [json.loads(b) for b in inputs]
    baseline = {r['filename']: r['clean_text'] for r in cached}
    assert len(baseline) == len(cached), 'Duplicate filenames need explicit disambiguation'
    assert {r['filename'] for r in reports} == set(baseline)
    samples = json.loads((OUT.parent/'audit_results.json').read_text(encoding='utf-8'))['samples']
    sample_map = {s['filename']: s['id'] for s in samples}
    totals = {key: Counter() for key in ('raw', 'A', 'B')}
    kinds, rows, outputs = Counter(), [], {}
    with (OUT/'blocks.jsonl').open('w', encoding='utf-8') as f:
        for report in reports:
            result = clean_report(report)
            a = baseline[report['filename']]
            b = result['clean_text']
            m = {'raw': metrics(report['full_text']), 'A': metrics(a), 'B': metrics(b)}
            for key in totals:
                totals[key].update(m[key])
            kinds.update(block['kind'] for block in result['blocks'])
            rows.append({'filename': report['filename'], **m,
                         'unverified_tables': sum('table_structure_unverified' in x['warnings'] for x in result['blocks']),
                         'removed_blocks': len(result['removed'])})
            f.write(json.dumps(result, ensure_ascii=False)+'\n')
            if report['filename'] in sample_map:
                sid = sample_map[report['filename']]
                outputs[sid] = (report['full_text'], a, b)
                (OUT/f'{sid}_B.txt').write_text(b, encoding='utf-8')
                (OUT/f'{sid}_blocks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    checks = [('sample_3', '본문 계약금액', ['6,271']),
              ('sample_3', '본문 공급용량', ['684MW']),
              ('sample_3', '짧은 문장 끝', ['것으로 보인다.']),
              ('sample_4', 'LNG 계약 행', ['Papua LNG', '2029 5.6 3.2 57']),
              ('sample_2', '정책 연혁 근거', ['Lattice Semiconductor', 'CFIUS']),
              ('sample_1', '그래프 분기 수치', ['4,011', '3,987']),
              ('sample_1', '법적 고지 문구(잔존 시 잡음)', ['본 보고서는 기관투자가'])]
    cases = [{'sample': sid, 'case': label, 'anchors': anchors,
              **{key: all(n in text for n in anchors) for key, text in zip(('raw', 'A', 'B'), outputs[sid])}}
             for sid, label, anchors in checks]
    assert all(p.read_bytes() == b for p, b in zip(paths, inputs)), 'Input cache changed'
    result = {'reports': len(reports), 'input_sha256': {str(p): hashlib.sha256(b).hexdigest() for p,b in zip(paths,inputs)},
              'baseline': 'saved clean_text.json; current cleaner equivalence verified in prior audit',
              'totals': totals, 'block_types': kinds, 'cases': cases, 'per_report': rows}
    (OUT/'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_report', 'input_sha256')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
