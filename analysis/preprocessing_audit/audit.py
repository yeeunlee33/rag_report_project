"""Offline audit. Reads source caches; writes only beside this script."""
import sys
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.processing import cleaner as cl

OUT = Path(__file__).resolve().parent
NUM = re.compile(r'(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?%?')

def metrics(text):
    return {'chars': len(text), 'numeric_tokens': len(NUM.findall(text)),
            'pipe_lines': sum(line.count('|') >= 2 for line in text.splitlines())}

def stages(text):
    yield 'raw', text
    text = cl._remove_html_tags(text)
    yield 'html', text
    text = '\n'.join(l for l in text.split('\n') if not cl._is_header_footer(l))
    yield 'headers', text
    for name, fn in [('toc', cl._remove_toc), ('captions_sources', cl._remove_captions_and_sources),
                     ('financial_statements', cl._remove_financial_statements),
                     ('tables_charts', cl._remove_tables_charts), ('disclaimers', cl._remove_disclaimers),
                     ('page_numbers', cl._remove_page_numbers), ('markdown', cl._strip_markdown_syntax)]:
        text = fn(text)
        yield name, text
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = '\n'.join(l for l in text.split('\n') if not l.strip() or len(l.strip()) >= 15).strip()
    yield 'final', text

def main():
    reports = json.loads((ROOT/'data/loader_metadata/reports_cache.json').read_text(encoding='utf-8'))
    cached = json.loads((ROOT/'data/clean_text/clean_text.json').read_text(encoding='utf-8'))
    clean_map = {r['filename']: r['clean_text'] for r in cached}
    totals = {}
    rows = []
    mismatch = []
    for r in reports:
        seq = list(stages(r['full_text']))
        assert seq[-1][1] == cl.clean_page(r['full_text'])
        for name, text in seq:
            totals.setdefault(name, Counter()).update(metrics(text))
        clean = seq[-1][1]
        if clean_map.get(r['filename']) != clean:
            mismatch.append(r['filename'])
        rows.append({'filename': r['filename'], 'sector': r.get('sector'),
                     'raw': metrics(r['full_text']), 'clean': metrics(clean)})
    selected = []
    for sector in ['반도체', '조선']:
        candidates = [r for r in reports if r.get('sector') == sector]
        if candidates:
            selected.extend([min(candidates, key=lambda r: len(r['full_text'])),
                             max(candidates, key=lambda r: len(r['full_text']))])
    pdfs = {p.name: p for p in (ROOT/'data/reports').rglob('*.pdf')}
    samples = []
    import fitz
    for i, r in enumerate(selected, 1):
        prefix = f'sample_{i}'
        raw = r['full_text']
        clean = cl.clean_page(raw)
        (OUT/f'{prefix}_raw.txt').write_text(raw, encoding='utf-8')
        (OUT/f'{prefix}_clean.txt').write_text(clean, encoding='utf-8')
        pdf = pdfs.get(r['filename'])
        info = {'id': prefix, 'filename': r['filename'], 'pdf': str(pdf),
                'raw': metrics(raw), 'clean': metrics(clean)}
        if pdf:
            doc = fitz.open(pdf)
            # Select first page and a number-rich early page; these are purposeful samples.
            candidates = list(range(min(8, len(doc))))
            best = max(candidates, key=lambda p: len(NUM.findall(doc[p].get_text())))
            pages = sorted({0, best})
            info['pages'] = [p+1 for p in pages]
            for p in pages:
                page = doc[p]
                page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4)).save(OUT/f'{prefix}_p{p+1}.png')
                (OUT/f'{prefix}_p{p+1}_pdf_text.txt').write_text(page.get_text(), encoding='utf-8')
            doc.close()
        samples.append(info)
    result = {'report_count': len(reports), 'clean_cache_count': len(cached),
              'unique_clean_filenames': len(clean_map), 'cache_mismatch_count': len(mismatch),
              'stage_totals': totals, 'samples': samples, 'reports': rows,
              'limitations': 'Numeric tokens include dates, page numbers, disclaimers and chart ticks. Counts are not semantic retention or accuracy. Samples are purposeful, not representative.'}
    (OUT/'audit_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k != 'reports'}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
