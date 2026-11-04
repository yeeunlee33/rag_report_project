"""표본 페이지를 한 쪽 PDF로 분리하고 무료 파서(PyMuPDF4LLM, Docling)를 실행한다.

  split   : final_selection.json의 페이지를 sample_pdfs/<id>.pdf로 분리 (원본 PDF는 읽기만)
  pymupdf : 프로젝트 .venv에서 실행. Loader.py와 같은 호출(to_markdown, page_chunks=True)
  docling : .venv-docling에서 실행. OCR 끔(디지털 PDF 텍스트 레이어 사용), 표 구조 ACCURATE
  docling_acc16 / docling_fast16 : 설정 비교용. 스레드 16, 표 구조 ACCURATE / FAST

출력: outputs/<parser>/<id>.md (+ docling은 .json), outputs/<parser>/timing.json
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEL = json.loads((HERE / 'final_selection.json').read_text(encoding='utf-8'))
CACHE = HERE.parents[1] / 'data/loader_metadata/reports_cache.json'
PDFS = HERE / 'sample_pdfs'


def split():
    import pymupdf
    paths = {r['filename']: r['pdf_path'] for r in json.loads(CACHE.read_text(encoding='utf-8'))}
    PDFS.mkdir(exist_ok=True)
    for s in SEL:
        src = pymupdf.open(paths[s['filename']])
        out = pymupdf.open()
        out.insert_pdf(src, from_page=s['page'] - 1, to_page=s['page'] - 1)
        out.save(PDFS / f"{s['id']}.pdf")
        assert pymupdf.open(PDFS / f"{s['id']}.pdf").page_count == 1
    print(f'{len(SEL)} single-page PDFs written')


def run(name, convert, meta):
    out = HERE / 'outputs' / name
    out.mkdir(parents=True, exist_ok=True)
    timing = {}
    for s in SEL:
        t0 = time.perf_counter()
        md, extra = convert(PDFS / f"{s['id']}.pdf")
        timing[s['id']] = round(time.perf_counter() - t0, 2)
        (out / f"{s['id']}.md").write_text(md, encoding='utf-8')
        if extra is not None:
            (out / f"{s['id']}.json").write_text(extra, encoding='utf-8')
        print(s['id'], timing[s['id']], 's')
    (out / 'timing.json').write_text(json.dumps({**meta, 'seconds': timing}, ensure_ascii=False, indent=2),
                                     encoding='utf-8')


def run_pymupdf():
    import pymupdf
    import pymupdf4llm

    def convert(p):
        pages = pymupdf4llm.to_markdown(str(p), page_chunks=True, show_progress=False)
        return '\n\n'.join(pg.get('text', '') for pg in pages), None
    run('pymupdf4llm', convert, {'pymupdf4llm': pymupdf4llm.__version__, 'pymupdf': pymupdf.VersionBind,
                                 'call': 'to_markdown(page_chunks=True) — Loader.py와 동일'})


def run_docling(mode='ACCURATE', threads=None, name='docling'):
    import importlib.metadata as m
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode[mode]
    if threads:
        opts.accelerator_options = AcceleratorOptions(num_threads=threads, device='cpu')
    opts.table_structure_options.do_cell_matching = True
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    t0 = time.perf_counter()
    conv.convert(PDFS / f"{SEL[0]['id']}.pdf")   # 모델 로딩·다운로드 시간을 측정에서 분리 (워밍업)
    warmup = round(time.perf_counter() - t0, 1)

    def convert(p):
        doc = conv.convert(p).document
        return doc.export_to_markdown(), json.dumps(doc.export_to_dict(), ensure_ascii=False)
    run(name, convert, {'docling': m.version('docling'), 'docling-ibm-models': m.version('docling-ibm-models'),
                        'options': f'do_ocr=False, table={mode}, cell_matching=True, CPU, threads={threads or "default"}',
                             'warmup_seconds_excluded': warmup})


if __name__ == '__main__':
    {'split': split, 'pymupdf': run_pymupdf, 'docling': run_docling,
     # 설정 비교용: 같은 스레드 수(16)에서 ACCURATE vs FAST
     'docling_acc16': lambda: run_docling('ACCURATE', 16, 'docling_acc16'),
     'docling_fast16': lambda: run_docling('FAST', 16, 'docling_fast16')}[sys.argv[1]]()
