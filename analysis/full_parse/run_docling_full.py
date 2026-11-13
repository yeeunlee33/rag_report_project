"""리포트 전체를 Docling으로 파싱한다. 중간에 꺼도 이어서 돌릴 수 있다. .venv-docling에서 실행.

설정은 parser_comparison에서 정한 값(README "Docling 설정 결정")을 따른다.
  do_ocr=False(텍스트 레이어 사용), TableFormer ACCURATE, cell_matching=True, CPU, 스레드 기본값

출력: data/parsed_docling/ (gitignore 대상인 data/ 아래. 리포트 원문이 들어 있으므로 올리지 않음)
  <id>.pages.json : [{page_num, markdown, picture_text}]   ← 쪽 번호 보존 (Loader.py는 쪽을 합쳐 잃음)
  <id>.docling.json : Docling 문서 전체(표 칸 좌표 등, 자동 검사용)
  progress.jsonl  : 리포트별 {id, filename, pages, seconds, status}

이어 돌리기
  - <id>.pages.json이 있으면 건너뛴다. 파일은 임시 이름으로 쓴 뒤 이름을 바꾸므로, 중간에 꺼져도 반쯤 쓴 파일이 남지 않는다.
  - 실패한 리포트는 progress.jsonl에 status=error로 남기고 다음으로 넘어간다(다음 실행 때 다시 시도).

사용
  python run_docling_full.py --list pilot_reports.json   # 시험 운영
  python run_docling_full.py --all                       # 전체
"""
import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'data/loader_metadata/reports_cache.json'
OUT = ROOT / 'data/parsed_docling'


def report_id(filename):
    # 파일 이름에 한글·공백·특수문자가 많아 짧은 해시로 저장 이름을 만든다(원래 이름은 pages.json 안에 기록)
    return hashlib.sha1(filename.encode('utf-8')).hexdigest()[:12]


def write_atomic(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def make_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def pages_of(doc, n_pages):
    # 그래프 속 글자: Docling은 마크다운에서 버리므로(<!-- image -->) 쪽별로 따로 모은다
    pic = {}
    for t in doc.texts:
        if t.parent and t.parent.cref.startswith('#/pictures') and t.prov:
            pic.setdefault(t.prov[0].page_no, []).append(t.text)
    return [{'page_num': p, 'markdown': doc.export_to_markdown(page_no=p),
             'picture_text': '\n'.join(pic.get(p, []))} for p in range(1, n_pages + 1)]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--list', help='파싱할 리포트 filename 목록 JSON')
    g.add_argument('--all', action='store_true')
    args = ap.parse_args()

    reports = json.loads(CACHE.read_text(encoding='utf-8'))
    if args.list:
        want = set(json.loads(Path(args.list).read_text(encoding='utf-8')))
        reports = [r for r in reports if r['filename'] in want]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [r for r in reports if not (OUT / f"{report_id(r['filename'])}.pages.json").exists()]
    pages_todo = sum(int(r['total_pages']) for r in todo)
    print(f'대상 {len(reports)}개, 완료 {len(reports) - len(todo)}개, 남은 {len(todo)}개({pages_todo}쪽)', flush=True)
    if not todo:
        return

    import pymupdf
    conv = make_converter()
    done_pages, t_all = 0, time.perf_counter()
    for i, r in enumerate(todo, 1):
        rid, t0 = report_id(r['filename']), time.perf_counter()
        rec = {'id': rid, 'filename': r['filename']}
        try:
            n = pymupdf.open(r['pdf_path']).page_count
            doc = conv.convert(r['pdf_path']).document
            pages = pages_of(doc, n)
            write_atomic(OUT / f'{rid}.docling.json', json.dumps(doc.export_to_dict(), ensure_ascii=False))
            write_atomic(OUT / f'{rid}.pages.json', json.dumps(
                {'filename': r['filename'], 'pdf_path': r['pdf_path'], 'pages': pages}, ensure_ascii=False))
            rec.update(pages=n, seconds=round(time.perf_counter() - t0, 1), status='ok')
            done_pages += n
        except Exception as e:
            rec.update(seconds=round(time.perf_counter() - t0, 1), status='error', error=f'{type(e).__name__}: {e}',
                       trace=traceback.format_exc()[-800:])
        with open(OUT / 'progress.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        el = time.perf_counter() - t_all
        rate = el / done_pages if done_pages else 0
        print(f"[{i}/{len(todo)}] {rec['status']} {rec.get('pages', '?')}쪽 {rec['seconds']}s | "
              f"쪽당 {rate:.1f}s, 남은 예상 {(pages_todo - done_pages) * rate / 3600:.1f}h", flush=True)


if __name__ == '__main__':
    main()
