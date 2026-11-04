"""정답 검토 시트 생성 (API 호출 없음).

review/index.html : 페이지 이미지(200dpi) + 정답 후보 + 원문 글자 줄 목록
review/img/*.png  : 검토용 원문 렌더링

정답 후보는 PDF 텍스트 레이어(원래 글자)에서 같은 높이의 단어를 한 줄로 묶어 만든다.
파서 결과는 일부러 보여주지 않는다(정답이 특정 파서 출력에 끌려가지 않도록).
사람이 이미지와 대조해 맞음/수정/제외를 정하면 브라우저 localStorage에 저장되고,
'JSON 내보내기'로 ground_truth.json을 받을 수 있다.
"""
import json
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
OUT = HERE / 'review'
SEL = json.loads((HERE / 'final_selection.json').read_text(encoding='utf-8'))
NUM = re.compile(r'^[\-−+(]?[\d,]+(\.\d+)?[%)]?$')
PER_PAGE = 5

# 표가 아닌 페이지(그래프·본문)는 텍스트 줄로 정답을 만들기 어려워, 원문에서 확인한 값을 후보로 둔다.
VALUE_SEEDS = {
    'graph_2': [['대한항공', '1,539'], ['아시아나항공', '-342'], ['제주항공', '-112'],
                ['진에어', '-19'], ['티웨이항공', '-265'], ['에어부산', '-5']],
    'fixed_graph_missing': [['2026F 1Q', '4,011'], ['2026F 4Q', '3,987']],
    'fixed_prose_numbers': [['계약금액', '6,271억원'], ['공급 규모', '684MW']],
}


def text_lines(page):
    words = sorted(page.get_text('words'), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines, cur, y = [], [], None
    for w in words:
        yc = (w[1] + w[3]) / 2
        if y is None or abs(yc - y) <= 2.5:
            cur.append(w)
            y = yc if y is None else y
        else:
            lines.append(cur)
            cur, y = [w], yc
    if cur:
        lines.append(cur)
    return [[w[4].replace('−', '-') for w in sorted(l, key=lambda w: w[0])] for l in lines]


def to_cells(tokens):
    """앞쪽 글자 토큰은 행 이름 한 칸으로 합치고, 이후 토큰은 각각 한 칸."""
    i = 0
    while i < len(tokens) and not NUM.match(tokens[i]):
        i += 1
    head = ' '.join(tokens[:i])
    return ([head] if head else []) + tokens[i:]


def spread(items, k):
    if len(items) <= k:
        return items
    return [items[round(j * (len(items) - 1) / (k - 1))] for j in range(k)]


def main():
    (OUT / 'img').mkdir(parents=True, exist_ok=True)
    pages = []
    for s in SEL:
        page = pymupdf.open(HERE / 'sample_pdfs' / f"{s['id']}.pdf")[0]
        page.get_pixmap(dpi=200).save(OUT / 'img' / f"{s['id']}.png")
        lines = text_lines(page)
        if s['id'] in VALUE_SEEDS:
            items = [{'kind': 'value', 'cells': c} for c in VALUE_SEEDS[s['id']]]
        else:
            numeric = [l for l in lines if sum(bool(NUM.match(t)) for t in l) >= 3]
            pool = numeric if len(numeric) >= 3 else [l for l in lines if len(l) >= 3]
            items = [{'kind': 'row', 'cells': to_cells(l)} for l in spread(pool, PER_PAGE)]
        pages.append({**s, 'items': items, 'lines': [' '.join(l) for l in lines]})
    html = TEMPLATE.replace('__DATA__', json.dumps(pages, ensure_ascii=False))
    (OUT / 'index.html').write_text(html, encoding='utf-8')
    print(f"{len(pages)} pages, {sum(len(p['items']) for p in pages)} candidates -> {OUT / 'index.html'}")


TEMPLATE = r'''<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>파서 비교 정답 검토</title>
<style>
body{font-family:system-ui,'Malgun Gothic',sans-serif;margin:0;color:#222;background:#f6f6f4}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:5;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header b{font-size:16px} .prog{color:#555}
button{font:inherit;padding:4px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
button:hover{background:#eee} button.on-ok{background:#d9f2df;border-color:#5aa36b} button.on-drop{background:#f5dada;border-color:#c66}
nav{display:flex;gap:4px;flex-wrap:wrap} nav button{padding:2px 8px;font-size:13px} nav button.done{background:#d9f2df}
main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:16px;padding:16px}
.img{background:#fff;border:1px solid #ddd;overflow:auto;max-height:calc(100vh - 110px)} .img img{width:100%;display:block;cursor:zoom-in} .img.zoom img{width:200%;cursor:zoom-out}
.panel{max-height:calc(100vh - 110px);overflow:auto}
.meta{font-size:13px;color:#555;margin-bottom:8px} .why{font-weight:600;color:#222}
.help{font-size:13px;background:#fff8e1;border:1px solid #eed9a0;padding:8px 10px;border-radius:6px;margin-bottom:10px;line-height:1.5}
.item{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px;margin-bottom:8px}
.item.ok{border-color:#5aa36b;background:#f3fbf5} .item.drop{opacity:.5}
.item input.cells{width:100%;box-sizing:border-box;font:13px ui-monospace,Consolas,monospace;padding:5px}
.item input.note{width:100%;box-sizing:border-box;font-size:12px;padding:4px;margin-top:4px;border:1px solid #ddd}
.row{display:flex;gap:6px;align-items:center;margin-top:6px;font-size:12px;color:#666}
.kind{font-size:11px;padding:1px 6px;border-radius:4px;background:#eef;color:#335}
details{background:#fff;border:1px solid #ddd;border-radius:8px;padding:6px 8px;margin-top:10px}
.line{font:12px ui-monospace,Consolas,monospace;display:flex;gap:6px;align-items:center;padding:2px 0;border-bottom:1px dashed #eee}
.line button{padding:0 6px;font-size:12px}
textarea{width:100%;height:120px;font:12px monospace}
</style></head><body>
<header><b>정답 검토</b><span class="prog" id="prog"></span><nav id="nav"></nav>
<span style="flex:1"></span><button id="export">JSON 내보내기</button><button id="reset" title="저장된 검토 내용 삭제">초기화</button></header>
<main><div class="img" id="imgbox"><img id="img" alt="원문 페이지"></div><div class="panel" id="panel"></div></main>
<script>
const DATA = __DATA__;
const KEY = 'parser_gt_review_v1';
let st = JSON.parse(localStorage.getItem(KEY) || 'null');
if (!st) { st = {cur: 0, pages: {}}; DATA.forEach(p => st.pages[p.id] = {items: p.items.map(i => ({...i, cells: i.cells.join(' | '), status: 'pending', note: ''})), page_note: ''}); }
const save = () => { localStorage.setItem(KEY, JSON.stringify(st)); renderNav(); };
const pageDone = id => { const it = st.pages[id].items; return it.length > 0 && it.every(i => i.status !== 'pending') && it.some(i => i.status === 'ok'); };
function renderNav() {
  const nav = document.getElementById('nav'); nav.innerHTML = '';
  DATA.forEach((p, k) => { const b = document.createElement('button'); b.textContent = k + 1; b.title = p.id;
    if (pageDone(p.id)) b.className = 'done'; if (k === st.cur) b.style.outline = '2px solid #333';
    b.onclick = () => { st.cur = k; save(); render(); }; nav.appendChild(b); });
  const n = DATA.filter(p => pageDone(p.id)).length;
  document.getElementById('prog').textContent = `완료 ${n} / ${DATA.length}쪽`;
}
function render() {
  const p = DATA[st.cur], s = st.pages[p.id];
  document.getElementById('img').src = 'img/' + p.id + '.png';
  const panel = document.getElementById('panel'); panel.innerHTML = '';
  panel.insertAdjacentHTML('beforeend', `<div class="meta"><span class="why">${st.cur + 1}. ${p.why}</span><br>${p.firm} · ${p.sector} · ${p.page}쪽 · <code>${p.id}</code></div>
  <div class="help">각 후보가 <b>원문 이미지의 한 행(또는 그래프·본문 값)</b>과 맞는지 확인하세요.<br>
  · 칸은 <code>|</code>로 구분합니다. 행 이름이 잘렸거나 옆 표 값이 섞였으면 직접 고치세요.<br>
  · 맞으면 <b>맞음</b>, 판단이 어렵거나 의미 없는 줄이면 <b>제외</b>. 행이 부족하면 아래 원문 글자 줄에서 <b>+</b>로 추가하세요.<br>
  · 이미지를 클릭하면 확대됩니다. 값은 PDF 원래 글자에서 가져온 것이라 숫자 오타는 거의 없고, <b>행·열 묶음이 맞는지</b>가 핵심입니다.</div>`);
  s.items.forEach((it, i) => {
    const d = document.createElement('div'); d.className = 'item ' + (it.status === 'ok' ? 'ok' : it.status === 'drop' ? 'drop' : '');
    d.innerHTML = `<span class="kind">${it.kind === 'row' ? '표 행' : '값'}</span>
      <input class="cells" value="${it.cells.replace(/"/g, '&quot;')}">
      <input class="note" placeholder="메모 (선택): 예) 행 이름은 '현재주가(원,$)'" value="${(it.note || '').replace(/"/g, '&quot;')}">
      <div class="row"><button class="ok">맞음</button><button class="drop">제외</button><span style="flex:1"></span><button class="del" title="후보 삭제">삭제</button></div>`;
    const [cells, note] = d.querySelectorAll('input');
    cells.oninput = () => { it.cells = cells.value; save(); }; note.oninput = () => { it.note = note.value; save(); };
    const ok = d.querySelector('.ok'), drop = d.querySelector('.drop');
    if (it.status === 'ok') ok.classList.add('on-ok'); if (it.status === 'drop') drop.classList.add('on-drop');
    ok.onclick = () => { it.status = it.status === 'ok' ? 'pending' : 'ok'; save(); render(); };
    drop.onclick = () => { it.status = it.status === 'drop' ? 'pending' : 'drop'; save(); render(); };
    d.querySelector('.del').onclick = () => { s.items.splice(i, 1); save(); render(); };
    panel.appendChild(d);
  });
  panel.insertAdjacentHTML('beforeend', `<div class="item"><input class="note" id="pnote" placeholder="이 페이지 전체 메모 (선택)" value="${(s.page_note || '').replace(/"/g, '&quot;')}"></div>`);
  document.getElementById('pnote').oninput = e => { s.page_note = e.target.value; save(); };
  const det = document.createElement('details'); det.innerHTML = `<summary>원문 글자 줄 ${p.lines.length}개 (PDF 텍스트 레이어, 같은 높이 단어 묶음)</summary>`;
  p.lines.forEach(l => { const r = document.createElement('div'); r.className = 'line';
    const b = document.createElement('button'); b.textContent = '+'; b.title = '정답 후보로 추가';
    b.onclick = () => { s.items.push({kind: 'row', cells: l.split(' ').join(' | '), status: 'pending', note: ''}); save(); render(); };
    r.appendChild(b); r.appendChild(document.createTextNode(l)); det.appendChild(r); });
  panel.appendChild(det);
  panel.insertAdjacentHTML('beforeend', `<div class="row" style="margin-top:12px"><button id="prev">← 이전</button><button id="next">다음 →</button></div>`);
  document.getElementById('prev').onclick = () => { if (st.cur > 0) { st.cur--; save(); render(); } };
  document.getElementById('next').onclick = () => { if (st.cur < DATA.length - 1) { st.cur++; save(); render(); } };
  document.getElementById('imgbox').scrollTop = 0; renderNav();
}
document.getElementById('imgbox').onclick = e => e.currentTarget.classList.toggle('zoom');
function exportJson() {
  return {created: new Date().toISOString(), method: '원문 이미지(200dpi)와 PDF 텍스트 레이어를 사람이 대조해 확정. 파서 출력은 보지 않음.',
    pages: DATA.map(p => ({id: p.id, filename: p.filename, page: p.page, page_note: st.pages[p.id].page_note,
      items: st.pages[p.id].items.filter(i => i.status === 'ok').map(i => ({kind: i.kind, cells: i.cells.split('|').map(c => c.trim()).filter(Boolean), note: i.note})),
      dropped: st.pages[p.id].items.filter(i => i.status === 'drop').length}))};
}
window.exportGroundTruth = exportJson;
document.getElementById('export').onclick = () => {
  const blob = new Blob([JSON.stringify(exportJson(), null, 2)], {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'ground_truth.json'; a.click(); };
document.getElementById('reset').onclick = () => { if (confirm('검토 내용을 모두 지울까요?')) { localStorage.removeItem(KEY); location.reload(); } };
render();
</script></body></html>
'''

if __name__ == '__main__':
    main()
