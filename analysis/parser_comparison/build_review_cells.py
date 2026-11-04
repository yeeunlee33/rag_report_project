"""셀 단위 정답 검토 시트 생성 (API 호출 없음).

입력: gt_cells_draft.json (행 이름, 열 이름, 값 후보), sample_pdfs/*.pdf
출력: review/cells.html (+ review/img/*.png 재사용, 없으면 200dpi로 생성)

- 후보를 클릭하면 원문 이미지에서 그 값(주황)과 행 이름(파랑)이 있는 위치를 표시한다.
  위치는 PDF 텍스트 레이어 검색 결과이며, 같은 글자가 여러 곳에 있으면 모두 표시된다.
- 파서 출력은 보여주지 않는다.
- 판정은 브라우저 localStorage에 저장되고 'JSON 내보내기'로 ground_truth_cells.json을 받는다.
"""
import json
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
OUT = HERE / 'review'
DPI = 200


def boxes(page, text, limit=6):
    """텍스트 레이어에서 text 위치를 찾아 페이지 대비 비율 좌표로 반환."""
    probe = text.split(' > ')[-1].strip()
    if len(probe) > 14:
        probe = probe[:14]
    if len(probe) < 2 and not probe.isdigit():
        return []   # '-' 같은 한 글자는 페이지 전체에 흩어져 있어 표시하지 않음
    w, h = page.rect.width, page.rect.height
    return [[r.x0 / w, r.y0 / h, (r.x1 - r.x0) / w, (r.y1 - r.y0) / h]
            for r in page.search_for(probe)[:limit]]


def main():
    draft = json.loads((HERE / 'gt_cells_draft.json').read_text(encoding='utf-8'))
    sel = {s['id']: s for s in json.loads((HERE / 'final_selection.json').read_text(encoding='utf-8'))}
    (OUT / 'img').mkdir(parents=True, exist_ok=True)
    pages = []
    for cid in dict.fromkeys(c['id'] for c in draft):
        page = pymupdf.open(HERE / 'sample_pdfs' / f'{cid}.pdf')[0]
        img = OUT / 'img' / f'{cid}.png'
        if not img.exists():
            page.get_pixmap(dpi=DPI).save(img)
        cells = []
        for c in (c for c in draft if c['id'] == cid):
            cells.append({k: c[k] for k in ('table', 'row', 'col', 'value', 'prev', 'note')}
                         | {'vbox': boxes(page, c['value']), 'rbox': boxes(page, c['row'])})
        pages.append({'id': cid, 'why': sel[cid]['why'], 'firm': sel[cid]['firm'], 'sector': sel[cid]['sector'],
                      'page': sel[cid]['page'], 'filename': sel[cid]['filename'], 'cells': cells})
    html = TEMPLATE.replace('__DATA__', json.dumps(pages, ensure_ascii=False))
    (OUT / 'cells.html').write_text(html, encoding='utf-8')
    print(f"{len(pages)} pages, {sum(len(p['cells']) for p in pages)} cells -> {OUT / 'cells.html'}")


TEMPLATE = r'''<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>셀 단위 정답 검토</title>
<style>
body{font-family:system-ui,'Malgun Gothic',sans-serif;margin:0;color:#222;background:#f6f6f4}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:5;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header b{font-size:16px} .prog{color:#555}
button{font:inherit;padding:4px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
button:hover{background:#eee}
nav{display:flex;gap:4px;flex-wrap:wrap} nav button{padding:2px 8px;font-size:13px} nav button.done{background:#d9f2df}
main{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:16px;padding:16px}
.imgwrap{background:#fff;border:1px solid #ddd;overflow:auto;max-height:calc(100vh - 110px)}
.stage{position:relative;width:100%} .stage.zoom{width:200%} .stage img{width:100%;display:block}
.hl{position:absolute;pointer-events:none;border-radius:2px}
.hl.v{outline:3px solid #f08c00;background:rgba(240,140,0,.15)} .hl.r{outline:2px solid #1c7ed6;background:rgba(28,126,214,.12)}
.panel{max-height:calc(100vh - 110px);overflow:auto}
.meta{font-size:13px;color:#555;margin-bottom:8px} .why{font-weight:600;color:#222}
.help{font-size:13px;background:#fff8e1;border:1px solid #eed9a0;padding:8px 10px;border-radius:6px;margin-bottom:10px;line-height:1.55}
.tbl{font-size:12px;color:#666;margin:10px 0 4px;font-weight:600}
.cell{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px;margin-bottom:8px;cursor:pointer}
.cell.sel{box-shadow:0 0 0 2px #f08c00} .cell.ok{border-color:#5aa36b;background:#f3fbf5} .cell.fix{border-color:#e0a800;background:#fffbea} .cell.drop{opacity:.45}
.grid{display:grid;grid-template-columns:52px 1fr;gap:4px 6px;align-items:center;font-size:12px}
.grid label{color:#777;text-align:right} .grid input,.grid textarea{font:13px ui-monospace,Consolas,monospace;padding:4px;border:1px solid #ccc;border-radius:4px;width:100%;box-sizing:border-box}
.grid textarea{resize:vertical;min-height:28px}
.grid input.changed,.grid textarea.changed{background:#fff3bf}
.tags{font-size:11px;margin:4px 0 0 58px;color:#666;display:flex;gap:6px;flex-wrap:wrap}
.tag{padding:1px 6px;border-radius:4px;background:#eef} .tag.prev{background:#d9f2df}
.acts{display:flex;gap:6px;margin-top:6px;margin-left:58px}
.acts .ok.on{background:#d9f2df;border-color:#5aa36b} .acts .drop.on{background:#f5dada;border-color:#c66}
.legend{font-size:12px;color:#555} .legend i{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 3px 0 8px}
</style></head><body>
<header><b>셀 단위 정답 검토</b><span class="prog" id="prog"></span><nav id="nav"></nav>
<span class="legend"><i style="outline:3px solid #f08c00"></i>값 <i style="outline:2px solid #1c7ed6"></i>행 이름</span>
<span style="flex:1"></span><button id="add">+ 셀 추가</button><button id="export">JSON 내보내기</button><button id="reset">초기화</button></header>
<main><div class="imgwrap" id="imgwrap"><div class="stage" id="stage"><img id="img" alt="원문 페이지"></div></div><div class="panel" id="panel"></div></main>
<script>
const DATA = __DATA__;
const KEY = 'parser_gt_cells_v1';
let st = JSON.parse(localStorage.getItem(KEY) || 'null');
if (!st) { st = {cur: 0, sel: 0, pages: {}};
  DATA.forEach(p => st.pages[p.id] = {note: '', cells: p.cells.map(c => ({table: c.table, row: c.row, col: c.col, value: c.value,
    orig: {row: c.row, col: c.col, value: c.value}, prev: c.prev, hint: c.note, vbox: c.vbox, rbox: c.rbox, status: 'pending', note: ''}))}); }
const save = () => { localStorage.setItem(KEY, JSON.stringify(st)); renderNav(); };
const edited = c => c.row !== c.orig.row || c.col !== c.orig.col || c.value !== c.orig.value;
const done = id => st.pages[id].cells.every(c => c.status !== 'pending');
function renderNav() {
  const nav = document.getElementById('nav'); nav.innerHTML = '';
  DATA.forEach((p, k) => { const b = document.createElement('button'); b.textContent = k + 1; b.title = p.why;
    if (done(p.id)) b.className = 'done'; if (k === st.cur) b.style.outline = '2px solid #333';
    b.onclick = () => { st.cur = k; st.sel = 0; save(); render(); }; nav.appendChild(b); });
  const all = DATA.flatMap(p => st.pages[p.id].cells), dec = all.filter(c => c.status !== 'pending').length;
  document.getElementById('prog').textContent = `판정 ${dec} / ${all.length}셀 · 완료 ${DATA.filter(p => done(p.id)).length} / ${DATA.length}쪽`;
}
function drawBoxes(c) {
  const stage = document.getElementById('stage'); stage.querySelectorAll('.hl').forEach(e => e.remove());
  if (!c) return;
  const put = (b, cls) => { const d = document.createElement('div'); d.className = 'hl ' + cls;
    Object.assign(d.style, {left: b[0] * 100 + '%', top: b[1] * 100 + '%', width: b[2] * 100 + '%', height: b[3] * 100 + '%'}); stage.appendChild(d); return d; };
  (c.rbox || []).forEach(b => put(b, 'r'));
  const v = (c.vbox || []).map(b => put(b, 'v'));
  const first = v[0] || stage.querySelector('.hl.r');
  if (first) { const w = document.getElementById('imgwrap'); w.scrollTo({top: first.offsetTop - w.clientHeight / 3, left: first.offsetLeft - w.clientWidth / 3, behavior: 'smooth'}); }
}
function field(label, c, key, multiline) {
  const tag = multiline ? 'textarea' : 'input';
  return `<label>${label}</label><${tag} data-k="${key}" class="${c[key] !== (c.orig ? c.orig[key] : c[key]) ? 'changed' : ''}" ${multiline ? '' : `value="${c[key].replace(/"/g, '&quot;')}"`}>${multiline ? c[key].replace(/</g, '&lt;') : ''}${multiline ? '</textarea>' : ''}`;
}
function render() {
  const p = DATA[st.cur], s = st.pages[p.id];
  document.getElementById('img').src = 'img/' + p.id + '.png';
  const panel = document.getElementById('panel'); panel.innerHTML = '';
  panel.insertAdjacentHTML('beforeend', `<div class="meta"><span class="why">${st.cur + 1}. ${p.why}</span><br>${p.firm} · ${p.sector} · ${p.page}쪽 · <code>${p.id}</code></div>
  <div class="help">셀마다 <b>그 값이 정말 그 행과 그 열이 만나는 칸에 있는지</b> 원문 이미지로 확인하세요.<br>
  · 셀을 클릭하면 이미지에 <span style="color:#f08c00">값</span>과 <span style="color:#1c7ed6">행 이름</span> 위치가 표시됩니다(같은 글자가 여러 곳이면 모두 표시). 이미지를 더블클릭하면 확대됩니다.<br>
  · <code>&gt;</code>는 계층입니다. 행: 병합 셀·들여쓰기(예: 고리 &gt; #3,4), 열: 다단 머리행(예: 주가수익률(%) &gt; 1W).<br>
  · 맞으면 <b>맞음</b>. 틀린 곳은 칸을 직접 고치면 <b>수정</b>으로 기록됩니다. 판단이 어렵거나 정답으로 부적절하면 <b>제외</b>.<br>
  · <span class="tag prev">1차 검토 ✔</span>는 지난 검토에서 그 행 값들을 맞다고 하신 항목입니다. 열 이름은 새로 확인해 주세요.</div>`);
  let lastTable = null;
  s.cells.forEach((c, i) => {
    if (c.table !== lastTable) { panel.insertAdjacentHTML('beforeend', `<div class="tbl">${c.table}</div>`); lastTable = c.table; }
    const d = document.createElement('div');
    d.className = 'cell ' + (c.status === 'ok' ? 'ok' : c.status === 'drop' ? 'drop' : edited(c) ? 'fix' : '') + (i === st.sel ? ' sel' : '');
    d.innerHTML = `<div class="grid">${field('행 이름', c, 'row')}${field('열 이름', c, 'col')}${field('값', c, 'value', c.value.length > 40)}${field('메모', c, 'note')}</div>
      <div class="tags">${c.prev ? '<span class="tag prev">1차 검토 ✔</span>' : ''}${c.hint ? `<span class="tag">${c.hint}</span>` : ''}${edited(c) ? '<span class="tag" style="background:#fff3bf">수정됨</span>' : ''}${c.added ? '<span class="tag">직접 추가</span>' : ''}</div>
      <div class="acts"><button class="ok ${c.status === 'ok' ? 'on' : ''}">${edited(c) ? '수정 확정' : '맞음'}</button><button class="drop ${c.status === 'drop' ? 'on' : ''}">제외</button>
      ${edited(c) ? '<button class="undo">원래대로</button>' : ''}</div>`;
    d.onclick = e => { if (st.sel !== i) { st.sel = i; save(); document.querySelectorAll('.cell').forEach((x, k) => x.classList.toggle('sel', k === i)); drawBoxes(c); } };
    d.querySelectorAll('[data-k]').forEach(inp => {
      inp.oninput = () => { c[inp.dataset.k] = inp.value; if (inp.dataset.k !== 'note' && c.status === 'ok') c.status = 'pending'; save(); };
      inp.onchange = () => render(); });
    d.querySelector('.ok').onclick = e => { e.stopPropagation(); c.status = c.status === 'ok' ? 'pending' : 'ok'; save(); render(); };
    d.querySelector('.drop').onclick = e => { e.stopPropagation(); c.status = c.status === 'drop' ? 'pending' : 'drop'; save(); render(); };
    const u = d.querySelector('.undo'); if (u) u.onclick = e => { e.stopPropagation(); Object.assign(c, c.orig); c.status = 'pending'; save(); render(); };
    panel.appendChild(d);
  });
  panel.insertAdjacentHTML('beforeend', `<div class="cell"><div class="grid"><label>페이지 메모</label><input id="pnote" value="${(s.note || '').replace(/"/g, '&quot;')}"></div></div>
    <div class="acts" style="margin:10px 0"><button id="prev">← 이전 쪽</button><button id="next">다음 쪽 →</button></div>`);
  document.getElementById('pnote').oninput = e => { s.note = e.target.value; save(); };
  document.getElementById('prev').onclick = () => { if (st.cur > 0) { st.cur--; st.sel = 0; save(); render(); } };
  document.getElementById('next').onclick = () => { if (st.cur < DATA.length - 1) { st.cur++; st.sel = 0; save(); render(); } };
  renderNav(); drawBoxes(s.cells[st.sel]);
}
document.getElementById('stage').ondblclick = e => e.currentTarget.classList.toggle('zoom');
document.getElementById('add').onclick = () => { const s = st.pages[DATA[st.cur].id]; const t = s.cells.length ? s.cells[s.cells.length - 1].table : '';
  s.cells.push({table: t, row: '', col: '', value: '', orig: {row: '', col: '', value: ''}, prev: false, hint: '', vbox: [], rbox: [], status: 'pending', note: '', added: true});
  st.sel = s.cells.length - 1; save(); render(); };
function exportJson() {
  return {created: new Date().toISOString(),
    method: '셀 단위(행 이름, 열 이름, 값). 후보는 원문 이미지로 작성하고, 사람이 200dpi 원문 이미지와 텍스트 레이어 위치 표시로 판정. 파서 출력은 보지 않음.',
    pages: DATA.map(p => ({id: p.id, filename: p.filename, page: p.page, note: st.pages[p.id].note,
      cells: st.pages[p.id].cells.map(c => ({table: c.table, row: c.row, col: c.col, value: c.value, status: c.status,
        verdict: c.status === 'ok' ? (c.added ? 'added' : edited(c) ? 'corrected' : 'confirmed') : c.status,
        original: c.added ? null : c.orig, note: c.note}))}))};
}
window.exportGroundTruthCells = exportJson;
document.getElementById('export').onclick = () => { const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(exportJson(), null, 2)], {type: 'application/json'})); a.download = 'ground_truth_cells.json'; a.click(); };
document.getElementById('reset').onclick = () => { if (confirm('검토 내용을 모두 지울까요?')) { localStorage.removeItem(KEY); location.reload(); } };
render();
</script></body></html>
'''

if __name__ == '__main__':
    main()
