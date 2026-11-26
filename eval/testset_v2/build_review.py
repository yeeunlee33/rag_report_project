"""평가 질문 v2 검토 페이지 만들기 (API 호출 없음). 프로젝트 .venv에서 실행.

입력: data/eval/testset_v2/selected.json(verify.py가 고른 약 100개), pages.json, img/<n>.png
출력: data/eval/testset_v2/review/index.html (+ img 폴더를 그대로 참조)

- 후보마다 원본 쪽 이미지에 정답(빨강)과 anchor(파랑) 위치를 표시한다.
  위치는 PDF 텍스트 레이어 검색 결과다. 같은 글자가 여러 곳에 있으면 모두 표시된다.
- 파서 출력은 보여주지 않는다(어느 파이프라인에도 유리하지 않게).
- 판정: 채택 / 버림. 질문·정답·유형은 고쳐서 채택할 수 있다.
- 판정은 브라우저 localStorage에 저장되고 'JSON 내보내기'로 testset_v2.json을 받는다.

사용: python eval/testset_v2/build_review.py
      python -m http.server 8766 --directory data/eval/testset_v2  → http://127.0.0.1:8766/review/
"""
import json
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/eval/testset_v2'


def boxes(page, text, limit=8):
    """텍스트 레이어에서 text 위치를 페이지 대비 비율 좌표로 반환."""
    probe = text.strip()
    if len(probe) < 2:
        return []
    w, h = page.rect.width, page.rect.height
    return [[round(r.x0 / w, 4), round(r.y0 / h, 4), round((r.x1 - r.x0) / w, 4), round((r.y1 - r.y0) / h, 4)]
            for r in page.search_for(probe)[:limit]]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    cands = json.loads((DATA / 'selected.json').read_text(encoding='utf-8'))
    pages = {p['n']: p for p in json.loads((DATA / 'pages.json').read_text(encoding='utf-8'))}
    docs = {}
    for c in cands:
        pg = pages[c['n']]
        if pg['pdf_path'] not in docs:
            docs[pg['pdf_path']] = pymupdf.open(pg['pdf_path'])
        page = docs[pg['pdf_path']][c['page'] - 1]
        c['ans_boxes'] = boxes(page, c['answer'])
        c['anc_boxes'] = boxes(page, c['anchor'])
    (DATA / 'review').mkdir(exist_ok=True)
    html = TEMPLATE.replace('__DATA__', json.dumps(cands, ensure_ascii=False))
    (DATA / 'review' / 'index.html').write_text(html, encoding='utf-8')
    print(f'후보 {len(cands)}개 → {DATA / "review" / "index.html"}')


TEMPLATE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>평가 질문 검토</title>
<style>
body{margin:0;font-family:system-ui,'Malgun Gothic',sans-serif;font-size:14px;display:flex;height:100vh}
#nav{width:250px;overflow:auto;border-right:1px solid #ccc;padding:8px;box-sizing:border-box}
#nav div{padding:3px 6px;cursor:pointer;border-radius:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#nav div.cur{background:#dde8ff}
.ok{color:#08750f}.no{color:#b00;text-decoration:line-through}.todo{color:#666}
#main{flex:1;display:flex;overflow:hidden}
#imgwrap{flex:1;overflow:auto;padding:8px}
#pg{position:relative;display:inline-block}
#pg img{width:900px;display:block;border:1px solid #999}
.box{position:absolute;border:2px solid;pointer-events:none}
.box.a{border-color:#e00;background:rgba(255,0,0,.12)}.box.b{border-color:#06f;background:rgba(0,100,255,.10)}
#side{width:420px;padding:12px;overflow:auto;border-left:1px solid #ccc;box-sizing:border-box}
textarea,input,select{width:100%;box-sizing:border-box;font:inherit;margin:2px 0 8px}
textarea{height:70px}
button{font:inherit;padding:6px 14px;margin:2px}
#stats{font-size:13px;margin-bottom:8px}
.meta{color:#555;font-size:12px;margin-bottom:8px}
.lg{font-size:12px}.lg span{padding:0 4px}
</style></head><body>
<div id="nav"></div>
<div id="main"><div id="imgwrap"><div id="pg"><img id="img"></div></div>
<div id="side">
 <div id="stats"></div>
 <div class="lg"><span style="border:2px solid #e00">정답</span> <span style="border:2px solid #06f">anchor</span> 위치(텍스트 레이어 검색)</div>
 <div class="meta" id="meta"></div>
 <label>유형</label><select id="type"><option>table</option><option>chart</option><option>prose</option></select>
 <label>질문</label><textarea id="q"></textarea>
 <label>정답 (쪽에 인쇄된 그대로)</label><input id="ans">
 <label>anchor (정답과 같은 줄·문장의 단서)</label><input id="anc">
 <div class="meta" id="ev"></div>
 <button id="accept" style="background:#cfc">채택 (A)</button>
 <button id="reject" style="background:#fcc">버림 (R)</button>
 <button id="prev">◀</button><button id="next">▶</button>
 <label style="margin-top:10px;display:block">메모</label><input id="note">
 <hr><button id="export">JSON 내보내기</button> <button id="reset">초기화</button>
 <p class="meta">기준: ① 정답이 쪽에 그대로 인쇄돼 있다 ② 질문만 보고 정답이 하나로 정해진다(증권사·대상·시점) ③ 유형이 맞다(표 안 값이면 table).
 축 눈금을 읽은 값, 이미지 속 글자, 계산이 필요한 값은 버림.</p>
</div></div>
<script>
const C = __DATA__;
const KEY = 'testset_v2_review_selected';
let st; try { st = JSON.parse(localStorage.getItem(KEY) || 'null'); } catch (e) {}
st = st || {cur: 0, d: {}};
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} renderNav(); };
const $ = id => document.getElementById(id);
function get(c) { return Object.assign({type: c.type, question: c.question, answer: c.answer, anchor: c.anchor, verdict: null, note: ''}, st.d[c.id] || {}); }
function renderNav() {
  const cnt = {table: [0, 0], chart: [0, 0], prose: [0, 0]}; let done = 0;
  $('nav').innerHTML = C.map((c, i) => { const g = get(c); if (g.verdict) done++; if (cnt[g.type]) { cnt[g.type][1]++; if (g.verdict === 'ok') cnt[g.type][0]++; }
    const cls = g.verdict === 'ok' ? 'ok' : g.verdict === 'no' ? 'no' : 'todo';
    return `<div data-i="${i}" class="${cls}${i === st.cur ? ' cur' : ''}">${i + 1}. [${g.type}] ${g.question}</div>`; }).join('');
  $('stats').innerHTML = `검토 ${done}/${C.length} · 채택 table ${cnt.table[0]} · chart ${cnt.chart[0]} · prose ${cnt.prose[0]}`;
  $('nav').querySelectorAll('div').forEach(d => d.onclick = () => { store(); st.cur = +d.dataset.i; save(); show(); });
}
function store() { const c = C[st.cur]; st.d[c.id] = Object.assign(get(c), {type: $('type').value, question: $('q').value, answer: $('ans').value, anchor: $('anc').value, note: $('note').value}); }
function show() {
  const c = C[st.cur], g = get(c);
  $('img').src = `../img/${c.n}.png`;
  $('pg').querySelectorAll('.box').forEach(b => b.remove());
  for (const [cls, bs] of [['a', c.ans_boxes], ['b', c.anc_boxes]]) for (const [x, y, w, h] of bs) {
    const d = document.createElement('div'); d.className = 'box ' + cls;
    Object.assign(d.style, {left: x * 100 + '%', top: y * 100 + '%', width: w * 100 + '%', height: h * 100 + '%'}); $('pg').appendChild(d); }
  $('meta').textContent = `${c.firm} · ${c.date} · p${c.page} · ${c.title} · anchor 거리 ${c.anchor_dist ?? '못 찾음'}`;
  $('type').value = g.type; $('q').value = g.question; $('ans').value = g.answer; $('anc').value = g.anchor; $('note').value = g.note;
  $('ev').innerHTML = (c.evidence ? '근거(gpt-4o): ' + c.evidence + '<br>' : '') + `교차 확인(gpt-4.1, 정답 안 보고 답함): <b>${c.blind_answer}</b> · 위치 ${c.blind_source}` + (c.type_agree ? '' : ' <b style="color:#b00">← 유형 판정이 다름</b>');
  const first = c.ans_boxes[0]; if (first) $('imgwrap').scrollTop = first[1] * $('img').clientHeight - 200;
  renderNav();
}
function verdict(v) { store(); st.d[C[st.cur].id].verdict = v; if (st.cur < C.length - 1) st.cur++; save(); show(); }
$('accept').onclick = () => verdict('ok'); $('reject').onclick = () => verdict('no');
$('prev').onclick = () => { store(); st.cur = Math.max(0, st.cur - 1); save(); show(); };
$('next').onclick = () => { store(); st.cur = Math.min(C.length - 1, st.cur + 1); save(); show(); };
document.addEventListener('keydown', e => { if (['TEXTAREA', 'INPUT', 'SELECT'].includes(e.target.tagName)) return;
  if (e.key === 'a') verdict('ok'); if (e.key === 'r') verdict('no'); if (e.key === 'ArrowRight') $('next').click(); if (e.key === 'ArrowLeft') $('prev').click(); });
$('export').onclick = () => { store(); save();
  const out = C.map(c => { const g = get(c); return {id: c.id, filename: c.filename, page: c.page, firm: c.firm, date: c.date, title: c.title,
    type: g.type, question: g.question, answer: g.answer, anchor: g.anchor, verdict: g.verdict, edited: g.question !== c.question || g.answer !== c.answer || g.type !== c.type, note: g.note}; });
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'})); a.download = 'testset_v2.json'; a.click(); };
$('reset').onclick = () => { if (confirm('검토 내용을 모두 지울까요?')) { try { localStorage.removeItem(KEY); } catch (e) {} location.reload(); } };
$('img').onload = () => { const f = C[st.cur].ans_boxes[0]; if (f) $('imgwrap').scrollTop = f[1] * $('img').clientHeight - 200; };
show();
</script></body></html>
"""

if __name__ == '__main__':
    main()
