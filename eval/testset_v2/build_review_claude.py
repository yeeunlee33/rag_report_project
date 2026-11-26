"""Claude 재검증에서 답이 달랐던 문항만 사람이 판정하는 페이지 (API 호출 없음).

입력: data/eval/testset_v2/claude_verified.json, selected.json, pages.json, img/<n>.png
출력: data/eval/testset_v2/review/claude.html

- 쪽 이미지에 확정 정답(빨강)과 Claude 답(초록) 위치를 표시한다(PDF 텍스트 레이어 검색).
- 판정: 기존 정답 유지 / Claude 답으로 교체 / 문제 버림. 정답·질문은 고쳐서 저장할 수 있다.
- 'JSON 내보내기'로 claude_review.json을 받는다.

사용: python eval/testset_v2/build_review_claude.py
      http://127.0.0.1:8766/review/claude.html  (서버: .claude/launch.json의 testset-review)
"""
import json
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.testset_v2.build_review import boxes  # noqa: E402

DATA = ROOT / 'data/eval/testset_v2'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    V = json.loads((DATA / 'claude_verified.json').read_text(encoding='utf-8'))
    sel = {c['id']: c for c in json.loads((DATA / 'selected.json').read_text(encoding='utf-8'))}
    pages = {p['n']: p for p in json.loads((DATA / 'pages.json').read_text(encoding='utf-8'))}
    items = []
    for q in V:
        if q['claude_agree']:
            continue
        c = sel[q['id']]
        pg = pages[c['n']]
        with pymupdf.open(pg['pdf_path']) as doc:
            page = doc[q['page'] - 1]
            items.append({**{k: q[k] for k in ('id', 'firm', 'date', 'title', 'page', 'type', 'question', 'answer', 'anchor',
                                                'claude_answer', 'claude_source', 'claude_reason')},
                          'n': c['n'], 'gpt41_answer': c.get('blind_answer', ''),
                          'ans_boxes': boxes(page, q['answer']), 'cl_boxes': boxes(page, q['claude_answer']) if q['claude_answer'] else [],
                          'anc_boxes': boxes(page, q['anchor'])})
    (DATA / 'review').mkdir(exist_ok=True)
    (DATA / 'review' / 'claude.html').write_text(TEMPLATE.replace('__DATA__', json.dumps(items, ensure_ascii=False)), encoding='utf-8')
    print(f'판정 대상 {len(items)}개 → {DATA / "review" / "claude.html"}')


TEMPLATE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>Claude 재검증 판정</title>
<style>
body{margin:0;font-family:system-ui,'Malgun Gothic',sans-serif;font-size:14px;display:flex;height:100vh}
#nav{width:230px;overflow:auto;border-right:1px solid #ccc;padding:8px;box-sizing:border-box}
#nav div{padding:3px 6px;cursor:pointer;border-radius:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#nav div.cur{background:#dde8ff}
#imgwrap{flex:1;overflow:auto;padding:8px}
#pg{position:relative;display:inline-block}
#pg img{width:900px;display:block;border:1px solid #999}
.box{position:absolute;border:2px solid;pointer-events:none}
.box.a{border-color:#e00;background:rgba(255,0,0,.12)}.box.c{border-color:#0a0;background:rgba(0,170,0,.12)}.box.b{border-color:#06f}
#side{width:430px;padding:12px;overflow:auto;border-left:1px solid #ccc;box-sizing:border-box}
textarea,input{width:100%;box-sizing:border-box;font:inherit;margin:2px 0 8px}
button{font:inherit;padding:6px 10px;margin:2px}
.meta{color:#555;font-size:12px;margin-bottom:8px}
.k{font-weight:bold}
</style></head><body>
<div id="nav"></div>
<div id="imgwrap"><div id="pg"><img id="img"></div></div>
<div id="side">
 <div id="stats" class="meta"></div>
 <div class="meta"><span style="border:2px solid #e00">기존 정답</span> <span style="border:2px solid #0a0">Claude 답</span> <span style="border:2px solid #06f">anchor</span></div>
 <div class="meta" id="meta"></div>
 <div class="k">질문</div><textarea id="q"></textarea>
 <div>기존 정답(gpt-4o, gpt-4.1도 같음): <b id="ga"></b></div>
 <div>Claude 답: <b id="ca"></b> <span class="meta" id="cs"></span></div>
 <div class="meta" id="cr"></div>
 <div class="k">최종 정답 (고쳐 쓸 수 있음)</div><input id="fin">
 <button id="keep" style="background:#fdd">기존 정답 유지</button>
 <button id="claude" style="background:#dfd">Claude 답으로 교체</button>
 <button id="drop" style="background:#ddd">문제 버림</button><br>
 <button id="prev">◀</button><button id="next">▶</button>
 <div class="k" style="margin-top:8px">메모</div><input id="note">
 <hr><button id="export">JSON 내보내기</button>
 <p class="meta">기준: 질문이 가리키는 칸·문장의 값이 무엇인가. 답이 둘 이상 가능하거나 질문이 애매하면 '문제 버림'(또는 질문을 고쳐서 유지).</p>
</div>
<script>
const C = __DATA__, KEY = 'testset_v2_claude_review';
let st; try { st = JSON.parse(localStorage.getItem(KEY) || 'null'); } catch (e) {}
st = st || {cur: 0, d: {}};
const $ = id => document.getElementById(id);
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} nav(); };
const get = c => Object.assign({question: c.question, final: c.answer, verdict: null, note: ''}, st.d[c.id] || {});
function nav() {
  const lab = {keep: '유지', claude: '교체', drop: '버림'};
  $('nav').innerHTML = C.map((c, i) => { const g = get(c); return `<div data-i="${i}" class="${i === st.cur ? 'cur' : ''}">${g.verdict ? '[' + lab[g.verdict] + '] ' : ''}${i + 1}. ${c.question}</div>`; }).join('');
  $('nav').querySelectorAll('div').forEach(d => d.onclick = () => { store(); st.cur = +d.dataset.i; save(); show(); });
  $('stats').textContent = `판정 ${C.filter(c => get(c).verdict).length}/${C.length}`;
}
function store() { const c = C[st.cur]; st.d[c.id] = Object.assign(get(c), {question: $('q').value, final: $('fin').value, note: $('note').value}); }
function show() {
  const c = C[st.cur], g = get(c);
  $('img').src = `../img/${c.n}.png`;
  $('pg').querySelectorAll('.box').forEach(b => b.remove());
  for (const [cls, bs] of [['a', c.ans_boxes], ['c', c.cl_boxes], ['b', c.anc_boxes]]) for (const [x, y, w, h] of bs) {
    const d = document.createElement('div'); d.className = 'box ' + cls;
    Object.assign(d.style, {left: x * 100 + '%', top: y * 100 + '%', width: w * 100 + '%', height: h * 100 + '%'}); $('pg').appendChild(d); }
  $('meta').textContent = `${c.firm} · ${c.date} · p${c.page} · ${c.title} · 유형 ${c.type} · anchor: ${c.anchor}`;
  $('q').value = g.question; $('fin').value = g.final; $('note').value = g.note;
  $('ga').textContent = c.answer; $('ca').textContent = c.claude_answer || '(답 없음: 하나로 정해지지 않는다고 봄)';
  $('cs').textContent = c.claude_source ? '위치 ' + c.claude_source : ''; $('cr').textContent = '근거(Claude): ' + c.claude_reason;
  nav();
}
function verdict(v) { store(); const g = st.d[C[st.cur].id]; g.verdict = v;
  if (v === 'claude' && C[st.cur].claude_answer) { g.final = C[st.cur].claude_answer; }
  if (v === 'keep' && $('fin').value === C[st.cur].claude_answer) { g.final = C[st.cur].answer; }
  if (st.cur < C.length - 1) st.cur++; save(); show(); }
$('keep').onclick = () => verdict('keep'); $('claude').onclick = () => verdict('claude'); $('drop').onclick = () => verdict('drop');
$('prev').onclick = () => { store(); st.cur = Math.max(0, st.cur - 1); save(); show(); };
$('next').onclick = () => { store(); st.cur = Math.min(C.length - 1, st.cur + 1); save(); show(); };
$('export').onclick = () => { store(); save();
  const out = C.map(c => { const g = get(c); return {id: c.id, verdict: g.verdict, question: g.question, answer: g.final, old_answer: c.answer, claude_answer: c.claude_answer, note: g.note}; });
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'})); a.download = 'claude_review.json'; a.click(); };
show();
</script></body></html>
"""

if __name__ == '__main__':
    main()
