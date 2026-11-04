"""Experimental, conservative cleaner for already parsed text.

No model calls, filesystem writes, inferred page numbers or reconstructed cells.
Raw blocks and source line spans are retained for auditing. Not the ingest default.
"""
from dataclasses import asdict, dataclass, field
import html
import re

STRATEGY_NAME = 'preserve_evidence_v1'
TAG = re.compile(r'</?[A-Za-z][^>]*>')
BR = re.compile(r'<br\s*/?>', re.I)
CAPTION = re.compile(r'^(?:(?:표|그림|도표|Figure|Fig\.?|Table|Chart)\s*\d+|.*(?:추이 및 전망|추이|배치도)\s*$)', re.I)
NOTE = re.compile(r'^(?:자료|출처|Source|주|Note|주석)\s*[:：]|^\(?단위\s*[:：]', re.I)
LEGAL = re.compile(r'^(?:본 (?:조사자료|보고서는|자료는 고객)|당사는.*(?:보유|제공)|작성자는 본 조사분석자료)')
LEGAL_HEADING = re.compile(r'^(?:compliance\s+notice|analyst certification|important disclosures)\s*$', re.I)
PAGE = re.compile(r'^(?:Page\s+\d+(?:\s+of\s+\d+)?|-\s*\d+\s*-)$', re.I)


def plain(line):
    return re.sub(r'^[#\s]+', '', line).replace('**', '').strip()


def normalize(text, table=False):
    # Keep in-cell line breaks as <br>; do not collapse them into adjacent cells.
    text = BR.sub('__CELL_BREAK__' if table else '\n', text)
    text = TAG.sub('', text)
    text = html.unescape(text).replace('__CELL_BREAK__', '<br>')
    return text.strip()


@dataclass
class Block:
    kind: str
    raw_text: str
    text: str
    source_line_start: int
    source_line_end: int
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def clean_report(report: dict) -> dict:
    lines = report.get('full_text', '').splitlines()
    meta = {k: report[k] for k in ('filename', 'source_firm', 'report_date', 'title', 'sector') if k in report}
    blocks, removed = [], []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        start = i
        s = plain(lines[i])
        # Only a standalone legal heading triggers removal through end of report.
        # This is explicit in the audit output; no loose "Compliance" substring rule.
        if LEGAL_HEADING.fullmatch(s):
            removed.append({'reason': 'legal_tail', 'start': i+1, 'end': len(lines), 'raw_text': '\n'.join(lines[i:])})
            break
        if PAGE.fullmatch(s) or LEGAL.match(s):
            reason = 'explicit_page_marker' if PAGE.fullmatch(s) else 'legal_paragraph'
            i += 1
            if reason == 'legal_paragraph':
                while i < len(lines) and lines[i].strip():
                    i += 1
            removed.append({'reason': reason, 'start': start+1, 'end': i, 'raw_text': '\n'.join(lines[start:i])})
            continue
        # Attach only adjacent explicit captions/notes, never arbitrary prose.
        j = i
        while j < len(lines) and (not lines[j].strip() or CAPTION.match(plain(lines[j])) or NOTE.match(plain(lines[j]))):
            j += 1
        is_table = lines[i].count('|') >= 2 or (j < len(lines) and lines[j].count('|') >= 2)
        warnings = []
        if is_table:
            i = i if lines[i].count('|') >= 2 else j
            while i < len(lines) and (not lines[i].strip() or lines[i].count('|') >= 2):
                i += 1
            # Nearby notes belong to this table only as an unverified adjacency association.
            while i < len(lines) and NOTE.match(plain(lines[i])):
                i += 1
                while i < len(lines) and not lines[i].strip():
                    i += 1
            kind = 'table'
            raw = '\n'.join(lines[start:i]).strip()
            rows = [l for l in raw.splitlines() if l.count('|') >= 2]
            widths = {l.count('|') for l in rows}
            if len(widths) > 1 or re.search(r'\bCol\d+\b|<br\s*/?>', raw, re.I):
                warnings.append('table_structure_unverified')
            warnings.append('caption_note_association_by_adjacency_only')
        else:
            kind = 'visual_context' if CAPTION.match(s) else 'source_note' if NOTE.match(s) else 'prose'
            i += 1
            if kind == 'prose':
                while i < len(lines) and lines[i].strip() and lines[i].count('|') < 2:
                    nxt = plain(lines[i])
                    if CAPTION.match(nxt) or NOTE.match(nxt) or LEGAL_HEADING.fullmatch(nxt) or LEGAL.match(nxt) or PAGE.fullmatch(nxt):
                        break
                    i += 1
            raw = '\n'.join(lines[start:i]).strip()
            if kind == 'visual_context':
                warnings.append('caption_only_no_graph_reconstruction')
        blocks.append(Block(kind, raw, normalize(raw, table=is_table), start+1, i, dict(meta), warnings))
    return {'strategy': STRATEGY_NAME, **meta,
            'clean_text': '\n\n'.join(b.text for b in blocks),
            'blocks': [asdict(b) for b in blocks], 'removed': removed,
            'limitations': ['No page mapping in input cache.', 'Table cells are not repaired or numerically validated.',
                            'Missing graph values cannot be recovered.', 'Conservative rules may retain noise.']}
