from src.processing.cleaner_preserve import clean_report


def run(text):
    return clean_report({'filename': 'sample.pdf', 'full_text': text})


def test_preserves_table_context_cells_and_provenance():
    text = '표 1. 계약 현황\n(단위: 억원)\n\n|기업|2026|\n|---|---|\n|A|3.2|\n\n자료: 기관\n\n다음 본문'
    result = run(text)
    table = result['blocks'][0]
    assert table['kind'] == 'table'
    assert '자료: 기관' in table['text'] and '(단위: 억원)' in table['text']
    assert '|A|3.2|' in table['text']
    assert table['metadata']['filename'] == 'sample.pdf'
    assert table['source_line_start'] == 1
    assert result['blocks'][-1]['text'] == '다음 본문'


def test_preserves_short_sentence_and_numeric_units():
    result = run('계약금액 6,271억원이며 684MW 규모다.\n것으로 보인다.\n\n2026\n3.2')
    assert '것으로 보인다.' in result['clean_text']
    assert '684MW' in result['clean_text'] and '2026' in result['clean_text']


def test_html_text_kept_and_in_cell_boundaries_preserved():
    result = run('|항목|값|\n|A<br>B|<b>3.2</b><br>4.0|')
    assert '|A<br>B|3.2<br>4.0|' in result['clean_text']
    assert 'table_structure_unverified' in result['blocks'][0]['warnings']


def test_compliance_in_prose_does_not_truncate():
    result = run('Order 1920 Compliance filing 진행 상황\n핵심 근거\n\n**COMPLIANCE NOTICE**\n법적 고지')
    assert '핵심 근거' in result['clean_text']
    assert '법적 고지' not in result['clean_text']
    assert result['removed'][0]['reason'] == 'legal_tail'


def test_missing_graph_values_not_invented():
    result = run('**최근 NAND 추이 및 전망**\n\nkpcs\n\n자료: 기관')
    assert result['blocks'][0]['kind'] == 'visual_context'
    assert '4,011' not in result['clean_text']


def test_table_with_inconsistent_columns_flagged_without_repair():
    result = run('|항목|Col2|\n|A|3.2|추가|')
    assert 'table_structure_unverified' in result['blocks'][0]['warnings']
    assert result['blocks'][0]['raw_text'] == '|항목|Col2|\n|A|3.2|추가|'
