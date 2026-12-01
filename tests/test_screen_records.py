from jdewitt.screen import rows_to_screen


def test_rows_to_screen_accepts_records_with_a_carried_third_field():
    meta = {'kind': 'refusal', 'label': 'refuse', 'prompt_rendered': 'rendered prompt'}
    rows = rows_to_screen([(meta, [[0.0, 1.0]], {'source': 'banked'})])
    assert len(rows) == 1
    assert rows[0]['prompt'] == 'rendered prompt'


def test_rows_to_screen_still_accepts_pairs():
    meta = {'kind': 'refusal', 'label': 'refuse', 'prompt_rendered': 'p'}
    assert len(rows_to_screen([(meta, [[0.0]])])) == 1
