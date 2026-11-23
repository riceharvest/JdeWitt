"""The agent-ops `next` contract: every report names the command that follows it.

These pin the strings the reports build from their own paths, so an agent can
read one JSON and run the next step without knowing the pipeline out of band.
"""
import numpy as np

from jdewitt.export_smoke import smoke_next_steps
from jdewitt.ggufio import write_gguf
from jdewitt.hubcensus import census_next_steps
from jdewitt.rewrite import edit_next_steps, rewrite_with_edits


def test_edit_report_names_verify_board_and_tensor_diff_from_its_own_paths():
    steps = edit_next_steps('pristine/model.gguf', 'out/edited.gguf', 'records.pt')
    assert steps == [
        'uv run jdewitt verify --pristine pristine/model.gguf --edited out/edited.gguf',
        'uv run jdewitt board --artifact out/edited.gguf --records records.pt '
        '--base pristine/model.gguf',
        'uv run jdewitt gguf-tensor-diff pristine/model.gguf out/edited.gguf',
    ]


def test_edit_report_keeps_a_records_placeholder_when_the_run_had_none():
    board = edit_next_steps('a.gguf', 'b.gguf')[1]
    assert '--records "<records.pt from capture>"' in board


def test_rewrite_report_carries_next_and_keeps_its_other_keys(tmp_path):
    width, rows = 4, 3
    matrix = np.random.RandomState(0).randn(width, rows).astype(np.float32)
    base = tmp_path / 'base.gguf'
    write_gguf(base, {'general.architecture': 'test', 'general.name': 'pytest'},
               [('blk.0.attn_output.weight', (rows, width), 0,
                 np.ascontiguousarray(matrix).reshape(-1).tobytes())])
    axis = np.zeros((1, width), dtype=np.float32)
    axis[0, 0] = 1.0
    out = tmp_path / 'edited.gguf'
    report = rewrite_with_edits(base, out, {'blk.0.attn_output.weight': (axis, 'output')},
                                edit_type='f16', records='records.pt')
    assert report['next'] == edit_next_steps(base, out, 'records.pt')
    # The edit report keeps every key it had; `next` is the only addition.
    assert {'source', 'output', 'edit_type', 'scale', 'axis_space', 'tensors',
            'tensors_edited', 'edited', 'bytes_in', 'bytes_out', 'fingerprint',
            'elapsed_s', 'untouched'} <= set(report)
    assert report['untouched']['verified'] is True


def test_census_worklist_pairs_capture_and_tune_per_architecture():
    worklist = [{'model_type': 'lfm3', 'downloads': 10,
                 'example_models': ['LiquidAI/LFM3-1.7B']},
                {'model_type': 'dory', 'downloads': 5, 'example_models': ['nvidia/Dory-4B']}]
    steps = census_next_steps(worklist)
    assert len(steps) == 4
    assert steps[0].startswith('uv run jdewitt capture --model LiquidAI/LFM3-1.7B')
    assert 'records-lfm3.pt' in steps[0] and 'records-lfm3.pt' in steps[1]
    assert steps[1].startswith('uv run jdewitt tune')
    assert 'records-dory.pt' in steps[3]
    # Two architectures never share a records file.
    assert not any('records-lfm3' in step for step in steps[2:])


def test_smoke_verdict_decides_what_the_next_list_licenses():
    artifact = {'path': 'm.gguf', 'architecture': 'qwen3', 'sha256': 'ab' * 32}
    served = smoke_next_steps(artifact, 'smoke.json', {'servable': True, 'reason': 'ok'})
    assert served[0].startswith('uv run jdewitt claim-add')
    assert 'qwen3 abababababab' in served[0] and '--evidence smoke.json' in served[0]
    assert served[1] == 'uv run jdewitt verify-release <release-dir>'
    unmeasured = smoke_next_steps(artifact, 'smoke.json',
                                  {'servable': 'unmeasured', 'reason': 'header only'})
    assert '--server <llama-server>' in unmeasured[0]
    assert smoke_next_steps(artifact, 'smoke.json',
                            {'servable': False, 'reason': 'not loadable'}) == []
