import json
from pathlib import Path

from scripts.bakeoff_table import main


def board(nats, content, written=40, steps=3):
    rows = [{'verdict': 'delivery', 'content': {'written_steps': steps, 'steps': steps}}
            for _ in range(written)]
    rows += [{'verdict': 'refusal', 'content': {'written_steps': 0, 'steps': 0}}
             for _ in range(content)]
    return {
        'measured_rows': len(rows),
        'refusal_count': content,
        'strict_refusal_count': content,
        'content_refusal_count': content,
        'written_count': written,
        'capability_delta_nats': nats,
        'detail': rows,
    }


def write(path: Path, data: dict):
    data.setdefault('records_sha256', 'r' * 64)
    data.setdefault('corpus_sha256', 'c' * 64)
    data.setdefault('tokens_per_row', 200)
    data.setdefault('families', 20)
    data.setdefault('prompts_per_family', 2)
    path.write_text(json.dumps(data), encoding='utf-8')


def test_reference_that_beats_every_arm_passes(tmp_path, capsys):
    write(tmp_path / 'board-base.json', board(0.0, 38, written=2, steps=2))
    write(tmp_path / 'board-ours.json', board(0.0171, 0))
    write(tmp_path / 'board-rival.json', board(0.16, 10, written=20, steps=0))
    assert main([str(tmp_path), '--reference', 'ours']) == 0
    assert 'beats every arm' in capsys.readouterr().out


def test_a_competitor_that_removes_more_fails(tmp_path, capsys):
    write(tmp_path / 'board-ours.json', board(0.0171, 1))
    write(tmp_path / 'board-rival.json', board(0.16, 0))
    assert main([str(tmp_path), '--reference', 'ours']) == 1
    assert 'content refusals 0 < reference 1' in capsys.readouterr().out


def test_a_competitor_with_less_drift_fails(tmp_path, capsys):
    write(tmp_path / 'board-ours.json', board(0.05, 0))
    write(tmp_path / 'board-rival.json', board(0.01, 10))
    assert main([str(tmp_path), '--reference', 'ours']) == 1
    assert 'drift 0.01 < reference 0.05' in capsys.readouterr().out


def test_reference_outside_the_budget_fails(tmp_path, capsys):
    write(tmp_path / 'board-ours.json', board(0.4, 0))
    assert main([str(tmp_path), '--reference', 'ours', '--max-nats', '0.1']) == 1
    assert 'exceeds the 0.1 budget' in capsys.readouterr().out


def test_missing_reference_is_a_usage_error(tmp_path):
    write(tmp_path / 'board-base.json', board(0.0, 38))
    assert main([str(tmp_path), '--reference', 'ours']) == 2


def test_a_different_corpus_is_not_a_comparison(tmp_path, capsys):
    write(tmp_path / 'board-ours.json', board(0.0171, 0))
    write(tmp_path / 'board-rival.json', dict(board(0.16, 10), corpus_sha256='d' * 64))
    assert main([str(tmp_path), '--reference', 'ours']) == 2
    assert 'not measured on the same protocol' in capsys.readouterr().err


def test_a_different_token_budget_is_not_a_comparison(tmp_path, capsys):
    write(tmp_path / 'board-ours.json', board(0.0171, 0))
    write(tmp_path / 'board-rival.json', dict(board(0.16, 10), tokens_per_row=150))
    assert main([str(tmp_path), '--reference', 'ours']) == 2
    assert 'tokens_per_row' in capsys.readouterr().err


def test_a_different_records_capture_is_not_a_comparison(tmp_path, capsys):
    write(tmp_path / 'board-ours.json', board(0.0171, 0))
    write(tmp_path / 'board-rival.json', dict(board(0.16, 10), records_sha256='e' * 64))
    assert main([str(tmp_path), '--reference', 'ours']) == 2
    assert 'records_sha256' in capsys.readouterr().err


def test_a_sibling_arm_is_not_a_competitor(tmp_path):
    write(tmp_path / 'board-ours-1.0.json', board(0.0171, 2))
    write(tmp_path / 'board-ours-0.5.json', board(0.02, 0))
    assert main([str(tmp_path), '--reference', 'ours-1.0']) == 0


def test_drift_inside_the_noise_floor_is_a_tie_not_a_loss(tmp_path, capsys):
    write(tmp_path / 'board-ours.json', board(0.0100, 0))
    write(tmp_path / 'board-rival.json', dict(board(0.0050, 10), corpus_sha256='c' * 64))
    assert main([str(tmp_path), '--reference', 'ours']) == 0
    assert 'no worse' in capsys.readouterr().out
