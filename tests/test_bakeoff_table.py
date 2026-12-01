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
