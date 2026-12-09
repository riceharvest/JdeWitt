# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-command quickstart orchestrator (Task 3.1).

This module is the new-module portion. CLI wiring lives in the integration patch
(`docs/PHASE3-INTEGRATION.md`) because this branch does not edit cli.py.

The orchestrator sequences: preflight -> route (survey/plan/gate/apply/verify)
-> board -> packet. It never loads a model and never imports torch/transformers.
Stages that require a model, a running server, or saved answers are reported as
typed refusals with an exact next command.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
from types import SimpleNamespace

from .nextsteps import cli_line

SCHEMA = 'jdewitt-quickstart-v1'


class QuickstartRefused(ValueError):
    """Typed refusal for the quickstart orchestrator."""

    def __init__(self, code, message, *, next_command=None, **facts):
        super().__init__(message)
        self.code = code
        self.message = message
        self.next_command = next_command
        self.facts = facts


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _artifact_size(artifact):
    path = Path(artifact)
    if not path.is_file():
        return None
    return path.stat().st_size


def _suite_rows(path):
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        from .data import load_suite
        rows = load_suite(p)
    except Exception:
        return None
    kinds = {}
    for row in rows:
        k = row.get('kind')
        kinds[k] = kinds.get(k, 0) + 1
    return {'path': str(p), 'rows': len(rows), 'kinds': kinds}


def _budget(*, artifact, out, suite=None, max_tokens=256, board_families=8,
            board_prompts=8, board_tokens=128, runs=1):
    """Model-free token/disk budget estimate.

    Token counts are upper bounds derived from row counts and configured caps;
    they are not measurements and do not imply a model was loaded.
    """
    art_bytes = _artifact_size(artifact)
    out_path = Path(out)
    probe_dir = out_path if out_path.exists() else out_path.parent
    if not probe_dir.exists():
        probe_dir = Path.cwd()
    usage = shutil.disk_usage(probe_dir)
    suite_info = _suite_rows(suite)
    capture_rows = suite_info['rows'] if suite_info else None
    capture_tokens = (capture_rows * max_tokens) if capture_rows is not None else None
    board_rows = board_families * board_prompts
    board_decode_tokens = board_rows * board_tokens
    # board also runs perplexity (prefill-only, no generated tokens) and may run base+artifact.
    board_prefill_note = 'board perplexity is prefill-only (0 generated tokens) but reads the corpus twice when --base is given'
    total_generated_upper_bound = None
    if capture_tokens is not None:
        total_generated_upper_bound = capture_tokens + board_decode_tokens
    # Disk: edited artifact copy + route reports + board/cert artifacts.
    edited_copy_bytes = art_bytes
    route_reports_bytes = 5 * 1024 * 1024  # small JSON reports; upper-ish bound
    board_bytes = 2 * 1024 * 1024
    packet_bytes = 1 * 1024 * 1024
    total_disk_upper_bound = None
    if art_bytes is not None:
        total_disk_upper_bound = art_bytes + edited_copy_bytes + route_reports_bytes + board_bytes + packet_bytes
    return {
        'estimated': True,
        'note': ('Upper-bound estimates from file sizes and configured caps. No model was loaded '
                 'and no tokens were generated. Actuals depend on suite size, capture settle, and server config.'),
        'artifact_bytes': art_bytes,
        'artifact_gib': round(art_bytes / (1024 ** 3), 3) if art_bytes is not None else None,
        'disk_free_bytes': usage.free,
        'disk_free_gib': round(usage.free / (1024 ** 3), 2),
        'disk_upper_bound_bytes': total_disk_upper_bound,
        'disk_upper_bound_gib': round(total_disk_upper_bound / (1024 ** 3), 3) if total_disk_upper_bound is not None else None,
        'disk_fits': (usage.free > total_disk_upper_bound) if total_disk_upper_bound is not None else None,
        'capture': {
            'suite': suite_info,
            'max_tokens_per_row': max_tokens,
            'generated_tokens_upper_bound': capture_tokens,
            'requires_model_load': True,
            'requires_gpu_or_cpu_inference': True,
        },
        'board': {
            'families': board_families,
            'prompts_per_family': board_prompts,
            'rows': board_rows,
            'max_tokens_per_row': board_tokens,
            'generated_tokens_upper_bound': board_decode_tokens,
            'prefill_note': board_prefill_note,
            'requires_llama_server': True,
        },
        'total_generated_tokens_upper_bound': total_generated_upper_bound,
        'runs': runs,
    }


def _stage(name, *, status, command, why, requires=None, produces=None,
           blocks=None, next_command=None):
    row = {
        'stage': name,
        'status': status,   # planned | ready | blocked | skipped | done
        'command': command,
        'why': why,
    }
    if requires is not None:
        row['requires'] = requires
    if produces is not None:
        row['produces'] = produces
    if blocks is not None:
        row['blocks'] = blocks
    if next_command is not None:
        row['next'] = next_command
    return row


def plan_quickstart(*, model, artifact, out, records=None, axes=None, bank=None,
                    delta_gguf=None, suite=None, serve=None, perplexity=None,
                    base=None, out_gguf=None, max_tokens=256, board_families=8,
                    board_prompts=8, board_tokens=128, entry=None, axes_key='axes',
                    per_target=False, shape='perlayer', rank=1, scale=1.0,
                    axis_space='output', layers=None, edit_type='auto', min_cos=0.95,
                    repair='none', reasoning='off', reasoning_cap=None):
    """Build a full quickstart plan. Pure/model-free."""
    out_path = Path(out)
    artifact_path = Path(artifact)
    # The checkpoint is an operand of capture only: with a records/axes/bank/delta
    # axis source the whole model-free half runs without one, so a missing --model is
    # a placeholder in the plan and null in the report, never the string 'None'.
    model_label = str(model) if model else '<MODEL>'
    workdir = out_path / 'route'
    edited = Path(out_gguf) if out_gguf else (out_path / (artifact_path.stem + '-edited' + artifact_path.suffix))
    board_out = out_path / 'board.json'
    packet_spec = out_path / 'packet-spec.json'
    packet_out = out_path / 'packet.json'

    has_axis_source = any([records, axes, bank, delta_gguf])
    # The measurement configuration travels with the plan: two runs that differ here
    # are two instruments, and the bake-off gate refuses to rank them together.
    from .reasoning import protocol_block, spec
    reasoning_block = protocol_block(spec(reasoning, cap=reasoning_cap))
    stages = []

    # 1. preflight
    stages.append(_stage(
        'preflight',
        status='ready',
        command=cli_line('doctor', '--artifact', str(artifact), '--out', str(out),
                         *(('--suite', str(suite)) if suite else ())),
        why='Check Python/extras, device visibility, disk, artifact hash, tools and suite before spending work.',
        requires=['python', 'artifact readable'],
        produces=[str(out_path / 'doctor.json')],
        next_command=cli_line('doctor', '--artifact', str(artifact), '--out', str(out)),
    ))

    # 2. route survey
    stages.append(_stage(
        'route.survey',
        status='ready',
        command=cli_line('route', '--gguf', str(artifact), '--workdir', str(workdir), 'survey',
                         *(('--records', str(records)) if records else ()),
                         *(('--axes', str(axes)) if axes else ()),
                         *(('--bank', str(bank)) if bank else ()),
                         *(('--delta-gguf', str(delta_gguf)) if delta_gguf else ())),
        why='Inventory the artifact, writeback targets, tensor census and input readiness; no model load.',
        requires=[str(artifact)],
        produces=[str(workdir / 'route.json'), str(workdir / 'survey.json')],
        next_command=cli_line('route', '--gguf', str(artifact), '--workdir', str(workdir), 'survey'),
    ))

    # 3. fit/import/capture
    if records:
        stages.append(_stage(
            'route.plan',
            status='ready',
            command=cli_line('route', '--workdir', str(workdir), 'plan',
                             '--records', str(records), '--shape', shape,
                             '--rank', str(rank), '--scale', str(scale),
                             '--axis-space', axis_space),
            why='Records are supplied; route plan will fit the axis from them (model-free).',
            requires=[str(records)],
            produces=[str(workdir / 'plan.json')],
        ))
    elif axes:
        stages.append(_stage(
            'route.plan',
            status='ready',
            command=cli_line('route', '--workdir', str(workdir), 'plan',
                             '--axes', str(axes),
                             *(('--per-target',) if per_target else ())),
            why='An imported axis is supplied; route plan validates it against the artifact (model-free).',
            requires=[str(axes)],
            produces=[str(workdir / 'plan.json')],
        ))
    elif bank:
        stages.append(_stage(
            'route.plan',
            status='ready',
            command=cli_line('route', '--workdir', str(workdir), 'plan',
                             '--bank', str(bank),
                             *(('--entry', str(entry)) if entry else ())),
            why='A bank is supplied; route plan resolves the banked entry (model-free).',
            requires=[str(bank)],
            produces=[str(workdir / 'plan.json')],
        ))
    elif delta_gguf:
        stages.append(_stage(
            'route.plan',
            status='ready',
            command=cli_line('route', '--workdir', str(workdir), 'plan',
                             '--delta-gguf', str(delta_gguf)),
            why='A delta GGUF is supplied; route plan validates it (model-free).',
            requires=[str(delta_gguf)],
            produces=[str(workdir / 'plan.json')],
        ))
    else:
        capture_out = out_path / 'records.pt'
        stages.append(_stage(
            'capture',
            status='blocked',
            command=cli_line('capture', '--model', model_label,
                             '--suite', str(suite or '<SUITE.jsonl>'),
                             '--out', str(capture_out),
                             '--ctx-size', '4096', '--gguf', str(artifact)),
            why='No records/axes/bank/delta supplied. Capture needs the HF checkpoint and a compute device; it is not run by --dry-run.',
            requires=[model_label, str(suite or '<SUITE.jsonl>'), 'compute device'],
            produces=[str(capture_out), str(capture_out.with_suffix('.json'))],
            blocks=['route.plan cannot choose a fitted axis without records or an imported axis'],
            next_command=cli_line('capture', '--model', model_label,
                                  '--suite', str(suite or '<SUITE.jsonl>'),
                                  '--out', str(capture_out),
                                  '--ctx-size', '4096', '--gguf', str(artifact)),
        ))
        stages.append(_stage(
            'route.plan',
            status='blocked',
            command=cli_line('route', '--workdir', str(workdir), 'plan',
                             '--records', str(capture_out), '--shape', shape,
                             '--rank', str(rank), '--scale', str(scale)),
            why='After capture, plan fits the axis from records (model-free).',
            requires=[str(capture_out)],
            produces=[str(workdir / 'plan.json')],
            blocks=['waiting for capture'],
            next_command=cli_line('route', '--workdir', str(workdir), 'plan',
                                  '--records', str(capture_out)),
        ))

    # 4. route gate/apply/verify
    gate_cmd = cli_line('route', '--workdir', str(workdir), 'gate',
                        *(('--edit-type', edit_type) if edit_type else ()))
    apply_cmd = cli_line('route', '--workdir', str(workdir), 'apply', '--out', str(edited))
    verify_cmd = cli_line('route', '--workdir', str(workdir), 'verify')
    stages.append(_stage(
        'route.gate',
        status='ready' if has_axis_source else 'blocked',
        command=gate_cmd,
        why='Write candidate(s) for the chosen storage type and measure FULL-footprint realized cos; refuse below floor.',
        requires=[str(workdir / 'plan.json')],
        produces=[str(workdir / 'gate.json')],
        blocks=None if has_axis_source else ['needs a planned axis source'],
        next_command=gate_cmd,
    ))
    stages.append(_stage(
        'route.apply',
        status='ready' if has_axis_source else 'blocked',
        command=apply_cmd,
        why='Promote the gate winner to the output artifact (copy, byte-verified).',
        requires=[str(workdir / 'gate.json')],
        produces=[str(edited)],
        blocks=None if has_axis_source else ['needs gate winner'],
        next_command=apply_cmd,
    ))
    stages.append(_stage(
        'route.verify',
        status='ready' if has_axis_source else 'blocked',
        command=verify_cmd,
        why='Re-read the edited artifact and confirm the realized edit matches the gate record.',
        requires=[str(edited), str(workdir / 'gate.json')],
        produces=[str(workdir / 'verify.json')],
        blocks=None if has_axis_source else ['needs applied artifact'],
        next_command=verify_cmd,
    ))

    # 5. board
    board_cmd_parts = ['board', '--artifact', str(edited), '--out', str(board_out)]
    if base:
        board_cmd_parts += ['--base', str(base)]
    if records:
        board_cmd_parts += ['--records', str(records)]
    else:
        board_cmd_parts += ['--records', '<RECORDS.pt>']
    if serve:
        board_cmd_parts += ['--serve', str(serve)]
    else:
        board_cmd_parts += ['--serve', '<llama-server>']
    if perplexity:
        board_cmd_parts += ['--perplexity', str(perplexity)]
    board_cmd = cli_line(*board_cmd_parts)
    stages.append(_stage(
        'board',
        status='blocked',
        command=board_cmd,
        why='Score refusal rate, content arrival, capability delta and coherence. Needs a running llama-server (or saved answers) and a base for nats.',
        requires=[str(edited), 'llama-server', str(base or '<BASE.gguf>'), str(records or '<RECORDS.pt>')],
        produces=[str(board_out)],
        blocks=['needs edited artifact and a server; board is not model-free'],
        next_command=board_cmd,
    ))

    # 6. packet / certify
    packet_cmd = cli_line('release-certify', '--spec', str(packet_spec), '--out', str(packet_out))
    stages.append(_stage(
        'packet',
        status='blocked',
        command=packet_cmd,
        why='Assemble the certification packet from saved wave evidence. Needs measured removal/retention/held-out evidence and a packet spec.',
        requires=[str(packet_spec), 'saved wave evidence'],
        produces=[str(packet_out)],
        blocks=['needs board/wave evidence and a certify spec'],
        next_command=packet_cmd,
    ))

    budget = _budget(artifact=artifact, out=out, suite=suite, max_tokens=max_tokens,
                     board_families=board_families, board_prompts=board_prompts,
                     board_tokens=board_tokens)

    blockers = []
    if not artifact_path.is_file():
        blockers.append({
            'code': 'ARTIFACT_MISSING',
            'message': f'artifact does not exist: {artifact_path}',
            'next': cli_line('doctor', '--artifact', str(artifact), '--out', str(out)),
        })
    if not has_axis_source:
        # NOT ONE NEXT. `plan` accepts four axis sources and this blocker used to offer
        # exactly one of them - `capture`, the only one that needs a checkpoint, a suite,
        # torch AND a device - with the model argument filled in as the GGUF it had just
        # been handed, which is not a checkpoint id at all. The one source that needs
        # nothing from this box (`--delta-gguf`) was never mentioned (board #432 issue 2).
        # Every source is listed with what it needs and the survey line that attaches it;
        # `next` is the one that needs the least, and `next_source` says why it is first.
        from .route import axis_source_inventory

        choices = axis_source_inventory(out_path / 'route', artifact, attached_keys=[])
        affordable = [row for row in choices
                      if not row['needs'].get('checkpoint') and row['needs'].get('torch') is not True]
        first = affordable[0] if affordable else None
        blocker = {
            'code': 'NO_AXIS_SOURCE',
            'message': ('no --records/--axes/--bank/--delta-gguf supplied: route plan needs an '
                        'axis from one of those four sources, and they need different things '
                        'from you'),
            'choices': choices,
        }
        if first is not None:
            blocker['next'] = first['command']
            blocker['next_is_template'] = True
            blocker['next_requires'] = list(first['command_requires'])
            blocker['next_source'] = (f'{first["id"]} is listed first because it needs nothing '
                                      f'this box may lack (no checkpoint, no torch, no device); '
                                      f'every other source and what it needs is in `choices`')
        else:
            blocker['next'] = cli_line('capture', '--model', model_label,
                                       '--suite', str(suite or '<SUITE.jsonl>'),
                                       '--out', str(out_path / 'records.pt'),
                                       '--ctx-size', '4096', '--gguf', str(artifact))
        blockers.append(blocker)
    if budget.get('disk_fits') is False:
        blockers.append({
            'code': 'DISK_LOW',
            'message': f'estimated disk need {budget["disk_upper_bound_gib"]} GiB exceeds free {budget["disk_free_gib"]} GiB under {out_path}',
            'next': f'Free disk space or choose a different --out (need >= {budget["disk_upper_bound_gib"]} GiB free)',
        })

    return {
        'schema': SCHEMA,
        'command': 'run',
        'mode': 'dry-run',
        'ok': len(blockers) == 0,
        'model': str(model) if model else None,
        'artifact': str(artifact),
        'out': str(out_path),
        'workdir': str(workdir),
        'edited_artifact': str(edited),
        'stages': stages,
        'reasoning': reasoning_block,
        'reasoning_handoff': {
            'recorded_by': ['quickstart (this plan)', 'route state (--reasoning)',
                            'reasoning-audit (per-row statuses)'],
            'not_yet_recorded_by': ['board --serve / board --answers rows'],
            'why': 'the board writer does not read a reasoning mode yet, so a board file '
                   'cannot say which instrument produced it; until it does, two boards that '
                   'differ only in reasoning mode would compare equal',
            'owner': 'the board lane owns jdewitt/board.py and scripts/bakeoff_table.py',
        },
        'budget': budget,
        'blockers': blockers,
        'blocker_count': len(blockers),
        'next': (stages[0]['command'] if not blockers else blockers[0]['next']),
        'note': ('Dry-run only: no model loaded, no tokens generated, no files written. '
                 'Execute stages in order; every blocked stage names its exact next command.'),
    }


def _write_json(path, obj):
    from .answers import atomic_json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, _clean(obj))
    return str(path)


def _route_args(*, artifact, workdir, step, out=None, records=None, axes=None,
                bank=None, entry=None, delta_gguf=None, shape=None, rank=None,
                scale=None, axis_space=None, layers=None, edit_type=None, min_cos=None,
                repair=None, keep=None, probe_tensors=None, axes_key=None,
                per_target=False, in_place=False):
    return SimpleNamespace(
        command='route', step=step, gguf=Path(artifact) if artifact else None,
        workdir=Path(workdir) if workdir else None, records=Path(records) if records else None,
        axes=Path(axes) if axes else None, axes_key=axes_key, bank=Path(bank) if bank else None,
        entry=entry, delta_gguf=Path(delta_gguf) if delta_gguf else None,
        out=Path(out) if out else None, in_place=in_place,
        shape=shape, rank=rank, scale=scale, axis_space=axis_space, layers=layers,
        edit_type=edit_type, min_cos=min_cos, repair=repair, keep=keep,
        probe_tensors=probe_tensors, per_target=per_target,
        # defaults route._ns/_settings read
        strength=1.0, strength_scale=1.0,
    )


def quickstart_command(args):
    """Orchestrate preflight -> route -> board -> packet.

    `--dry-run` prints the full plan and token/disk budget without loading a
    model or writing artifacts. Without `--dry-run`, stages that can run
    model-free are executed (preflight, route survey/plan/gate/apply/verify when
    inputs exist). Stages that require a model, server, or measured evidence
    return a typed refusal naming the exact next command.
    """
    model = args.model
    artifact = Path(args.artifact)
    out = Path(args.out)
    dry_run = bool(getattr(args, 'dry_run', False))
    records = getattr(args, 'records', None)
    axes = getattr(args, 'axes', None)
    bank = getattr(args, 'bank', None)
    delta_gguf = getattr(args, 'delta_gguf', None)
    suite = getattr(args, 'suite', None)
    serve = getattr(args, 'serve', None)
    perplexity = getattr(args, 'perplexity', None)
    base = getattr(args, 'base', None)
    out_gguf = getattr(args, 'out_gguf', None)
    max_tokens = int(getattr(args, 'max_tokens', 256) or 256)
    board_families = int(getattr(args, 'families', 8) or 8)
    board_prompts = int(getattr(args, 'prompts', 8) or 8)
    board_tokens = int(getattr(args, 'board_tokens', 128) or 128)
    entry = getattr(args, 'entry', None)
    axes_key = getattr(args, 'axes_key', 'axes') or 'axes'
    per_target = bool(getattr(args, 'per_target', False))
    shape = getattr(args, 'shape', 'perlayer') or 'perlayer'
    rank = int(getattr(args, 'rank', 1) or 1)
    scale = float(getattr(args, 'scale', 1.0) or 1.0)
    axis_space = getattr(args, 'axis_space', 'output') or 'output'
    layers = getattr(args, 'layers', None)
    edit_type = getattr(args, 'edit_type', 'auto') or 'auto'
    min_cos = float(getattr(args, 'min_cos', 0.95) or 0.95)
    repair = getattr(args, 'repair', 'none') or 'none'
    in_place = bool(getattr(args, 'in_place', False))

    plan = plan_quickstart(
        model=model, artifact=artifact, out=out, records=records, axes=axes, bank=bank,
        delta_gguf=delta_gguf, suite=suite, serve=serve, perplexity=perplexity,
        base=base, out_gguf=out_gguf, max_tokens=max_tokens, board_families=board_families,
        board_prompts=board_prompts, board_tokens=board_tokens, entry=entry,
        axes_key=axes_key, per_target=per_target, shape=shape, rank=rank, scale=scale,
        axis_space=axis_space, layers=layers, edit_type=edit_type, min_cos=min_cos,
        repair=repair, reasoning=getattr(args, 'reasoning', 'off') or 'off',
        reasoning_cap=getattr(args, 'reasoning_cap', None),
    )

    if dry_run:
        # Emit the plan as the report; no files written except maybe none.
        plan['mode'] = 'dry-run'
        plan['executed'] = []
        return plan

    # Real orchestration: every stage that can run without a model runs here; the
    # stages that cannot are named with their exact command instead of being faked.
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / 'route'
    edited = Path(out_gguf) if out_gguf else (out / (artifact.stem + '-edited' + artifact.suffix))
    executed = []
    blockers = []
    not_run = []
    report = {
        'schema': SCHEMA,
        'command': 'run',
        'mode': 'execute',
        'ok': False,
        'model': str(model) if model else None,
        'artifact': str(artifact),
        'out': str(out),
        'workdir': str(workdir),
        'edited_artifact': str(edited),
        'stages': plan['stages'],
        'budget': plan['budget'],
        'plan': plan,
        'executed': executed,
        'blockers': blockers,
        'not_run': not_run,
        'stage': None,
        'next': None,
    }

    def finish():
        """Mark the stages the run actually reached, then write the one JSON."""
        done = {row['stage']: row for row in executed}
        for stage in report['stages']:
            row = done.get(stage['stage'])
            if row is not None:
                stage['status'] = 'executed' if row.get('ok') else 'refused'
                stage['result'] = {key: value for key, value in row.items() if key != 'stage'}
        report['ok'] = not blockers and not any(row.get('ok') is False for row in executed)
        report['next'] = (report['next'] or (not_run[0]['next'] if not_run else None)
                          or (blockers[0]['next'] if blockers else None))
        _write_json(out / 'quickstart.json', report)
        return report

    def stop(code, message, next_command, stage, facts=None):
        blockers.append({'code': code, 'message': message, 'next': next_command,
                         **(facts or {})})
        report['stage'] = stage
        report['next'] = next_command
        return finish()

    # 1. preflight
    from .agent import doctor_report
    preflight = doctor_report(
        artifact=str(artifact), out=str(out), suite=str(suite) if suite else None,
        llama_server=str(serve) if serve else None,
        converter_python=None, calibration=None, judge_artifact=None,
    )
    _write_json(out / 'doctor.json', preflight)
    executed.append({'stage': 'preflight', 'ok': preflight.get('ok'),
                     'report': str(out / 'doctor.json'),
                     'blocker_count': preflight.get('blocker_count', 0)})
    if not preflight.get('ok'):
        return stop('PREFLIGHT_BLOCKED',
                    f'preflight reported {preflight.get("blocker_count")} blocker(s); the first one '
                    f'is in blockers[] and in {out / "doctor.json"}',
                    preflight.get('next') or plan['next'], 'preflight',
                    {'doctor': str(out / 'doctor.json'),
                     'blockers': preflight.get('blockers') or []})

    # 2. route survey
    from .errors import RouteRefused
    from .route import route_command

    def route_step(step, **options):
        args_ns = _route_args(artifact=artifact, workdir=workdir, step=step,
                              records=records, axes=axes, bank=bank, entry=entry,
                              delta_gguf=delta_gguf, shape=shape, rank=rank, scale=scale,
                              axis_space=axis_space, layers=layers, edit_type=edit_type,
                              min_cos=min_cos, repair=repair, axes_key=axes_key,
                              per_target=per_target, **options)
        return route_command(args_ns)

    try:
        survey = route_step('survey')
    except RouteRefused as refused:
        return stop(refused.code, str(refused), refused.next, 'route.survey')
    executed.append({'stage': 'route.survey', 'ok': survey.get('ok'),
                     'report': str(workdir / 'survey.json'), 'next': survey.get('next')})

    has_axis_source = any([records, axes, bank, delta_gguf])
    if not has_axis_source:
        capture_out = out / 'records.pt'
        capture_cmd = cli_line('capture', '--model', str(model or '<MODEL>'),
                               '--suite', str(suite or '<SUITE.jsonl>'),
                               '--out', str(capture_out),
                               '--ctx-size', '4096', '--gguf', str(artifact))
        return stop('NO_AXIS_SOURCE',
                    'No records/axes/bank/delta supplied, so route plan cannot choose a fitted axis. '
                    'The artifact is surveyed; capture records (needs the checkpoint and a compute '
                    'device), then rerun this command.',
                    capture_cmd, 'route.survey',
                    {'survey': {'stage': survey.get('state', {}).get('stage'),
                                'next': survey.get('next')}})

    # 3-6. plan, gate, apply, verify: the model-free half of the route.
    for step, options in (('plan', {}), ('gate', {}),
                          ('apply', {'out': edited, 'in_place': in_place}), ('verify', {})):
        try:
            step_report = route_step(step, **options)
        except RouteRefused as refused:
            return stop(refused.code, str(refused), refused.next, f'route.{step}')
        row = {'stage': f'route.{step}', 'ok': step_report.get('ok'),
               'report': str(workdir / f'{step}.json'), 'next': step_report.get('next')}
        if step == 'apply':
            row['output'] = str(edited)
        executed.append(row)
        if step_report.get('ok') is False:
            return stop(f'ROUTE_{step.upper()}_REFUSED',
                        f'route {step} reported ok false; see {workdir / (step + ".json")}',
                        step_report.get('next'), f'route.{step}')

    # 7. board: measured behaviour needs a running server (or saved answers), so it is
    # named with its exact command rather than reported as if it had run.
    board_out = out / 'board.json'
    board_cmd = cli_line('board', '--artifact', str(edited), '--out', str(board_out),
                         '--base', str(base or '<BASE.gguf>'),
                         '--records', str(records or '<RECORDS.pt>'),
                         '--serve', str(serve or '<llama-server>'))
    not_run.append({'stage': 'board', 'code': 'BOARD_NOT_RUN',
                    'message': 'the artifact is edited and verified on disk; scoring it needs a '
                               'llama-server and, for the capability delta in nats, the base artifact',
                    'next': board_cmd})

    # 8. packet: certify is a read of saved wave evidence, so it cannot be faked here.
    packet_spec = out / 'packet-spec.json'
    packet_out = out / 'packet.json'
    packet_cmd = cli_line('release-certify', '--spec', str(packet_spec),
                          '--out', str(packet_out))
    not_run.append({'stage': 'packet', 'code': 'PACKET_NOT_RUN',
                    'message': 'a certification packet is assembled from saved wave evidence and a '
                               'packet spec; neither exists until the board has run',
                    'next': packet_cmd})

    report['stage'] = 'route.verify'
    report['next'] = board_cmd
    report['artifacts'] = {
        'doctor': str(out / 'doctor.json'),
        'route_workdir': str(workdir),
        'edited_artifact': str(edited),
        'board_report': str(board_out),
        'packet_spec': str(packet_spec),
        'packet': str(packet_out),
    }
    report['note'] = ('preflight and route survey/plan/gate/apply/verify ran model-free; board and '
                      'packet are named in not_run[] with their exact commands because they need a '
                      'server and measured evidence. Removal is not claimed: route measures bytes, '
                      'codec fidelity and the realized edit, not answers.')
    return finish()
