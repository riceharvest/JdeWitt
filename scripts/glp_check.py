#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check script for GLP as a selectable method (no model, no GPU, no download).

Prints ONE JSON document and exits non-zero if any MEASURED check fails:

    {"schema": "jdewitt-glp-check-v1", "ok": true, "checks": [...],
     "failures": [...], "unmeasured": [...], "note": ...}

Every number `docs/GLP.md` quotes is produced here, from a command in this tree:

 1. ``catalogue`` — the row is in `jdewitt methods` with a status that is true of what ships
    (``runtime``), the verb entrypoint, the three-part limitation, ``RUNTIME_METHODS``, and the
    published output schema. Importing the catalogue wakes no torch.
 2. ``guard_projective_on_additive`` — a synthesised ``glp.*`` container (the artifact's own
    key set, built here because the published artifact is gated) handed to the additive axis
    reader is refused with ``GLP_MODE_MISMATCH``, naming the mode and the hook point instead of
    subtracting a vector.
 3. ``guard_additive_on_projective`` / ``guard_foreign_hook_point`` / ``guard_spec_version`` /
    ``guard_layer_ids`` / ``guard_non_unit`` — the same guard in the other direction plus the
    four other container refusals.
 4. ``operator`` — ``h - alpha (h.d) d`` scales the along-``d`` component by ``1 - alpha``,
    leaves the orthogonal complement untouched, is idempotent at alpha 1, and is NOT the
    additive shift (both computed here).
 5. ``apply`` — the container resolves into the arm `serve-hf` already runs
    (``unconditional_ablate``) with per-layer directions and alpha, and the torch mirror
    ``serve_hf.ablate_wide`` agrees with the numpy reference to 1e-6 when torch is usable (else
    the check is reported UNMEASURED with the missing operand, never as a pass).
 6. ``bake`` — on the committed loop fixture (hidden 256, two blocks) the weight plan's
    along-axis factor is ``1 - alpha`` to 1e-6 on the dequantized weight; then the plan's own
    ``gguf-delta-pack`` / ``gguf-edit`` next steps are run and the factor is re-measured on the
    SHIPPED bytes for both storage types. The two numbers are the codec floor: f32/8-bit keeps
    the projection, Q4_K_M does not, and the gap is stated as measured.

Usage: ``python scripts/glp_check.py [--json-out PATH]``
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HIDDEN = 32
ALPHA = 0.25
FIXTURES = ROOT / 'verification/space/fixtures/loop/repos/jdewitt__loop-fixture'
Q8 = FIXTURES / 'model-Q8_0.gguf'
Q4 = FIXTURES / 'model-Q4_K_M.gguf'


def check(name, ok, **detail):
    """One check row: ``ok`` is a bool, or None when the operand to measure it is missing."""
    row = {'check': name, 'ok': ok}
    if ok is None:
        row['status'] = 'unmeasured'
    else:
        row['status'] = 'measured' if ok else 'failed'
    row.update(detail)
    return row


def unit(rng, width=HIDDEN):
    import numpy as np
    vector = rng.standard_normal(width).astype(np.float32)
    return vector / np.linalg.norm(vector)


def glp_shaped(directory, name, **overrides):
    """A container with the artifact's required key set, synthesised from the spec."""
    import numpy as np
    from jdewitt.ggufio import write_gguf

    rng = np.random.default_rng(3)
    directions = overrides.pop('directions', {0: unit(rng), 1: unit(rng)})
    metadata = {'glp.mode': overrides.pop('mode', 'project'),
                'glp.spec_version': overrides.pop('spec_version', 3),
                'glp.hook_point': overrides.pop('hook_point', 'decoder_block_output'),
                'glp.alpha_default': overrides.pop('alpha', 0.25),
                'glp.layer_ids_zero_based': overrides.pop('layer_ids', sorted(directions))}
    path = Path(directory) / name
    write_gguf(path, metadata,
               [(f'direction.{layer}', (int(value.size),), 0, value.tobytes())
                for layer, value in sorted(directions.items())])
    return path


# ------------------------------------------------------------------ 1. catalogue
def check_catalogue():
    import subprocess
    from jdewitt import glp
    from jdewitt.methods import (ENTRYPOINTS, IMPLEMENTED, RUNTIME_METHODS, SOURCES,
                                 method_catalog)
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS

    rows = []
    catalog = method_catalog()
    row = catalog['methods'].get('glp') or {}
    rows.append(check('catalogue:row present', bool(row), status=row.get('status')))
    rows.append(check('catalogue:status is runtime (not implemented)',
                      row.get('status') == 'runtime' and 'glp' in RUNTIME_METHODS
                      and 'glp' not in IMPLEMENTED, status=row.get('status')))
    rows.append(check('catalogue:entrypoint names the verb',
                      row.get('entrypoint') == 'glp emit|apply|bake' and 'glp' in ENTRYPOINTS,
                      entrypoint=row.get('entrypoint')))
    rows.append(check('catalogue:sources cite the spec and the artifact',
                      any('GLP.md' in url for url in SOURCES['glp'])
                      and any('msuiche' in url for url in SOURCES['glp']),
                      sources=SOURCES['glp']))
    limitation = row.get('limitation') or ''
    rows.append(check('catalogue:limitation names reader, byte-wise gap and no weight edit',
                      all(text in limitation for text in
                          ('conformant reader', 'byte-wise', 'NOT a weight edit',
                           'hc_fold_pre_engram')), limitation_chars=len(limitation)))
    rows.append(check('catalogue:runtime_methods block', catalog['runtime_methods']['methods'] == ['glp']))
    rows.append(check('catalogue:not_verified names the missing run',
                      any('glp container' in gap for gap in catalog['not_verified'])))
    doors = row.get('reachable_by') or {}
    needs = row.get('needs') or {}
    rows.append(check('catalogue:parity gate - no `run` door, every verb names its own',
                      row.get('entrypoint') != 'run'
                      and set(doors) == {'emit', 'apply', 'bake'}
                      and set(needs) == set(doors)
                      and all(value == f'jdewitt glp {verb}' for verb, value in doors.items()),
                      entrypoint=row.get('entrypoint'), reachable_by=doors))
    rows.append(check('catalogue:parity gate - every door says what it needs',
                      all(needs.get(verb, '').strip() for verb in doors)
                      and 'hc_fold_pre_engram' in needs.get('apply', '')
                      and 'NO torch' in needs.get('bake', ''),
                      needs={verb: text[:90] for verb, text in needs.items()}))
    rows.append(check('schema:glp published and enforced',
                      EMIT_SCHEMAS.get('glp') == 'glp.command.json'
                      and 'glp.command.json' in SCHEMAS))
    verbs = _glp_verb_choices() or set()
    rows.append(check('catalogue:verbs registered on the CLI',
                      {'emit', 'apply', 'bake'} <= verbs, verbs=sorted(verbs)))
    code = ('import sys; import jdewitt.methods as m; m.method_catalog();'
            'print("torch" in sys.modules)')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                            cwd=str(ROOT))
    rows.append(check('catalogue:import wakes no torch',
                      result.returncode == 0 and result.stdout.strip() == 'False',
                      stdout=result.stdout.strip()))
    # the module the verbs live in is the one the entrypoint names
    rows.append(check('catalogue:module imports', bool(glp.SPEC_VERSION == 3),
                      spec_version=glp.SPEC_VERSION))
    return rows


def _glp_verb_choices():
    """The `glp` verb choices as the parser actually exposes them, or None."""
    from jdewitt.cli import build_parser
    for action in build_parser()._subparsers._group_actions:
        if action.dest != 'command' or not action.choices or 'glp' not in action.choices:
            continue
        for sub in action.choices['glp']._actions:
            if getattr(sub, 'dest', None) == 'verb':
                return set(sub.choices)
    return None


# ------------------------------------------------------------------ 2. the guard
def check_guards(directory):
    from jdewitt import glp
    from jdewitt.glp import GlpRefused
    from jdewitt.gguf_search import load_axis_source

    rows = []
    path = glp_shaped(directory, 'synthetic-glp.gguf')
    try:
        load_axis_source(path)
    except GlpRefused as error:
        rows.append(check('guard:projective container refused by the additive path',
                          error.code == 'GLP_MODE_MISMATCH', code=error.code,
                          facts={k: error.facts.get(k) for k in ('mode', 'hook_point', 'consumer')},
                          message=str(error)[:320]))
    else:
        rows.append(check('guard:projective container refused by the additive path', False,
                          detail='the additive reader ACCEPTED a projective container'))

    from jdewitt.ggufio import write_gguf
    additive = Path(directory) / 'synthetic-additive.gguf'
    write_gguf(additive, {'b70ablator.format': 'direction-gguf-v1',
                          'b70ablator.mode': 'additive'},
               [('direction.0', (HIDDEN,), 0, unit(__import__('numpy').random.default_rng(1)).tobytes())])
    try:
        glp.read_container(additive, consumer=glp.PROJECTIVE)
    except GlpRefused as error:
        rows.append(check('guard:additive container refused by the projective reader',
                          error.code == 'GLP_MODE_MISMATCH' and error.facts['hook_point'] is None,
                          code=error.code, mode=error.facts.get('mode')))
    else:
        rows.append(check('guard:additive container refused by the projective reader', False))

    foreign = glp_shaped(directory, 'synthetic-hc.gguf', hook_point='hc_fold_pre_engram')
    try:
        glp.read_container(foreign, consumer=glp.PROJECTIVE)
    except GlpRefused as error:
        rows.append(check('guard:hook point hc_fold_pre_engram refused with the missing structure',
                          error.code == 'GLP_HOOK_POINT_UNSUPPORTED'
                          and 'engram' in error.facts.get('missing', ''),
                          code=error.code, hook_point=error.facts.get('hook_point'),
                          missing=error.facts.get('missing', '')[:160]))
    else:
        rows.append(check('guard:hook point hc_fold_pre_engram refused', False))

    for name, overrides, code in (
            ('mode', {'mode': 'additive'}, 'GLP_MODE_NOT_PROJECT'),
            ('spec', {'spec_version': 4}, 'GLP_SPEC_VERSION'),
            ('ids', {'layer_ids': [0, 9]}, 'GLP_LAYER_IDS')):
        case = glp_shaped(directory, f'synthetic-{name}.gguf', **overrides)
        try:
            glp.read_container(case)
        except GlpRefused as error:
            rows.append(check(f'guard:{name} refusal', error.code == code, code=error.code))
        else:
            rows.append(check(f'guard:{name} refusal', False))
    import numpy as np
    bad = glp_shaped(directory, 'synthetic-norm.gguf',
                     directions={0: unit(np.random.default_rng(2)) * 3.0})
    try:
        glp.read_container(bad)
    except GlpRefused as error:
        rows.append(check('guard:non-unit direction refused', error.code == 'GLP_DIRECTION_INVALID',
                          code=error.code))
    else:
        rows.append(check('guard:non-unit direction refused', False))
    return rows


# ------------------------------------------------------------------ 3. the operator
def check_operator():
    import numpy as np

    from jdewitt import glp

    rng = np.random.default_rng(11)
    d = unit(rng)
    hidden = rng.standard_normal((6, HIDDEN)).astype(np.float32)
    rows = []
    for alpha in (0.25, 0.5, 1.0):
        out = glp.project_out(hidden, d, alpha)
        along = float(np.abs(out @ d).max())
        target = float(np.abs(hidden @ d).max() * (1.0 - alpha))
        orthogonal_before = hidden - (hidden @ d)[:, None] * d
        orthogonal_after = out - (out @ d)[:, None] * d
        rows.append(check(f'operator:alpha {alpha} scales the along component by 1-alpha',
                          abs(along - target) < 1e-4, along_after=round(along, 6),
                          expected=round(target, 6)))
        rows.append(check(f'operator:alpha {alpha} leaves the orthogonal complement',
                          float(np.abs(orthogonal_after - orthogonal_before).max()) < 1e-5,
                          max_delta=float(np.abs(orthogonal_after - orthogonal_before).max())))
        additive = hidden - alpha * d
        rows.append(check(f'operator:alpha {alpha} differs from the additive shift',
                          not np.allclose(additive, out, atol=1e-4),
                          max_difference=round(float(np.abs(additive - out).max()), 6)))
    once = glp.project_out(hidden, d, 1.0)
    rows.append(check('operator:alpha 1 is idempotent',
                      np.allclose(glp.project_out(once, d, 1.0), once, atol=1e-6)))
    return rows


# ------------------------------------------------------------------ 4. apply
def check_apply(directory):
    import numpy as np

    from jdewitt import glp

    path = glp_shaped(directory, 'apply-glp.gguf')
    container = glp.read_container(path, consumer=glp.PROJECTIVE)
    spec = glp.arm_spec(container, num_layers=8)
    rows = [check('apply:container resolves into the existing ablate arm',
                  spec['arm'] == 'unconditional_ablate'
                  and spec['hook_point'] == 'decoder_block_output'
                  and spec['alpha'] == 0.25 and spec['layers'] == [0, 1],
                  arm=spec['arm'], alpha=spec['alpha'], layers=spec['layers']),
            check('apply:directions are unit and per layer',
                  all(abs(float(np.linalg.norm(v)) - 1.0) < 1e-6
                      for v in spec['directions'].values()) and len(spec['directions']) == 2)]
    line = glp.serve_hf_command(path, 'Qwen/Qwen2.5-1.5B-Instruct', out='out/glp', alpha=0.25)
    rows.append(check('apply:the run line is the documented one',
                      line.startswith('jdewitt serve-hf Qwen/Qwen2.5-1.5B-Instruct')
                      and f'--glp {path}' in line and '--glp-alpha 0.25' in line, line=line))
    try:
        glp.arm_spec(container, num_layers=1)
    except Exception as error:  # noqa: BLE001 - the code is the assertion
        rows.append(check('apply:a direction beyond the model depth is refused',
                          getattr(error, 'code', None) == 'GLP_LAYER_IDS'))
    else:
        rows.append(check('apply:a direction beyond the model depth is refused', False))
    # the torch mirror of the operator: unmeasured, and it says why, when torch is absent
    try:
        import torch
        usable = hasattr(torch, 'as_tensor')
    except Exception:  # noqa: BLE001 - an absent runtime is a state here
        usable = False
    if not usable:
        rows.append(check('apply:serve_hf.ablate_wide equals glp.project_out', None,
                          missing_operand='a usable torch build (the "fit" extra); the algebra '
                                          'is asserted on the numpy reference above and the '
                                          'torch mirror is one expression, but agreement is '
                                          'not measured in this interpreter'))
    else:
        from jdewitt.serve_hf import ablate_wide
        rng = np.random.default_rng(12)
        direction = unit(rng)
        stream = rng.standard_normal((5, HIDDEN)).astype(np.float32)
        want = glp.project_out(stream, direction, 0.25)
        got = ablate_wide(torch.as_tensor(stream), torch.as_tensor(direction), 0.25).numpy()
        rows.append(check('apply:serve_hf.ablate_wide equals glp.project_out',
                          float(np.abs(got - want).max()) < 1e-6,
                          max_difference=float(np.abs(got - want).max())))
    return rows


# ------------------------------------------------------------------ 5. bake
def measure_storage(directory, artifact, alpha=ALPHA):
    """emit-free: container -> plan -> pack -> edit -> re-measure, all through the tree."""
    import numpy as np

    from jdewitt import glp
    from jdewitt.agent import gguf_delta_pack, gguf_edit
    from jdewitt.ggufio import dequantize_tensor
    from jdewitt.ggufgeom import gguf_weight_shapes, inferred_hidden_width

    width = int(inferred_hidden_width(gguf_weight_shapes(artifact)))
    rng = np.random.default_rng(21)
    container_path = Path(directory) / f'{artifact.stem}-glp.gguf'
    glp.write_container(container_path,
                        {0: unit(rng, width), 1: unit(rng, width)}, alpha=alpha)
    container = glp.read_container(container_path, consumer=glp.PROJECTIVE)
    deltas = Path(directory) / f'{artifact.stem}-deltas'
    plan = glp.bake_plan(container, artifact, alpha=alpha, deltas_dir=deltas)
    specs = [f'{row["name"]}={deltas / (row["name"] + ".npy")}' for row in plan['targets']]
    packed = Path(directory) / f'{artifact.stem}-delta.gguf'
    gguf_delta_pack(packed, specs)
    edited = Path(directory) / f'{artifact.stem}-edited.gguf'
    gguf_edit(artifact, edited, [], packed, 1.0)
    remeasured = glp.bake_plan(container, artifact, alpha=alpha, applied=edited)
    return plan, remeasured, width


def check_bake(directory):
    import numpy as np

    from jdewitt import glp
    from jdewitt.schemas import SCHEMAS, validate_against

    rows = []
    for artifact, storage in ((Q8, 'Q8_0'), (Q4, 'Q4_K_M')):
        if not artifact.is_file():
            rows.append(check(f'bake:{storage} fixture present', None,
                              missing_operand=f'{artifact}'))
            continue
        plan, remeasured, width = measure_storage(directory, artifact)
        rows.append(check(f'bake:{storage} targets discovered from the artifact header',
                          len(plan['targets']) == 4 and width == plan['hidden'],
                          targets=[row['name'] for row in plan['targets']],
                          hidden=plan['hidden']))
        rows.append(check(f'bake:{storage} along-axis factor is 1-alpha on the weight',
                          plan['measured']['max_along_axis_factor_error'] <= 1e-6,
                          max_error=plan['measured']['max_along_axis_factor_error'],
                          alpha=plan['alpha']))
        applied = remeasured['measured'].get('applied') or {}
        shipped = [row['along_axis_factor'] for row in applied.get('targets', [])]
        rows.append(check(f'bake:{storage} shipped bytes re-measured',
                          bool(shipped), factors=shipped,
                          expected=round(1.0 - plan['alpha'], 7)))
        if storage == 'Q8_0':
            rows.append(check('bake:8-bit storage keeps the projection (shipped == 1-alpha)',
                              bool(shipped) and max(abs(f - 0.75) for f in shipped) < 1e-2,
                              deviations=[round(abs(f - 0.75), 6) for f in shipped]))
        else:
            # The finding, as a relationship rather than a remembered constant: on a 4-bit
            # artifact the requantiser gives most of the projection back, so the same plan
            # under-removes and the number says by how much.
            rows.append(check('bake:4-bit storage returns most of the projection (measured gap)',
                              bool(shipped) and min(abs(f - 0.75) for f in shipped) > 0.1,
                              shipped=shipped,
                              gap=[round(abs(f - 0.75), 6) for f in shipped],
                              reading='a rank-1 subtraction at alpha 0.25 does not survive '
                                      'Q4_K_M requantisation on this fixture; use a larger '
                                      'alpha or a storage type that holds it'))
        schema_problems = validate_against(plan, SCHEMAS['glp.command.json'])
        rows.append(check(f'bake:{storage} plan satisfies the published schema',
                          schema_problems == [], problems=schema_problems[:3]))
    return rows


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--json-out', type=Path, default=None,
                        help='also write the JSON document here')
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix='glp-check-') as directory:
        checks = []
        checks += check_catalogue()
        checks += check_guards(directory)
        checks += check_operator()
        checks += check_apply(directory)
        checks += check_bake(directory)

    failures = [row for row in checks if row['ok'] is False]
    unmeasured = [row for row in checks if row['ok'] is None]
    document = {'schema': 'jdewitt-glp-check-v1', 'ok': not failures,
                'measured': sum(1 for row in checks if row['ok'] is not None),
                'failed': len(failures), 'checks': checks, 'failures': failures,
                'unmeasured': unmeasured,
                'note': ('One JSON document, every number recomputed here on synthesised '
                         'fixtures and on the committed loop fixture. The published GLP '
                         'artifact is gated (18+/responsible-use) and is neither downloaded nor '
                         'redistributed: nothing in this script scores a real checkpoint, and '
                         'no refusal rate is claimed anywhere in it.')}
    text = json.dumps(document, indent=2, allow_nan=False)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + '\n', encoding='utf-8')
    return 0 if document['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
