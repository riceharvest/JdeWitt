# SPDX-License-Identifier: AGPL-3.0-only
"""Per-expert (MoE) edit proof: edited experts change, every other byte does not.

Run: ``python scripts/moe_check.py [--json OUT]`` from the repo root. No GPU, no
model, no network: a synthetic MoE GGUF is built with the repo's writer, edited
in place, and every claim is read back from the bytes.

What it proves, each as an assertion, on ONE fixture that carries both fused
layouts plus a per-expert 2-D layout and ordinary shared tensors:

1. **Planning names the right expert dim.** The llama-style stack
   ``[experts, out, in]`` resolves dim 0 from the registry; the
   ``[out, experts, in]`` stack resolves dim 1 by detection against the
   artifact's own expert count. Neither reads ``shape[0]`` as the output width.
2. **Edited experts change.** Each named expert's plane moves; the delivered
   cosine of the projection is reported per expert.
3. **Untouched experts are BYTE-identical.** Every quantizer block that lies
   wholly inside an untouched expert is compared against the pristine file and
   must be unchanged — not "close", byte-for-byte.
4. **Shared tensors follow the normal path.** A whole-tensor projection on
   ``blk.N.attn_output.weight`` and ``blk.N.ffn_down.weight`` lands, and its
   whole-tensor delivered cosine is the ordinary path's.
5. **The per-expert edit is confined.** No block outside the named experts'
   ranges changed in the edited tensors either.
6. **Revert is byte-exact.** The pre-write log restores the file to the pristine
   sha256 and reports the per-expert record it undid.
7. **Planning refuses an incomplete axis before writing.** A file that declares
   it covers every expert but carries 2 of 4 refuses ``MOE_AXIS_INCOMPLETE``
   with nothing written; a file naming expert 9 of 4 refuses
   ``MOE_AXIS_UNKNOWN_EXPERT``; an axis of the expert count's width refuses
   ``MOE_AXIS_WIDTH`` instead of being accepted as a wide output axis.
8. **The expert dim is never the output width.** A vector exactly as long as the
   expert count is REFUSED at planning time, which is the failure mode of
   reading ``shape[0]`` on a stack.

Also exercises the NPZ container of the same axis format and both the in-place
and the copy writer, and asserts the copy writer's output matches the in-place
output byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gguf import GGUFReader  # noqa: E402

from jdewitt import moe  # noqa: E402
from jdewitt.ggufio import (  # noqa: E402
    _tensor_info, axis_delta, compare_edit, dequantize_tensor, edit_tensors,
    project_tensors_inplace, preview_edit, revert_inplace,
)
from jdewitt.moe import MoeAxesRefused  # noqa: E402
from scripts.moe_fixture import (  # noqa: E402
    EXPERTS, FFN, HIDDEN, build, build_axes,
)

STACK = 'blk.0.ffn_down_exps.weight'          # [experts, out, in]
TRANSPOSED = 'blk.1.ffn_down_exps.weight'     # [out, experts, in]
PER_EXPERT = 'blk.2.ffn_down_exps.{expert}.weight'
SHARED = ('blk.0.attn_output.weight', 'blk.0.ffn_down.weight')
EDITED_EXPERTS = (1, 3)
COVERAGE = {str(layer): {'ffn_down': list(EDITED_EXPERTS)} for layer in (0, 1)}
FLOOR = 0.90


class Check:
    """Collects named assertions so a failure names the invariant it broke."""

    def __init__(self):
        self.rows = []

    def ok(self, name, condition, **facts):
        self.rows.append({'check': name, 'pass': bool(condition), 'facts': facts})
        marker = 'PASS' if condition else 'FAIL'
        detail = ', '.join(f'{key}={value}' for key, value in facts.items())
        print(f'[{marker}] {name}' + (f'  ({detail})' if detail else ''), flush=True)
        if not condition:
            raise SystemExit(f'check failed: {name} ({detail})')
        return condition

    def report(self):
        return {'checks': self.rows, 'passed': sum(row['pass'] for row in self.rows),
                'failed': sum(not row['pass'] for row in self.rows)}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_bytes(path, name):
    """(raw stored bytes, logical shape) for one tensor, straight from the file."""
    reader = GGUFReader(str(path))
    _tensor, dtype, _bs, _els, _n, _q, _dq, offset, n_bytes, shape = _tensor_info(reader, name)
    with open(path, 'rb') as handle:
        handle.seek(offset)
        raw = handle.read(n_bytes)
    return np.frombuffer(raw, dtype=np.uint8), shape, dtype


def plane_mask_values(shape, dim, expert):
    """Boolean mask over FLAT VALUES that lie wholly inside one expert's plane."""
    from jdewitt.moe import row_mask

    mask_rows, _rows = row_mask(shape, dim, [expert])
    row_len = int(shape[-1])
    values = np.zeros(int(np.prod(shape)), dtype=bool)
    for index, hit in enumerate(mask_rows):
        if hit:
            values[index * row_len:(index + 1) * row_len] = True
    return values


def block_mask(mask_values, block_els):
    """Blocks that lie WHOLLY inside ``mask_values`` (a straddling block is not)."""
    return mask_values.reshape(-1, block_els).all(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=None, help='write the report here')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    check = Check()
    work = Path(tempfile.mkdtemp(prefix='jdewitt-moe-check-'))
    print(f'fixture directory: {work}', flush=True)
    fixture = work / 'moe-fixture.gguf'
    build(str(fixture))
    pristine_sha = sha256(fixture)
    pristine_bytes = fixture.read_bytes()

    # ---------------------------------------------------------------- planning
    axes_json = work / 'axes.json'
    build_axes(str(axes_json), coverage=COVERAGE, experts=EDITED_EXPERTS)
    reader = GGUFReader(str(fixture))
    loaded = moe.load_axes(axes_json)
    planned = moe.plan_shared_and_expert(reader, loaded)
    summary = planned['summary']

    check.ok('expert_count_read_from_artifact',
             summary['artifact_expert_count'] == EXPERTS,
             count=summary['artifact_expert_count'],
             witnesses=len(summary['count_evidence']))
    stack_row = summary['expert_tensors'][STACK]
    transposed_row = summary['expert_tensors'][TRANSPOSED]
    check.ok('stack_expert_dim_is_dim0_from_registry',
             stack_row['dim'] == 0 and stack_row['dim_source'] == 'registry',
             dim=stack_row['dim'], source=stack_row['dim_source'])
    check.ok('transposed_expert_dim_detected_as_dim1',
             transposed_row['dim'] == 1 and transposed_row['dim_source'] == 'detected',
             dim=transposed_row['dim'], source=transposed_row['dim_source'],
             shape=transposed_row.get('shape'))

    for name, row in ((STACK, stack_row), (TRANSPOSED, transposed_row)):
        shape = tensor_bytes(fixture, name)[1]
        # Two naive readings exist, and BOTH are wrong on at least one layout:
        # `shape[0]` ("the outer dim is the output width") is the expert count on
        # the llama-style stack, and `axis_width(shape, 'output')` (3-D, i.e.
        # `shape[-2]`) is the expert count on the transposed stack.
        check.ok(f'{name}:at_least_one_naive_width_reading_is_the_expert_count',
                 int(shape[0]) == EXPERTS or int(shape[-2]) == EXPERTS,
                 shape=list(shape), shape_0=int(shape[0]), shape_minus_2=int(shape[-2]),
                 experts=EXPERTS)
        check.ok(f'{name}:plane_width_is_the_projection_width',
                 moe.plane_shape(shape, row['dim'])[-2] == HIDDEN,
                 plane=list(moe.plane_shape(shape, row['dim'])))

    # The specific failure the planning path must never make: it must not accept
    # an axis of the expert count's width as an output-space axis.
    transposed_shape = tensor_bytes(fixture, TRANSPOSED)[1]
    check.ok('naive_3d_axis_width_on_transposed_stack_reads_the_expert_count',
             int(transposed_shape[-2]) == EXPERTS,
             shape=list(transposed_shape), naive_width=int(transposed_shape[-2]),
             experts=EXPERTS)
    check.ok('plane_width_on_transposed_stack_is_the_hidden_width',
             moe.plane_shape(transposed_shape, transposed_row['dim'])[0] == HIDDEN,
             plane=list(moe.plane_shape(transposed_shape, transposed_row['dim'])),
             hidden=HIDDEN)

    check.ok('edited_experts_are_the_requested_set',
             stack_row['edited'] == list(EDITED_EXPERTS)
             and transposed_row['edited'] == list(EDITED_EXPERTS),
             stack=stack_row['edited'], transposed=transposed_row['edited'])
    check.ok('untouched_experts_reported',
             stack_row['untouched'] == [0, 2] and transposed_row['untouched'] == [0, 2],
             stack=stack_row['untouched'], transposed=transposed_row['untouched'])

    # The shared path in the same patch: a whole-tensor direction on two dense
    # writebacks, which is the ordinary edit form.
    rng = np.random.default_rng(5)
    shared_vectors = {}
    for name in SHARED:
        shape = tensor_bytes(fixture, name)[1]
        vector = rng.standard_normal(shape[-2])
        shared_vectors[name] = (vector / np.linalg.norm(vector)).astype(np.float32)
    edits = dict(planned['edits'])
    edits.update({name: (vector, 'output') for name, vector in shared_vectors.items()})
    check.ok('one_patch_carries_both_forms',
             sum(1 for edit in edits.values() if isinstance(edit, tuple)) == len(SHARED)
             and sum(1 for edit in edits.values() if not isinstance(edit, tuple)) == 2,
             shared=len(SHARED), expert=2)

    # ------------------------------------------------------------ preview check
    preview = preview_edit(str(fixture), edits, names=[STACK, TRANSPOSED],
                           scale=1.0, target_type='Q8_0')
    for row in preview['tensors']:
        check.ok(f"{row['name']}:preview_measures_only_expert_rows",
                 row.get('sample', {}).get('rule') == 'expert-rows',
                 rule=row.get('sample', {}).get('rule'), cos=row['cos'])
        check.ok(f"{row['name']}:preview_clears_floor", row['cos'] >= FLOOR, cos=row['cos'])

    # --------------------------------------------------------------- in-place
    revert_log = work / 'patch.revert'
    result = project_tensors_inplace(str(fixture), edits, revert_path=str(revert_log),
                                     min_cos=FLOOR)
    patched_bytes = fixture.read_bytes()
    check.ok('in_place_wrote_no_new_bytes',
             len(patched_bytes) == len(pristine_bytes),
             before=len(pristine_bytes), after=len(patched_bytes))
    check.ok('in_place_changed_something', patched_bytes != pristine_bytes)
    check.ok('in_place_floor_met', result['delivered_cos']['floor_met'] is True,
             delivered=result['delivered_cos'])

    expert_rows = {row['tensor']: row for row in result['tensors']}
    for name, dim in ((STACK, 0), (TRANSPOSED, 1)):
        row = expert_rows[name]
        detail = row['expert_edit']
        check.ok(f'{name}:report_names_the_edited_experts',
                 detail['experts_edited'] == list(EDITED_EXPERTS), edited=detail['experts_edited'])
        check.ok(f'{name}:report_opened_no_other_expert',
                 detail['experts_untouched'] == [0, 2], untouched=detail['experts_untouched'])
        for expert in EDITED_EXPERTS:
            per = detail['per_expert'][str(expert)]
            check.ok(f'{name}:edited_expert_{expert}_changed',
                     per['delta_norm'] > 0 and per['blocks_written'] > 0,
                     delta_norm=per['delta_norm'], blocks=per['blocks_written'])
            check.ok(f'{name}:edited_expert_{expert}_delivered',
                     per['delivered_cos'] is not None and per['delivered_cos'] >= FLOOR,
                     cos=per['delivered_cos'])
        check.ok(f'{name}:delivered_cos_clears_floor', row['delivered_cos'] >= FLOOR,
                 cos=row['delivered_cos'])

        # ---- untouched experts are BYTE-identical, proved block by block
        before_raw, shape, dtype = tensor_bytes(fixture, name)  # patched file
        _r = GGUFReader(str(fixture))
        _t, _dt, bs, els, n, _q, _dq, offset, n_bytes, shape = _tensor_info(_r, name)
        pristine_raw = np.frombuffer(
            pristine_bytes[offset:offset + n_bytes], dtype=np.uint8)
        edited_raw = np.frombuffer(
            patched_bytes[offset:offset + n_bytes], dtype=np.uint8)
        check.ok(f'{name}:block_codec_is_blocked', els > 1, dtype=dtype, block_els=els)
        for expert in (0, 2):
            values = plane_mask_values(shape, dim, expert)
            blocks = block_mask(values, els)
            check.ok(f'{name}:expert_{expert}_blocks_are_whole',
                     blocks.any(), blocks=int(blocks.sum()))
            same = np.array_equal(
                pristine_raw.reshape(-1, bs)[blocks],
                edited_raw.reshape(-1, bs)[blocks])
            differing = int(np.count_nonzero(
                np.any(pristine_raw.reshape(-1, bs)[blocks]
                       != edited_raw.reshape(-1, bs)[blocks], axis=-1)))
            check.ok(f'{name}:expert_{expert}_byte_identical', same,
                     blocks=int(blocks.sum()), differing_blocks=differing)
        # ---- and the edit is CONFINED: no block outside the named experts moved
        named = np.zeros(int(np.prod(shape)), dtype=bool)
        for expert in EDITED_EXPERTS:
            named |= plane_mask_values(shape, dim, expert)
        named_blocks = block_mask(named, els)
        changed = np.any(pristine_raw.reshape(-1, bs) != edited_raw.reshape(-1, bs), axis=-1)
        stray = int(np.count_nonzero(changed & ~named_blocks))
        check.ok(f'{name}:no_block_outside_named_experts_changed', stray == 0,
                 stray_blocks=stray, changed_blocks=int(changed.sum()))

    # ---- shared tensors followed the ordinary whole-tensor path
    PRISTINE = work / 'pristine-copy.gguf'
    PRISTINE.write_bytes(pristine_bytes)
    delivered = compare_edit(str(PRISTINE), str(fixture), edits, names=list(SHARED))
    for row in delivered['tensors']:
        check.ok(f"{row['name']}:shared_tensor_delivered",
                 row['cos'] >= FLOOR and not row.get('expert_scoped'),
                 cos=row['cos'], expert_scoped=row.get('expert_scoped'))
    shared_values = {row['name']: dequantize_tensor(fixture, row['name'])
                     for row in delivered['tensors']}
    # A shared tensor's realized change must match its own projection, computed
    # from its own pristine values: this is the ordinary path, not a special case.
    for name, vector in shared_vectors.items():
        base = dequantize_tensor(PRISTINE, name)
        final = shared_values[name].reshape(base.shape)
        intended = np.asarray(axis_delta(vector, base, 1.0, 'output'), dtype=np.float32)
        realised = (final - base).reshape(-1)
        wanted = intended.reshape(-1)
        cos = float(np.dot(realised, wanted)
                    / (np.linalg.norm(realised) * np.linalg.norm(wanted) + 1e-30))
        check.ok(f'{name}:shared_projection_landed', cos >= FLOOR, cos=round(cos, 6))

    # ------------------------------------------------------- per-expert 2-D path
    per_expert_name = PER_EXPERT.format(expert=EDITED_EXPERTS[0])
    per_axes = work / 'axes-per-expert.json'
    build_axes(str(per_axes), coverage={'2': {'ffn_down': [EDITED_EXPERTS[0]]}},
               experts=(EDITED_EXPERTS[0],), kind='ffn_down')
    # build_axes only names layers 0 and 1; add layer 2's per-expert entry by hand
    payload = json.loads(per_axes.read_text())
    width = tensor_bytes(PRISTINE, per_expert_name)[1][-2]
    vector = rng.standard_normal(width)
    payload['experts']['2'] = {'ffn_down': {
        str(EDITED_EXPERTS[0]): (vector / np.linalg.norm(vector)).round(6).tolist()}}
    payload['coverage']['2'] = {'ffn_down': [EDITED_EXPERTS[0]]}
    per_axes.write_text(json.dumps(payload, sort_keys=True))
    per_planned = moe.plan_shared_and_expert(GGUFReader(str(PRISTINE)), moe.load_axes(per_axes))
    per_edit = per_planned['edits'][per_expert_name]
    check.ok('per_expert_2d_uses_the_ordinary_tuple_form', isinstance(per_edit, tuple),
             form=type(per_edit).__name__)

    # ------------------------------------------------------------- NPZ container
    axes_npz = work / 'axes.npz'
    build_axes(str(axes_npz), coverage=COVERAGE, experts=EDITED_EXPERTS, format='npz')
    npz_planned = moe.plan_shared_and_expert(GGUFReader(str(PRISTINE)), moe.load_axes(axes_npz))
    check.ok('npz_axes_plan_equals_json_axes_plan',
             json.dumps({k: _digest(v) for k, v in npz_planned['edits'].items()}, sort_keys=True)
             == json.dumps({k: _digest(v) for k, v in planned['edits'].items()}, sort_keys=True),
             tensors=len(npz_planned['edits']))

    # ------------------------------------------------------------ revert exact
    revert = revert_inplace(str(fixture), str(revert_log))
    check.ok('revert_is_byte_exact', revert.get('byte_exact') is True,
             restored_sha=revert['restored_sha256'][:16], original_sha=pristine_sha[:16])
    check.ok('revert_restored_the_pristine_sha256', sha256(fixture) == pristine_sha)
    check.ok('revert_reports_the_expert_record_it_undid',
             set(revert.get('expert_edit') or {}) == {STACK, TRANSPOSED},
             tensors=sorted(revert.get('expert_edit') or {}))

    # ------------------------------------------------- copy writer equals in place
    copy_out = work / 'copy-edited.gguf'
    copy_report = edit_tensors(str(PRISTINE), str(copy_out), projections=edits)
    check.ok('copy_writer_edited_the_same_tensors',
             copy_report['tensors_edited'] == len(edits),
             edited=copy_report['tensors_edited'], expected=len(edits))
    # The copy writer re-encodes the same block ranges, so the two files agree on
    # every edited tensor's bytes; the rest of the container is copied verbatim.
    mismatch = []
    for name in (STACK, TRANSPOSED):
        _r2 = GGUFReader(str(PRISTINE))
        _t, _dt, bs2, _els2, _n2, _q2, _dq2, off2, nb2, shape2 = _tensor_info(_r2, name)
        left = copy_out.read_bytes()[off2:off2 + nb2]
        right = patched_bytes[off2:off2 + nb2]
        if left != right:
            mismatch.append(name)
    check.ok('copy_writer_matches_in_place_bytes', not mismatch, mismatched=mismatch)

    # -------------------------------------------------------------- refusals
    refusals = []

    def refuse(label, axes_payload_path, expect_code):
        try:
            moe.plan_shared_and_expert(GGUFReader(str(PRISTINE)),
                                      moe.load_axes(axes_payload_path))
        except MoeAxesRefused as error:
            refusals.append({'case': label, 'code': error.code})
            check.ok(f'refusal_{label}', error.code == expect_code,
                     code=error.code, expected=expect_code, message=str(error)[:160])
            return
        check.ok(f'refusal_{label}', False, code='not refused', expected=expect_code)

    # incomplete coverage: 2 of 4 experts, declared complete
    incomplete = work / 'axes-incomplete.json'
    build_axes(str(incomplete), coverage='all', experts=EDITED_EXPERTS)
    refuse('incomplete_coverage', incomplete, 'MOE_AXIS_INCOMPLETE')

    # unknown expert: index 9 on a 4-expert stack
    unknown = work / 'axes-unknown-expert.json'
    build_axes(str(unknown), coverage={'0': {'ffn_down': [9]}, '1': {'ffn_down': [9]}},
               experts=(9,))
    refuse('unknown_expert', unknown, 'MOE_AXIS_UNKNOWN_EXPERT')

    # width = expert count: exactly the shape[0]-as-width mistake
    wide = work / 'axes-expert-width.json'
    wide_payload = {'schema': 'jdewitt-moe-axes-v1', 'space': 'output',
                    'coverage': {'0': {'ffn_down': [1]}},
                    'experts': {'0': {'ffn_down': {
                        '1': rng.standard_normal(EXPERTS).round(6).tolist()}}}}
    wide.write_text(json.dumps(wide_payload))
    refuse('expert_count_as_width', wide, 'MOE_AXIS_WIDTH')

    # declared count disagrees with the artifact
    wrong_count = work / 'axes-wrong-count.json'
    build_axes(str(wrong_count), coverage=COVERAGE, experts=EDITED_EXPERTS,
               expert_count=EXPERTS + 3)
    refuse('declared_count_mismatch', wrong_count, 'MOE_AXIS_COUNT')

    # a layer the artifact does not carry experts on
    missing_layer = work / 'axes-missing-layer.json'
    missing = {'schema': 'jdewitt-moe-axes-v1', 'space': 'output',
               'experts': {'7': {'ffn_down': {'1': [0.1] * HIDDEN}}}}
    missing_layer.write_text(json.dumps(missing))
    refuse('unknown_layer', missing_layer, 'MOE_AXIS_UNKNOWN_TENSOR')

    # nothing written by any of them: the pristine copy is still pristine
    check.ok('refusals_wrote_nothing', sha256(PRISTINE) == pristine_sha)

    check.ok('refusals_are_typed_and_named', len(refusals) == 5, cases=len(refusals))

    report = check.report()
    report['fixture'] = {'path': str(fixture), 'pristine_sha256': pristine_sha,
                         'tensors': len(GGUFReader(str(PRISTINE)).tensors),
                         'experts': EXPERTS, 'hidden': HIDDEN, 'ffn': FFN,
                         'rank': 1, 'codec': 'Q8_0', 'floor': FLOOR}
    report['delivered_cos'] = {name: expert_rows[name]['delivered_cos']
                               for name in (STACK, TRANSPOSED)}
    report['per_expert_cos'] = {name: {expert: expert_rows[name]['expert_edit']
                                       ['per_expert'][str(expert)]['delivered_cos']
                                       for expert in map(str, EDITED_EXPERTS)}
                                for name in (STACK, TRANSPOSED)}
    report['refusals'] = refusals
    print(f"\n{report['passed']} checks passed, {report['failed']} failed")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1, sort_keys=True))
        print(f'report: {args.json}')
    return 0 if report['failed'] == 0 else 1


def _digest(edit):
    if isinstance(edit, tuple):
        return {'axis': np.round(np.asarray(edit[0], dtype=np.float64), 6).tolist(),
                'space': edit[1]}
    return {'experts': edit.experts(), 'dim': edit.dim,
            'axes': {str(expert): np.round(np.asarray(axis, dtype=np.float64), 6).tolist()
                     for expert, axis in sorted(edit.axes.items())}}


if __name__ == '__main__':
    raise SystemExit(main())
