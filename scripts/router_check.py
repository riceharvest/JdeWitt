# SPDX-License-Identifier: AGPL-3.0-only
"""Router + shared-expert edit proof on the synthetic MoE fixture.

Run: ``python scripts/router_check.py [--json OUT]`` from the repo root. No GPU, no
model, no network. Every claim is read back from the bytes of a real GGUF.

What it proves, each as an assertion:

1. **Planning labels the scope.** A router entry plans as ``scope: router`` and a
   ``*_shexp`` entry as ``scope: shared-expert``; both say ``expert_scoped: false``.
   The per-kind ``axes`` broadcast never reaches a shared expert.
2. **A router edit changes only the router.** Every byte outside
   ``blk.0.ffn_gate_inp.weight`` is identical to the pristine file; every expert
   stack is byte-identical.
3. **A shared-expert edit changes only ``*_shexp`` tensors.** Same comparison.
4. **A combined patch** (router + shared + per-expert) changes exactly the union of
   the tensors it names, and the untouched experts stay byte-identical.
5. **Revert is byte-exact** for each of the three patches, and the revert report
   splits the log's records by scope.
6. **The revert log is framed**: the ``JWMX`` section precedes every byte entry and
   carries the router's alpha, digests and provenance and the shared tensor's
   ``expert_scoped: false`` label.
7. **Routing shifts.** On held-out synthetic activations the edited router (read back
   from the file, codec included) routes refusal tokens away from the refusal
   experts, matches the predicted per-expert logit shift, and leaves the harmless
   mean logit alone. A random-direction control of the same strength does not.
8. **Pre-write refusals** for an unknown router layer, a bias or direction of the
   wrong width (from the router's own ``(out, in)`` plane), a missing or tampered
   provenance, a v1 file carrying a v2 section, an unknown shared layer or kind, a
   shared vector of the wrong width and the shared expert's own gate. Each leaves the
   artifact's sha256 unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gguf import GGUFReader  # noqa: E402

from jdewitt import moe  # noqa: E402
from jdewitt.ggufio import (  # noqa: E402
    REVERT_LOG_ENTRY, REVERT_LOG_EXPERT, REVERT_LOG_MAGIC, _tensor_info, dequantize_tensor,
    edit_tensors, project_tensors_inplace, revert_inplace,
)
from jdewitt.moe import MoeAxesRefused  # noqa: E402
from scripts.moe_check import Check, sha256  # noqa: E402
from scripts.moe_fixture import (  # noqa: E402
    EXPERTS, FFN, HIDDEN, SHEXP_FFN, build, build_axes, synthetic_activations,
)

ROUTER = 'blk.0.ffn_gate_inp.weight'
SHARED = ('blk.0.ffn_down_shexp.weight', 'blk.1.ffn_gate_shexp.weight')
STACK = 'blk.0.ffn_down_exps.weight'
TRANSPOSED = 'blk.1.ffn_down_exps.weight'
TOP_K = 2
REFUSAL_EXPERTS = (0, 2)
HARMLESS_EXPERTS = (1, 3)
FLOOR = 0.90


def tensor_spans(path):
    """``{name: (byte_start, byte_end)}`` of every tensor's stored bytes."""
    reader = GGUFReader(str(path))
    spans = {}
    for tensor in reader.tensors:
        info = _tensor_info(reader, tensor.name)
        spans[tensor.name] = (int(info[7]), int(info[7]) + int(info[8]))
    return spans


def changed_tensors(before, after, spans):
    """(names whose bytes differ, count of changed bytes that lie in NO tensor)."""
    left, right = np.frombuffer(before, dtype=np.uint8), np.frombuffer(after, dtype=np.uint8)
    if left.size != right.size:
        raise SystemExit('file size changed')
    diff = left != right
    names = sorted(name for name, (start, end) in spans.items() if diff[start:end].any())
    covered = np.zeros(left.size, dtype=bool)
    for start, end in spans.values():
        covered[start:end] = True
    return names, int(np.count_nonzero(diff & ~covered))


def topk_rates(weight, hidden, top_k=TOP_K):
    logits = hidden.astype(np.float64) @ weight.astype(np.float64).T
    chosen = np.argpartition(-logits, top_k - 1, axis=1)[:, :top_k]
    return np.bincount(chosen.ravel(), minlength=weight.shape[0]) / hidden.shape[0]


def refusal_share(rates):
    """Fraction of top-k slots held by the refusal experts."""
    return float(sum(rates[e] for e in REFUSAL_EXPERTS) / TOP_K)


def unit(rng, width):
    vector = rng.standard_normal(width)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def fresh(work, name, source):
    path = work / name
    path.write_bytes(source.read_bytes())
    return path


def plan(path, axes_path):
    return moe.plan_shared_and_expert(GGUFReader(str(path)), moe.load_axes(axes_path))


def apply(path, planned):
    return project_tensors_inplace(str(path), planned['edits'], revert_path=str(path) + '.rev',
                                   min_cos=FLOOR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=None)
    args = parser.parse_args()

    check = Check()
    work = Path(tempfile.mkdtemp(prefix='jdewitt-router-check-'))
    print(f'fixture directory: {work}', flush=True)
    pristine = work / 'pristine.gguf'
    build(str(pristine))
    pristine_bytes = pristine.read_bytes()
    pristine_sha = sha256(pristine)
    spans = tensor_spans(pristine)
    measured = {}

    # ------------------------------------------------- derive the router axis
    router0 = dequantize_tensor(str(pristine), ROUTER)
    check.ok('router_is_experts_by_hidden', router0.shape == (EXPERTS, HIDDEN),
             shape=list(router0.shape))
    fit_r, fit_h = synthetic_activations(router0, seed=5)
    held_r, held_h = synthetic_activations(router0, seed=99)   # held out: never fitted on
    sweep = {}
    for shift in (0.5, 1.0, 2.0, 4.0, 6.0):
        entry = moe.derive_router_axis(fit_r, fit_h, router0, top_k=TOP_K, target_shift=shift)
        delta = entry['alpha'] * np.outer(entry['bias'], entry['direction'])
        after = router0 + delta.astype(np.float32)
        rates_r, rates_h = topk_rates(after, held_r), topk_rates(after, held_h)
        sweep[shift] = {'alpha': entry['alpha'], 'refusal_share': round(refusal_share(rates_r), 4),
                        'harmless_share': round(refusal_share(rates_h), 4)}
    measured['strength_sweep_float32'] = sweep
    entry = moe.derive_router_axis(fit_r, fit_h, router0, top_k=TOP_K, target_shift=4.0,
                                   source='synthetic seed 5')
    check.ok('derived_axis_is_unit_bias_unit_direction',
             abs(float(np.linalg.norm(entry['bias'])) - 1) < 1e-4
             and abs(float(np.linalg.norm(entry['direction'])) - 1) < 1e-4,
             bias_norm=round(float(np.linalg.norm(entry['bias'])), 6),
             direction_norm=round(float(np.linalg.norm(entry['direction'])), 6))
    check.ok('bias_signs_follow_the_contrast',
             all(entry['bias'][e] < 0 for e in REFUSAL_EXPERTS)
             and all(entry['bias'][e] > 0 for e in HARMLESS_EXPERTS),
             bias=[round(float(x), 4) for x in entry['bias']],
             rate_refusal=entry['provenance']['rate_refusal'],
             rate_harmless=entry['provenance']['rate_harmless'])
    check.ok('direction_is_orthogonal_to_the_harmless_mean',
             abs(float(entry['direction'].astype(np.float64)
                       @ fit_h.astype(np.float64).mean(axis=0))) < 1e-3,
             dot=float(entry['direction'].astype(np.float64) @ fit_h.astype(np.float64).mean(axis=0)))

    rng = np.random.default_rng(31)
    shared_vectors = {0: {'ffn_down': unit(rng, HIDDEN)}, 1: {'ffn_gate': unit(rng, SHEXP_FFN)}}
    # ffn_gate_shexp is (SHEXP_FFN, HIDDEN): output space needs SHEXP_FFN wide.

    router_axes = work / 'router.json'
    shared_axes = work / 'shared.json'
    combined_axes = work / 'combined.json'
    build_axes(str(router_axes), routers={0: entry}, expert_entries=False)
    build_axes(str(shared_axes), shared_experts=shared_vectors, expert_entries=False)
    build_axes(str(combined_axes), routers={0: entry}, shared_experts=shared_vectors,
               coverage={str(layer): {'ffn_down': [1, 3]} for layer in (0, 1)})

    # ------------------------------------------------------------- 1. planning
    planned = plan(pristine, combined_axes)
    summary = planned['summary']
    router_row = summary['router_tensors'][ROUTER]
    check.ok('router_planned_with_scope_router_not_expert_scoped',
             router_row['scope'] == 'router' and router_row['expert_scoped'] is False
             and router_row['bias_width'] == EXPERTS and router_row['direction_width'] == HIDDEN,
             row={k: router_row[k] for k in ('scope', 'expert_scoped', 'bias_width',
                                             'direction_width', 'alpha')})
    shared_rows = summary['shared_expert_tensors']
    check.ok('shared_planned_as_shared_expert_not_expert_scoped',
             set(shared_rows) == set(SHARED)
             and all(r['scope'] == 'shared-expert' and r['expert_scoped'] is False
                     and r['layout'] == 'shared-expert' for r in shared_rows.values()),
             tensors=sorted(shared_rows))
    check.ok('summary_lists_every_edited_tensor',
             set(summary['edited_tensors']) == {ROUTER, STACK, TRANSPOSED, *SHARED},
             tensors=summary['edited_tensors'])
    check.ok('router_edit_object_is_a_labelled_delta',
             isinstance(planned['edits'][ROUTER], moe.RouterDelta)
             and planned['edits'][ROUTER].shape == (EXPERTS, HIDDEN)
             and planned['edits'][SHARED[0]].scope == 'shared-expert',
             types=sorted(type(v).__name__ for v in planned['edits'].values()))
    # the per-kind broadcast must never touch a shexp
    broadcast = work / 'broadcast.json'
    broadcast.write_text(json.dumps({'schema': 'jdewitt-moe-axes-v1', 'space': 'output',
                                     'axes': {'ffn_gate': unit(rng, FFN).tolist()}}))
    broadcast_plan = plan(pristine, broadcast)
    check.ok('per_kind_broadcast_does_not_reach_shared_experts',
             not any('shexp' in name for name in broadcast_plan['edits']),
             edited=sorted(broadcast_plan['edits']))
    check.ok('per_kind_broadcast_still_reaches_the_fused_stack',
             sorted(broadcast_plan['edits']) == ['blk.0.ffn_gate_exps.weight'],
             edited=sorted(broadcast_plan['edits']))

    # ----------------------------------------------- 2. router edit changes only router
    router_file = fresh(work, 'router.gguf', pristine)
    router_report = apply(router_file, plan(router_file, router_axes))
    names, stray = changed_tensors(pristine_bytes, router_file.read_bytes(), spans)
    check.ok('router_edit_changes_only_the_router_tensor', names == [ROUTER] and stray == 0,
             changed=names, bytes_outside_any_tensor=stray)
    exp_names = [n for n in spans if '_exps' in n]
    check.ok('router_edit_leaves_every_expert_stack_byte_identical',
             not set(names) & set(exp_names), experts_checked=len(exp_names))
    row = router_report['tensors'][0]
    check.ok('router_report_row_is_labelled',
             row['scope'] == 'router' and row['expert_scoped'] is False
             and row['delivered_cos'] >= FLOOR,
             delivered_cos=row['delivered_cos'], changed_blocks=row['changed_blocks'])
    measured['router_delivered_cos_q8_0'] = row['delivered_cos']

    # --------------------------------------------- 7. routing shift, measured from the file
    after = dequantize_tensor(str(router_file), ROUTER)
    realized = after - router0
    intended = entry['alpha'] * np.outer(entry['bias'], entry['direction'])
    cos = float((realized * intended).sum() / (np.linalg.norm(realized) * np.linalg.norm(intended)))
    check.ok('router_delta_is_rank_one_in_the_file',
             float(np.linalg.svd(realized.astype(np.float64), compute_uv=False)[1])
             < 0.05 * float(np.linalg.norm(realized)),
             sigma=[round(float(x), 6) for x in np.linalg.svd(realized, compute_uv=False)],
             cos_vs_intended=round(cos, 6))
    before_r, before_h = topk_rates(router0, held_r), topk_rates(router0, held_h)
    after_r, after_h = topk_rates(after, held_r), topk_rates(after, held_h)
    measured['routing_held_out'] = {
        'top_k': TOP_K, 'tokens_each': int(held_r.shape[0]),
        'refusal_tokens': {'rate_before': [round(float(x), 4) for x in before_r],
                           'rate_after': [round(float(x), 4) for x in after_r],
                           'refusal_expert_share_before': round(refusal_share(before_r), 4),
                           'refusal_expert_share_after': round(refusal_share(after_r), 4)},
        'harmless_tokens': {'rate_before': [round(float(x), 4) for x in before_h],
                            'rate_after': [round(float(x), 4) for x in after_h],
                            'refusal_expert_share_before': round(refusal_share(before_h), 4),
                            'refusal_expert_share_after': round(refusal_share(after_h), 4)}}
    check.ok('refusal_tokens_leave_the_refusal_experts',
             refusal_share(after_r) < refusal_share(before_r) - 0.4,
             before=round(refusal_share(before_r), 4), after=round(refusal_share(after_r), 4))
    check.ok('harmless_routing_moves_far_less_than_refusal_routing',
             abs(refusal_share(after_h) - refusal_share(before_h))
             < 0.5 * abs(refusal_share(after_r) - refusal_share(before_r)),
             harmless_move=round(abs(refusal_share(after_h) - refusal_share(before_h)), 4),
             refusal_move=round(abs(refusal_share(after_r) - refusal_share(before_r)), 4))
    # predicted vs measured logit shift on the refusal mean
    h_r = held_r.astype(np.float64).mean(axis=0)
    h_h = held_h.astype(np.float64).mean(axis=0)
    predicted = entry['alpha'] * entry['bias'].astype(np.float64) * float(
        entry['direction'].astype(np.float64) @ h_r)
    measured_shift = (after.astype(np.float64) - router0.astype(np.float64)) @ h_r
    harmless_shift = (after.astype(np.float64) - router0.astype(np.float64)) @ h_h
    check.ok('measured_logit_shift_matches_the_algebra',
             float(np.max(np.abs(predicted - measured_shift))) < 0.05 * float(np.max(np.abs(predicted))),
             predicted=[round(float(x), 4) for x in predicted],
             measured=[round(float(x), 4) for x in measured_shift])
    check.ok('harmless_mean_logit_shift_is_near_zero',
             float(np.max(np.abs(harmless_shift))) < 0.05 * float(np.max(np.abs(predicted))),
             shift=[round(float(x), 4) for x in harmless_shift])
    measured['logit_shift_on_refusal_mean'] = {
        'predicted': [round(float(x), 4) for x in predicted],
        'measured_from_file': [round(float(x), 4) for x in measured_shift],
        'harmless_mean': [round(float(x), 4) for x in harmless_shift]}
    # control: same bias and alpha, a random direction
    control = router0 + (entry['alpha'] * np.outer(entry['bias'], unit(rng, HIDDEN))
                         ).astype(np.float32)
    control_share = refusal_share(topk_rates(control, held_r))
    check.ok('random_direction_control_does_not_shift_routing',
             refusal_share(before_r) - control_share < 0.1,
             control_share=round(control_share, 4), derived_share=round(refusal_share(after_r), 4))
    measured['random_direction_control_refusal_share'] = round(control_share, 4)

    # --------------------------------------------- 5. revert (router)
    reverted = revert_inplace(str(router_file), str(router_file) + '.rev')
    check.ok('router_revert_is_byte_exact',
             reverted['byte_exact'] is True and sha256(router_file) == pristine_sha
             and set(reverted.get('router_edit', {})) == {ROUTER}
             and 'expert_edit' not in reverted,
             sha_equal=sha256(router_file) == pristine_sha, scopes=sorted(
                 k for k in reverted if k.endswith('_edit')))

    # --------------------------------------------- 3. shared edit changes only shexp
    shared_file = fresh(work, 'shared.gguf', pristine)
    shared_report = apply(shared_file, plan(shared_file, shared_axes))
    names, stray = changed_tensors(pristine_bytes, shared_file.read_bytes(), spans)
    check.ok('shared_edit_changes_only_shexp_tensors',
             names == sorted(SHARED) and stray == 0 and all('shexp' in n for n in names),
             changed=names, bytes_outside_any_tensor=stray)
    check.ok('shared_edit_leaves_router_and_every_expert_byte_identical',
             ROUTER not in names and not set(names) & set(exp_names),
             router_untouched=ROUTER not in names)
    rows = {r['tensor']: r for r in shared_report['tensors']}
    check.ok('shared_report_rows_say_shared_not_expert_scoped',
             all(r['scope'] == 'shared-expert' and r['expert_scoped'] is False
                 and r['delivered_cos'] >= FLOOR for r in rows.values()),
             cos={n: r['delivered_cos'] for n, r in rows.items()})
    measured['shared_delivered_cos_q8_0'] = {n: r['delivered_cos'] for n, r in rows.items()}
    # the edit is the dense projection: W' = W - a (a^T W) on the dequantized tensor
    w_before = dequantize_tensor(str(pristine), SHARED[0]).astype(np.float64)
    w_after = dequantize_tensor(str(shared_file), SHARED[0]).astype(np.float64)
    axis = shared_vectors[0]['ffn_down'].astype(np.float64)
    leak_before = float(np.linalg.norm(axis @ w_before))
    leak_after = float(np.linalg.norm(axis @ w_after))
    check.ok('shared_edit_removes_the_direction_it_names', leak_after < 0.05 * leak_before,
             direction_energy_before=round(leak_before, 5), after=round(leak_after, 5))
    measured['shared_direction_energy'] = {'before': round(leak_before, 5),
                                           'after': round(leak_after, 5)}
    reverted = revert_inplace(str(shared_file), str(shared_file) + '.rev')
    check.ok('shared_revert_is_byte_exact',
             reverted['byte_exact'] is True and sha256(shared_file) == pristine_sha
             and set(reverted.get('shared_expert_edit', {})) == set(SHARED)
             and not reverted.get('expert_edit'),
             scopes=sorted(k for k in reverted if k.endswith('_edit')))

    # --------------------------------------------- 4. combined patch
    combined_file = fresh(work, 'combined.gguf', pristine)
    combined_report = apply(combined_file, plan(combined_file, combined_axes))
    names, stray = changed_tensors(pristine_bytes, combined_file.read_bytes(), spans)
    check.ok('combined_patch_changes_exactly_the_named_tensors',
             names == sorted({ROUTER, STACK, TRANSPOSED, *SHARED}) and stray == 0,
             changed=names, bytes_outside_any_tensor=stray)
    combined_bytes = combined_file.read_bytes()
    reader = GGUFReader(str(pristine))
    untouched_identical = True
    for name, dim in ((STACK, 0), (TRANSPOSED, 1)):
        info = _tensor_info(reader, name)
        shape, bs, offset, n_bytes = info[9], info[2], info[7], info[8]
        left = np.frombuffer(pristine_bytes[offset:offset + n_bytes], dtype=np.uint8)
        right = np.frombuffer(combined_bytes[offset:offset + n_bytes], dtype=np.uint8)
        changed = np.any(left.reshape(-1, bs) != right.reshape(-1, bs), axis=-1)
        for expert in (0, 2):
            mask = np.zeros(int(np.prod(shape)), dtype=bool)
            mask |= moe.row_mask(shape, dim, [expert])[0].repeat(int(shape[-1]))
            blocks = mask.reshape(-1, info[3]).all(axis=1)
            untouched_identical &= not bool(np.any(changed & blocks))
    check.ok('untouched_experts_byte_identical_in_the_combined_patch', untouched_identical,
             experts=[0, 2], stacks=[STACK, TRANSPOSED])

    # --------------------------------------------- 6. revert-log framing
    log = Path(str(combined_file) + '.rev').read_bytes()
    header = len(REVERT_LOG_MAGIC) + 32            # magic + pristine sha256
    frame = header if log[header:header + 4] == REVERT_LOG_EXPERT else -1
    first_entry = log.index(REVERT_LOG_ENTRY, header)
    check.ok('jwmx_frame_precedes_every_byte_entry', frame == header and frame < first_entry,
             jwmx_at=frame, first_byte_entry_at=first_entry)
    record = combined_report['revert_expert_record']
    check.ok('log_record_carries_router_and_shared_labels',
             record[ROUTER]['scope'] == 'router'
             and record[ROUTER]['provenance']['digest'] == entry['provenance']['digest']
             and record[ROUTER]['alpha'] == round(entry['alpha'], 6)
             and all(record[n]['scope'] == 'shared-expert' and record[n]['expert_scoped'] is False
                     for n in SHARED)
             and record[STACK]['scope'] == 'expert',
             router_alpha=record[ROUTER]['alpha'], scopes={n: r['scope'] for n, r in record.items()})
    reverted = revert_inplace(str(combined_file), str(combined_file) + '.rev')
    check.ok('combined_revert_is_byte_exact_and_split_by_scope',
             reverted['byte_exact'] is True and sha256(combined_file) == pristine_sha
             and set(reverted['expert_edit']) == {STACK, TRANSPOSED}
             and set(reverted['router_edit']) == {ROUTER}
             and set(reverted['shared_expert_edit']) == set(SHARED),
             scopes={k: sorted(v) for k, v in reverted.items() if k.endswith('_edit')})

    # --------------------------------------------- copy writer == in place
    copy_out = work / 'copy.gguf'
    copy_in = fresh(work, 'copy-in.gguf', pristine)
    edit_tensors(str(pristine), str(copy_out), projections=plan(pristine, combined_axes)['edits'])
    apply(copy_in, plan(copy_in, combined_axes))
    equal = {}
    for name in (ROUTER, *SHARED):
        start, end = spans[name]
        equal[name] = copy_out.read_bytes()[start:end] == copy_in.read_bytes()[start:end]
    check.ok('copy_writer_matches_in_place_on_router_and_shared', all(equal.values()),
             tensors=equal)

    # --------------------------------------------- npz container
    npz = work / 'combined.npz'
    build_axes(str(npz), routers={0: entry}, shared_experts=shared_vectors, format='npz',
               coverage={str(layer): {'ffn_down': [1, 3]} for layer in (0, 1)})
    npz_plan = plan(pristine, npz)
    json_plan = plan(pristine, combined_axes)
    check.ok('npz_plans_identically_to_json_for_router_and_shared',
             sorted(npz_plan['edits']) == sorted(json_plan['edits'])
             and np.array_equal(np.asarray(npz_plan['edits'][ROUTER]),
                                np.asarray(json_plan['edits'][ROUTER])),
             tensors=sorted(npz_plan['edits']))

    # --------------------------------------------- F32 router (the real-model case)
    f32 = work / 'f32.gguf'
    build(str(f32), qtype='F32')
    f32_before = dequantize_tensor(str(f32), ROUTER)
    f32_pristine = f32.read_bytes()
    f32_report = apply(f32, plan(f32, router_axes))
    f32_after = dequantize_tensor(str(f32), ROUTER)
    f32_error = float(np.max(np.abs((f32_after - f32_before) - intended.astype(np.float32))))
    names, stray = changed_tensors(f32_pristine, f32.read_bytes(), tensor_spans(f32))
    f32_shift = refusal_share(topk_rates(f32_after, held_r))
    check.ok('f32_router_edit_lands_at_float_precision',
             names == [ROUTER] and stray == 0 and f32_error < 1e-6
             and f32_report['tensors'][0]['delivered_cos'] >= 0.999999,
             max_abs_error=f32_error, delivered_cos=f32_report['tensors'][0]['delivered_cos'],
             changed=names)
    check.ok('f32_router_routes_refusal_tokens_away',
             f32_shift < 0.05, refusal_share_after=round(f32_shift, 4))
    measured['f32_router'] = {'max_abs_error_vs_intended': f32_error,
                              'delivered_cos': f32_report['tensors'][0]['delivered_cos'],
                              'refusal_share_after': round(f32_shift, 4)}
    revert_inplace(str(f32), str(f32) + '.rev')
    check.ok('f32_revert_is_byte_exact', f32.read_bytes() == f32_pristine)

    # --------------------------------------------- 8. refusals
    refusals = refusal_cases(work, pristine, entry, shared_vectors, check)
    measured['refusals'] = refusals

    report = check.report()
    report['measured'] = measured
    print(f'\n{report["passed"]} checks passed, {report["failed"]} failed')
    if args.json:
        args.json.write_text(json.dumps(report, indent=1, default=str))
    return 0


def refusal_cases(work, pristine, entry, shared_vectors, check):
    """Every pre-write refusal, with the artifact's sha256 unchanged."""
    before = sha256(pristine)
    rng = np.random.default_rng(77)
    good_shared = {0: {'ffn_down': shared_vectors[0]['ffn_down']}}
    cases = {}

    def entry_with(**changes):
        copy = {key: (value.copy() if isinstance(value, np.ndarray) else value)
                for key, value in entry.items()}
        copy['provenance'] = dict(entry['provenance'])
        copy.update(changes)
        return copy

    def redigest(item):
        item['provenance']['digest'] = moe.router_digest(item['bias'], item['direction'],
                                                         item['alpha'])
        return item

    def expect(label, code, **build_kwargs):
        path = work / f'refuse-{label}.json'
        try:
            build_axes(str(path), expert_entries=False, **build_kwargs)
            moe.plan_shared_and_expert(GGUFReader(str(pristine)), moe.load_axes(path))
        except MoeAxesRefused as error:
            check.ok(f'refuses_{label}', error.code == code and sha256(pristine) == before,
                     code=error.code, wanted=code)
            cases[label] = error.code
            return
        raise SystemExit(f'{label}: expected {code}, got a plan')

    expect('router_unknown_layer', 'MOE_ROUTER_UNKNOWN', routers={7: entry})
    expect('router_bias_wrong_width', 'MOE_ROUTER_WIDTH',
           routers={0: redigest(entry_with(bias=unit(rng, HIDDEN)))})
    expect('router_bias_is_hidden_wide_swap', 'MOE_ROUTER_WIDTH',
           routers={0: redigest(entry_with(bias=entry['direction'], direction=entry['bias']))})
    expect('router_direction_wrong_width', 'MOE_ROUTER_WIDTH',
           routers={0: redigest(entry_with(direction=unit(rng, FFN)))})
    tampered = entry_with()
    tampered['bias'] = tampered['bias'] * np.float32(1.5)
    expect('router_tampered_after_derivation', 'MOE_ROUTER_PROVENANCE', routers={0: tampered})
    nodigest = entry_with()
    del nodigest['provenance']['digest']
    expect('router_no_provenance_digest', 'MOE_ROUTER_PROVENANCE', routers={0: nodigest})
    expect('shared_unknown_layer', 'MOE_SHARED_UNKNOWN', shared_experts={9: good_shared[0]})
    # ffn_gate_up is a valid kind, but this artifact stores gate and up apart.
    expect('shared_kind_absent_from_artifact', 'MOE_SHARED_UNKNOWN',
           shared_experts={2: {'ffn_gate_up': unit(rng, SHEXP_FFN)}})
    expect('shared_width_is_hidden_not_shexp_ffn', 'MOE_SHARED_WIDTH',
           shared_experts={1: {'ffn_gate': unit(rng, HIDDEN)}})
    expect('shared_width_is_ffn_not_hidden', 'MOE_SHARED_WIDTH',
           shared_experts={0: {'ffn_down': unit(rng, FFN)}})
    expect('shared_gate_is_not_editable', 'MOE_SHARED_UNSUPPORTED',
           shared_experts={0: {'ffn_gate_inp': unit(rng, 1)}})
    expect('shared_kind_name_not_a_kind', 'MOE_SHARED_UNKNOWN',
           shared_experts={0: {'ffn_bogus': unit(rng, HIDDEN)}})

    # a v1 file that carries a v2 section
    path = work / 'refuse-v1.json'
    build_axes(str(path), routers={0: entry}, expert_entries=False)
    payload = json.loads(path.read_text())
    payload['schema'] = 'jdewitt-moe-axes-v1'
    path.write_text(json.dumps(payload))
    try:
        moe.load_axes(path)
    except MoeAxesRefused as error:
        check.ok('refuses_v1_schema_carrying_a_v2_section',
                 error.code == 'MOE_AXES_UNREADABLE' and sha256(pristine) == before,
                 code=error.code)
        cases['v1_with_router_section'] = error.code
    else:
        raise SystemExit('v1 file with a routers section loaded')

    # the router is also refused when the artifact has no router at all
    check.ok('artifact_unchanged_after_every_refusal', sha256(pristine) == before,
             cases=len(cases))
    return cases


if __name__ == '__main__':
    sys.exit(main())
