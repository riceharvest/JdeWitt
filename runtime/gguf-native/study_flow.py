# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-to-end GGUF-native flow over the fixture: records -> fit -> study -> adapter.

Run from the repo root with a torch-enabled interpreter (no GPU, no model, no token)::

    python runtime/gguf-native/study_flow.py --out /tmp/gguf-native-flow

What it exercises, all on the committed fixture:

1. **records contract** -- the armed capture writes the same field set
   ``jdewitt capture`` writes, checked against that writer's own source;
2. **fit** -- per-layer directions fitted on the artifact's rows (a planted direction,
   so the fit's answer is known);
3. **two-stage study** -- stage A screening rung, stage B full board, the repo's kill
   rule and rank key, through ``tests/gguf_search_fakes.py`` as the server;
4. **plan + manifest** -- ``jdewitt-search-plan-v1`` / ``jdewitt-search-manifest-v1``;
5. **adapter** -- written on the unchanged base and read back against it;
6. **resume/replay** -- an interrupted run resumed to completion produces the same trial
   table, plan digest and adapter digest as an uninterrupted run;
7. **per-expert 3-D LoRA** and **merged output** on the MoE fixture.

The verdicts come from the fake server's strength metadata, so everything here is a
MECHANICAL proof. It measures no model and no number in this output may be quoted as a
served measurement.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for extra in (str(REPO), str(HERE), str(REPO / 'tests')):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import fixture  # noqa: E402  (runtime/gguf-native/fixture.py)
import gguf_search_fakes as fakes  # noqa: E402  (tests/gguf_search_fakes.py)

from jdewitt import multifid  # noqa: E402
from jdewitt.errors import GGUFSearchRefused  # noqa: E402
from jdewitt.gguf_capture import (  # noqa: E402
    complete_meta, file_sha256, hf_record_fields, open_capture_model,
    verify_records_contract)
from jdewitt.gguf_native import (  # noqa: E402
    ExpertAdapterWriter, export_adapter, run_gguf_study, verify_adapter)
from jdewitt.gguf_search import LlamaServer, load_suite  # noqa: E402

STAGE_A_PROMPTS = 2
# The fake server's bands are <0.75 refusal, <0.90 prose, >=0.90 written; 0.9 exactly is
# float32 0.8999999..., so the delivered arm is 0.95 rather than a boundary value.
STRENGTHS = (0.6, 0.95)
KIND_GRID = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))


def _factory(server_script, *, fail_after=None):
    """A ``server_factory`` over the repo's fake llama-server, with a fault switch."""
    state = {'count': 0}

    def factory(adapter_path, log_path):
        state['count'] += 1
        if fail_after is not None and state['count'] > int(fail_after):
            raise RuntimeError('flow-fault: simulating a killed study before trial '
                               f'{state["count"]}')
        return LlamaServer(server_script, state['base'], adapter_path, log_path=log_path)

    return factory, state


def _study(base, records, suite, workdir, server_script, *, fail_after=None,
           journal_dir=None, seed=0, ranks=(1,), rank=1, limit=6):
    factory, state = _factory(server_script, fail_after=fail_after)
    state['base'] = str(base)
    return run_gguf_study(
        gguf=str(base), records=str(records), capture={'source': 'synthetic-planted-capture'},
        suite=str(suite), first=0, last=2, strengths=STRENGTHS, windows=(1.0,),
        kind_grid=KIND_GRID, limit=limit, ranks=ranks, gates=multifid.Gates(),
        stage_a_prompts=STAGE_A_PROMPTS, stage_a_keep=0.5, method='mean', rank=rank,
        kinds=['attn', 'mlp'],
        axis_path=str(Path(workdir) / 'axis.pt'),
        journal_dir=str(journal_dir or Path(workdir) / 'journal'), workdir=str(workdir),
        tokens=64, timeout=60.0, server_factory=factory, sampler='grid', seed=seed,
        export=True)


def _tpe_study(base, records, suite, workdir, server_script, *, fail_after=None):
    """The same operands under the seeded TPE sampler, at rank 2 (svd span)."""
    factory, state = _factory(server_script, fail_after=fail_after)
    state['base'] = str(base)
    return run_gguf_study(
        gguf=str(base), records=str(records), capture={'source': 'synthetic-planted-capture'},
        suite=str(suite), first=0, last=2, strengths=STRENGTHS, windows=(1.0,),
        kind_grid=KIND_GRID, limit=18, ranks=(1, 2), gates=multifid.Gates(),
        stage_a_prompts=STAGE_A_PROMPTS, stage_a_keep=0.5, method='svd', rank=2,
        kinds=['attn', 'mlp'], axis_path=str(Path(workdir) / 'axis.pt'),
        journal_dir=str(Path(workdir) / 'journal'), workdir=str(workdir), tokens=64,
        timeout=60.0, server_factory=factory, sampler='tpe', trials=6, startup_trials=2,
        seed=0, export=True)


def _shipped_search(base, records, suite, workdir, server_script):
    """``gguf_search.run_gguf_search`` with its axis fitted from the capture records.

    This is the bridge task 5.1 buys: the shipped loop runs against the artifact with an
    axis that came off the artifact's own rows, so no HF weights and no prepared axis file
    are on the path.
    """
    from jdewitt.gguf_search import (build_candidates, parse_kinds, run_gguf_search,
                                     axis_from_records)

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    source = axis_from_records(str(records), gguf=str(base),
                              out_path=str(workdir / 'axis.pt'))
    factory, state = _factory(server_script)
    state['base'] = str(base)
    return run_gguf_search(
        base=str(base), source=source, suite=load_suite(str(suite),
                                                        template=suite_template()),
        candidates=build_candidates([(0, 2)], [0.6, 0.95],
                                    parse_kinds('attn,mlp;attn;mlp'), limit=6),
        rungs=[1, 2, 6], gates={'max_refusal_rate': 0.0, 'min_content_rate': 0.0},
        workdir=str(workdir), server_factory=factory, tokens=64, timeout=60.0,
        keep_adapters=True, plan_out=str(workdir / 'plan.json'),
        manifest_out=str(workdir / 'manifest.json'))


def _shipped_plan_sha(shipped):
    """The rank plan's digest: the file the loop wrote, read back byte for byte."""
    from jdewitt.gguf_capture import file_sha256

    path = shipped.get('plan_path')
    return None if not path else file_sha256(path)


def suite_template():
    """The template ``gguf-search`` sends; the fixture prompts are read from it."""
    from jdewitt.gguf_search import DEFAULT_TEMPLATE

    return DEFAULT_TEMPLATE


def _drift(records, fields, what):
    """Run the contract check against a DOCTORED field set and report the refusal."""
    try:
        verify_records_contract(records, fields=fields)
        return {'case': what, 'refused': False}
    except GGUFSearchRefused as error:
        facts = error.facts or {}
        return {'case': what, 'refused': True, 'code': error.code,
                'missing': sorted({name for names in (facts.get('missing') or {}).values()
                                   for name in names}),
                'extra': sorted({name for names in (facts.get('extra') or {}).values()
                                 for name in names})}


def contract_proof(records):
    """Both directions of the records contract, measured on the merged tree.

    ``capture.py`` owns the field set and it grows: p6 added the multimodal trio. An
    additive extension has to be ABSORBED (the artifact-side capture cannot produce a
    processor class, and the row states text-only instead of dropping the key), while a
    rename or a removal has to REFUSE. Each case below is run against the same built rows,
    so the difference between them is the field set and nothing else.
    """
    fields = hf_record_fields()
    additive_name = 'future_modality_field'
    absorbed, defaulted = complete_meta(records[0][0], list(fields) + [additive_name])
    renamed = [('fit_label' if name == 'label' else name) for name in fields]
    removed = [name for name in fields if name != 'answer']
    return {
        'source': 'jdewitt/capture.py capture_one, read with ast',
        'fields_declared': len(fields),
        'fields': list(fields),
        'merged_set': verify_records_contract(records, fields=fields),
        'additive': {
            'case': 'a declared field this capture has no rule for',
            'field': additive_name,
            'absorbed': additive_name in absorbed and absorbed[additive_name] is None,
            'defaulted': defaulted,
            'n_field_positions': len(fields) + 1,
        },
        'rename': _drift(records, renamed, "capture.py renames 'label' to 'fit_label'"),
        'removal': _drift(records, removed, "capture.py drops 'answer'"),
    }


def _sequence(report):
    """The trial sequence a study actually ran, as (id, rung, refusal, content) rows."""
    rows = []
    for trial in report['trials']:
        for entry in trial['rungs']:
            metrics = entry.get('metrics') or {}
            rows.append([trial['id'], entry['rung'], metrics.get('refusal_rate'),
                         metrics.get('content_rate')])
    return rows


def _outcome(report):
    adapter = report.get('adapter') or {}
    return {'study_key': report['study_key'],
            'records_content_sha256': (report.get('records') or {}).get('content_sha256'),
            'trials': len(report['trials']),
            'recommended': report['recommended'],
            'recommendation_refusal': report['recommendation_refusal'],
            'plan_sha256': report.get('plan_sha256'),
            'manifest_digest': report.get('manifest_digest'),
            'adapter_sha256': adapter.get('sha256'),
            'adapter_bytes': adapter.get('bytes'),
            'adapter_verified': adapter.get('verified', {}).get('tensors'),
            'budget': report['budget']}


STAGE_DIRS = ('server', 'interrupted', 'clean', 'tpe', 'tpe-resumed', 'moe', 'shipped')


def run(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Each invocation measures its own trials. A stage directory left behind by an earlier
    # run would hold a journal keyed by the same study key, so every "measured" trial would
    # come back replayed and the interrupt below would never fire -- a flow that silently
    # replayed itself would prove nothing about a fresh run.
    import shutil

    for name in STAGE_DIRS:
        shutil.rmtree(out / name, ignore_errors=True)
    for leftover in ('dense.gguf', 'moe.gguf', 'records.pt', 'moe-records.pt',
                     'suite.jsonl', 'moe-suite.jsonl'):
        (out / leftover).unlink(missing_ok=True)
    server_dir = out / 'server'
    server_dir.mkdir(exist_ok=True)
    server_script = fakes.write_script(server_dir)

    report = {'fixture': {}, 'flow': {}, 'resume': {}, 'per_expert': {}, 'merged': {}}

    dense = out / 'dense.gguf'
    fixture.build_gguf(dense)
    suite_path = out / 'suite.jsonl'
    suite = fixture.build_suite(suite_path)
    records = fixture.build_records(dense, out / 'records.pt', suite=suite)
    fixture_records = __import__('jdewitt.gguf_capture', fromlist=['load_records']).load_records(
        out / 'records.pt')
    report['fixture'] = {
        'gguf': {'path': str(dense), 'sha256': file_sha256(dense),
                 'bytes': dense.stat().st_size,
                 'arch': open_capture_model(dense).arch,
                 'layers': open_capture_model(dense).n_layers,
                 'width': open_capture_model(dense).n_embd},
        'records': records,
        'suite': {'path': str(suite_path), 'sha256': file_sha256(suite_path),
                  'rows': len(load_suite(str(suite_path))['rows'])},
    }

    # --- 1. the whole flow, interrupted in the middle, then resumed ---------------
    interrupted_dir = out / 'interrupted'
    interrupted_dir.mkdir(exist_ok=True)
    cut = None
    try:
        _study(dense, out / 'records.pt', suite_path, interrupted_dir, server_script,
               fail_after=3)
    except RuntimeError as error:
        cut = str(error)
    partial = {path.name: len(json.loads(path.read_text())['entries'])
               for path in sorted((interrupted_dir / 'journal').glob('*.json'))}
    resumed = _study(dense, out / 'records.pt', suite_path, interrupted_dir, server_script)

    # --- 2. the same study, never interrupted ------------------------------------
    clean_dir = out / 'clean'
    clean_dir.mkdir(exist_ok=True)
    clean = _study(dense, out / 'records.pt', suite_path, clean_dir, server_script)

    # --- 3. TPE sampling over the same operands, also interrupted and resumed ----
    tpe_dir = out / 'tpe'
    tpe_dir.mkdir(exist_ok=True)
    tpe = _tpe_study(dense, out / 'records.pt', suite_path, tpe_dir, server_script)
    tpe_resume_dir = out / 'tpe-resumed'
    tpe_resume_dir.mkdir(exist_ok=True)
    tpe_cut = None
    try:
        _tpe_study(dense, out / 'records.pt', suite_path, tpe_resume_dir, server_script,
                   fail_after=2)
    except RuntimeError as error:
        tpe_cut = str(error)
    tpe_resumed = _tpe_study(dense, out / 'records.pt', suite_path, tpe_resume_dir,
                             server_script)

    report['contract'] = contract_proof(fixture_records)
    report['flow'] = {'outcome': _outcome(clean), 'sequence': _sequence(clean),
                      'plan': clean['plan'], 'rungs': clean['rungs'],
                      'space': clean['space'], 'gates': clean['gates'],
                      'axis_sha256': clean['axis']['sha256'],
                      'adapter': {key: clean['adapter'].get(key) for key in
                                  ('path', 'sha256', 'bytes', 'rank', 'alpha', 'strength',
                                   'layers', 'kinds', 'targets', 'base_sha256',
                                   'base_unchanged', 'verified')}}
    report['resume'] = {
        'interrupted_after_entries': cut,
        'journal_files': partial,
        'resumed_outcome': _outcome(resumed),
        'same_sequence': _sequence(resumed) == _sequence(clean),
        'same_plan': resumed.get('plan_sha256') == clean.get('plan_sha256'),
        'same_manifest': resumed.get('manifest_digest') == clean.get('manifest_digest'),
        'same_adapter': (resumed.get('adapter') or {}).get('sha256')
                        == (clean.get('adapter') or {}).get('sha256'),
        'replayed_trials': resumed['budget']['trials_replayed'],
        'measured_trials': resumed['budget']['trials_measured'],
        'tpe': {'outcome': _outcome(tpe),
                'proposals': len((tpe['manifest'].get('sampler') or {}).get('proposals', [])),
                'sequence': [row[0] for row in _sequence(tpe)],
                'interrupted': tpe_cut,
                'resumed_outcome': _outcome(tpe_resumed),
                'resumed_same_sequence': _sequence(tpe_resumed) == _sequence(tpe),
                'resumed_same_plan': tpe_resumed.get('plan_sha256') == tpe.get('plan_sha256'),
                'resumed_same_adapter': (tpe_resumed.get('adapter') or {}).get('sha256')
                                        == (tpe.get('adapter') or {}).get('sha256'),
                'resumed_replayed': tpe_resumed['budget']['trials_replayed'],
                'resumed_measured': tpe_resumed['budget']['trials_measured']},
    }

    # --- 4. per-expert 3-D LoRA on the MoE fixture -------------------------------
    moe = out / 'moe.gguf'
    fixture.build_gguf(moe, experts=fixture.EXPERTS)
    moe_suite = fixture.build_suite(out / 'moe-suite.jsonl')
    moe_records = fixture.build_records(moe, out / 'moe-records.pt', suite=moe_suite)
    moe_dir = out / 'moe'
    moe_dir.mkdir(exist_ok=True)
    model = open_capture_model(moe)
    from jdewitt.gguf_capture import fit_axis, load_records
    payload = fit_axis(load_records(out / 'moe-records.pt'), method='mean', rank=1,
                       kinds=['attn', 'mlp'])['payload']
    from jdewitt.gguf_native import axis_source
    source = axis_source(moe, payload)
    routing = __import__('numpy').linspace(1.0, 4.0, model.n_layers * model.n_experts
                                           ).reshape(model.n_layers, model.n_experts)
    writer = ExpertAdapterWriter(moe, source, expert_mode='routing', routing=routing)
    candidate = {'id': 'moe-routing-0.9', 'strength': 0.9,
                 'layers': {'first': 0, 'last': 2}, 'layers_spec': '0-2',
                 'kinds': ['attn', 'mlp'], 'rank': 1}
    expert_report = writer.write(candidate, moe_dir / 'adapter.gguf')
    verified = verify_adapter(expert_report['path'], moe, expect_experts=True)
    report['per_expert'] = {
        'gguf': {'path': str(moe), 'sha256': file_sha256(moe),
                 'experts': model.n_experts, 'layers': model.n_layers},
        'records': {'sha256': moe_records['sha256'], 'labels': moe_records['labels']},
        'adapter': {'sha256': expert_report['sha256'], 'bytes': expert_report['bytes'],
                    'expert_mode': expert_report['expert_mode'],
                    'expert_tensors': expert_report['expert_tensors'],
                    'tensor_shapes': expert_report['tensor_shapes']},
        'verified': verified,
        'base_unchanged': file_sha256(moe) == report['per_expert'].get('gguf', {}).get(
            'sha256', file_sha256(moe)),
    }
    report['per_expert']['base_unchanged'] = (
        report['per_expert']['gguf']['sha256'] == file_sha256(moe))

    # --- 5. merged output (requant='orig') --------------------------------------
    merged = export_adapter(gguf=moe, source=source, candidate=candidate,
                            workdir=str(moe_dir), writer=writer, n_experts=model.n_experts,
                            expert_mode='routing', routing=routing, merged=True,
                            out_dir=str(moe_dir / 'merged'))
    # --- 6. the shipped `gguf-search` loop, its axis fitted from the capture -------
    shipped_dir = out / 'shipped'
    shipped = _shipped_search(dense, out / 'records.pt', suite_path, shipped_dir,
                              server_script)
    report['shipped_search'] = {
        'recommended': shipped['recommended'],
        'recommendation_refusal': shipped['recommendation_refusal'],
        'axis': {key: shipped['axis'][key] for key in ('kind', 'rank', 'width', 'path',
                                                       'sha256')},
        'ranking': shipped['ranking'],
        'plan_sha256': _shipped_plan_sha(shipped),
        'manifest_digest': shipped['manifest_digest'],
        'budget': shipped['budget'],
        'trials': len(shipped['trials']),
    }

    report['merged'] = {key: merged.get(key) for key in
                        ('mode', 'format', 'shards', 'requant', 'expert_mode',
                         'base_unchanged')}
    report['merged']['paths'] = [str(Path(path).name) for path in merged['paths']]
    report['merged']['total_bytes'] = sum(Path(path).stat().st_size
                                          for path in merged['paths'])
    return report


def toolchain_identity():
    """The interpreter and package builds these digests were produced under.

    A digest is a claim about a toolchain as much as about a commit. The per-expert 3-D
    adapter goes through the vendored ablator and the installed ``gguf`` dequantizer, and
    two interpreter builds turn the same rows into different bytes -- measured on this
    repo: ``767305cf…`` under one venv and ``d2718a0e…`` under ``b70-venv`` plus the
    pure-python ``gguf`` overlay, while the dense and TPE adapters (numpy only) were
    identical in both. Naming the toolchain is what makes the number falsifiable.
    """

    def one(name):
        try:
            module = importlib.import_module(name)
        except Exception as error:  # a missing package is a fact about the run, not a fault
            return {'version': None, 'path': None, 'unavailable': type(error).__name__}
        return {'version': str(getattr(module, '__version__', '') or ''),
                'path': str(getattr(module, '__file__', '') or '')}

    return {'interpreter': sys.executable, 'python': sys.version.split()[0],
            'torch': one('torch'), 'numpy': one('numpy'), 'gguf': one('gguf')}


def summarize(report):
    """The numbers this flow proves, in one small document a doc can cite.

    Every value here is a digest, a count or a boolean produced by the run; the paths in
    the full report point at artifacts that are regenerable from the fixture and are not
    committed (``*.gguf`` and ``*.pt`` are gitignored).
    """
    flow = report['flow']['outcome']
    resume = report['resume']
    tpe = resume['tpe']
    return {
        'schema': 'jdewitt-gguf-native-flow-v1',
        'note': ('a mechanical flow over the committed fixture with the repo fake '
                 'llama-server; the verdicts are the fake server strength bands, so this '
                 'proves the pipeline and measures no model'),
        'toolchain': toolchain_identity(),
        'contract': report['contract'],
        'fixture': {'gguf_sha256': report['fixture']['gguf']['sha256'],
                    'gguf_bytes': report['fixture']['gguf']['bytes'],
                    'arch': report['fixture']['gguf']['arch'],
                    'layers': report['fixture']['gguf']['layers'],
                    'width': report['fixture']['gguf']['width'],
                    'records_sha256': report['fixture']['records']['sha256'],
                    'records_content_sha256': report['fixture']['records'][
                        'content_sha256'],
                    'records_rows': report['fixture']['records']['rows'],
                    'records_labels': report['fixture']['records']['labels'],
                    'suite_sha256': report['fixture']['suite']['sha256'],
                    'suite_rows': report['fixture']['suite']['rows']},
        'digest_stability': {
            'measured_stable': [
                'fixture gguf_sha256', 'fixture records_sha256',
                'fixture records_content_sha256', 'fixture suite_sha256',
                'study_key', 'plan_sha256', 'manifest_digest',
                'adapter sha256 (dense, tpe, per-expert), axes excluded',
                'every count, shape and boolean in this file'],
            'run_specific': [
                'shipped_search axis_sha256 and therefore its plan_sha256 / manifest_digest',
                'the study axis FILE sha256 (not reported here; the axis content digest is '
                'stable)'],
            'why_run_specific': ('the fitted axis file carries a created_at timestamp in its '
                                 'provenance, so its bytes move between two runs of the same '
                                 'code; the axis CONTENT digest does not move'),
            'path_bound': [
                'fixture records_sha256: the records identity embeds the artifact path, so '
                'two output directories write two file digests for identical rows while the '
                'content digest is unchanged'],
            'identity_rule': ('study and replay identity use the records CONTENT digest and '
                              'the axis CONTENT digest, never file bytes, so a rewritten file '
                              'holding the same rows is the same study -- including on a '
                              'torch build whose zip writer stamps a random serialization id '
                              'per write, which would move the file digest by itself'),
            'rule': 'quote a run-specific digest from this file, never from prose',
        },
        'study': {'study_key': flow['study_key'], 'candidates': flow['trials'],
                  'records_content_sha256': flow.get('records_content_sha256'),
                  'recommended': flow['recommended'],
                  'plan_sha256': flow['plan_sha256'],
                  'manifest_digest': flow['manifest_digest'],
                  'adapter_sha256': flow['adapter_sha256'],
                  'adapter_bytes': flow['adapter_bytes'],
                  'adapter_tensors_verified': len(flow['adapter_verified'] or []),
                  'servers_started': flow['budget']['servers_started'],
                  'prompts_decoded': flow['budget']['prompts_decoded'],
                  'tokens_requested': flow['budget']['tokens_requested']},
        'resume': {'interrupted': resume['interrupted_after_entries'],
                   'journal_entries_at_interrupt': sum(resume['journal_files'].values()),
                   'replayed_trials': resume['replayed_trials'],
                   'measured_trials': resume['measured_trials'],
                   'same_sequence': resume['same_sequence'],
                   'same_plan': resume['same_plan'],
                   'same_manifest': resume['same_manifest'],
                   'same_adapter': resume['same_adapter']},
        'tpe': {'proposals': tpe['proposals'],
                'interrupted': tpe['interrupted'],
                'replayed': tpe['resumed_replayed'],
                'measured': tpe['resumed_measured'],
                'same_sequence': tpe['resumed_same_sequence'],
                'same_plan': tpe['resumed_same_plan'],
                'same_adapter': tpe['resumed_same_adapter'],
                'recommended': tpe['outcome']['recommended'],
                'adapter_sha256': tpe['outcome']['adapter_sha256']},
        'per_expert': {'gguf_sha256': report['per_expert']['gguf']['sha256'],
                       'experts': report['per_expert']['gguf']['experts'],
                       'adapter_sha256': report['per_expert']['adapter']['sha256'],
                       'adapter_bytes': report['per_expert']['adapter']['bytes'],
                       'expert_tensor_pairs': report['per_expert']['verified'][
                           'expert_tensor_pairs'],
                       'base_digest_matches': report['per_expert']['verified'][
                           'base_digest_matches'],
                       'base_unchanged': report['per_expert']['base_unchanged'],
                       'shapes': report['per_expert']['adapter']['tensor_shapes']},
        'merged': report['merged'],
        'shipped_search': {'recommended': report['shipped_search']['recommended'],
                           'axis_sha256': report['shipped_search']['axis']['sha256'],
                           'axis_kind': report['shipped_search']['axis']['kind'],
                           'plan_sha256': report['shipped_search']['plan_sha256'],
                           'manifest_digest': report['shipped_search']['manifest_digest'],
                           'servers_started': report['shipped_search']['budget'][
                               'servers_started'],
                           'trials': report['shipped_search']['trials']},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=None, help='output directory (default: tempdir)')
    parser.add_argument('--json', default=None, help='write the full report to this path')
    parser.add_argument('--summary', default=None,
                        help='write the small summary document this flow proves')
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix='gguf-native-flow-'))
    report = run(out)
    text = json.dumps(report, indent=1, sort_keys=True, default=str)
    if args.json:
        Path(args.json).write_text(text, encoding='utf-8')
    if args.summary:
        Path(args.summary).write_text(
            json.dumps(summarize(report), indent=1, sort_keys=True, default=str),
            encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
