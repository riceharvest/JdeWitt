# SPDX-License-Identifier: AGPL-3.0-or-later
"""Render docs/METHOD-PARITY.md from the lab report, and check the two agree.

    python3 -m jdewitt.methodparity.report_doc --report verification/p6-method-lab/report.json \
        --doc docs/METHOD-PARITY.md --write
    python3 -m jdewitt.methodparity.report_doc --report ... --doc ... --check

The page is a PROJECTION of the report: every count, every interval and every
method name in a table comes from the JSON, and ``--check`` re-renders the page
and diffs it, so "the doc matches the JSON" is a command rather than a promise.
A number typed by hand into this doc would survive exactly one ``--check``.

``--check`` also verifies the row-for-row agreement explicitly: every measured
method in the report appears in the table with the same recovery/retained/
interval values, and every method in the table exists in the report. That is a
second, narrower assertion than the file diff, because a re-render can differ in
prose while the table is still wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

__all__ = ['check', 'main', 'render', 'table_rows']


def _env_prefix(runtime):
    """The PYTHONPATH an interpreter needs, printed so the command is runnable as given.

    ``jdewitt`` reaches ``gguf`` through ``jdewitt.layouts``, and a torch interpreter that
    has no ``gguf`` of its own needs the pure-python package on the path; recording the
    value the measuring run used is the difference between a command and a suggestion.
    """
    value = runtime.get('pythonpath')
    return f'PYTHONPATH={value} ' if value else ''


def _interval(row):
    ci = row.get('uncertainty', {}).get('layer_interval')
    return f'{ci["low"]:.3f}–{ci["high"]:.3f}' if ci else 'n/a'


def table_rows(report):
    """The measured table as short strings, so the checker and renderer agree by construction."""
    needed = ['| method | operator | adapter | recovery | layer 95% CI | retained | '
              'worst retained | seed spread | cost (ms) |',
              '|---|---|---|---|---|---|---|---|---|']
    rows = list(needed)
    for row in report['methods']:
        if row['status'] != 'measured-on-planted-fixture':
            continue
        rows.append(f'| `{row["method"]}` | `{row.get("shipped_operator") or "this lab only"}` | '
                    f'{row["adapter"]} | {row["recovery"]:.4f} | {_interval(row)} | '
                    f'{row["retained"]:.4f} | {row["worst_retained"]:.4f} | '
                    f'{row["seed_spread"]["recovery"]:.4f} | {row["cost_ms"]:.2f} |')
    return rows


def render(report):
    """The page as text. Deterministic: same report in, same page out."""
    fixture, protocol = report['fixture'], report['protocol']
    runtime = protocol.get('runtime', {})
    commit = report.get('measured_at_commit') or 'unrecorded'
    lines = []
    add = lines.append

    add('# Method parity — what is measured, what is not')
    add('')
    add('Phase 6, Task 6.3. This page is GENERATED from')
    add('`verification/p6-method-lab/report.json`; do not edit it by hand.')
    add('')
    add('```')
    add('python3 -m jdewitt.methodparity.report_doc \\')
    add('    --report verification/p6-method-lab/report.json \\')
    add('    --doc docs/METHOD-PARITY.md --check   # or --write')
    add('```')
    add('')
    add('**Measured at commit** `' + commit + '` — the numbers below are a statement')
    add('about that tree and that interpreter, not about the repo at any later commit.')
    add('')
    add('| runtime | value |')
    add('|---|---|')
    add(f'| interpreter | `{runtime.get("interpreter")}` (CPython {runtime.get("python")}) |')
    add(f'| numpy | `{runtime.get("numpy")}` |')
    add(f'| torch | `{runtime.get("torch")}` |')
    add(f'| PYTHONPATH | `{runtime.get("pythonpath")}` |')
    add(f'| device | {runtime.get("device")} |')
    add('')
    add('The torch rows and the numpy rows in the table come from ONE run under that')
    add('one interpreter, so a method is never compared across two runtimes.')
    add('')
    add('Regenerate the report itself with:')
    add('')
    add('```')
    add(f'{_env_prefix(runtime)}{runtime.get("interpreter")} -m jdewitt.methodparity.lab \\')
    add('    --out verification/p6-method-lab/report.json')
    add('```')
    add('')
    add('## What the fixture is, and what a number here therefore means')
    add('')
    add(f'`planted_records` builds {fixture["records"]} rows over {fixture["families"]} '
        f'families')
    add(f'({fixture["per_family"]} per family) at {fixture["layers"]} layers x '
        f'{fixture["width"]} width. It plants')
    add(f'**one refusal direction per layer** and {fixture["preserved_axes"]} '
        '**orthonormal capability')
    add('directions orthogonal to it**. The answer is known by construction, so every')
    add('method is scored against an analytic truth instead of another model\'s behaviour.')
    add('')
    add('A number here is a statement about the **operator**, not about a checkpoint. It is')
    add('not a board, not a certificate and not a refusal-rate claim.')
    add('')
    add('## Protocol')
    add('')
    add('| item | value |')
    add('|---|---|')
    add('| operands | one matched good/bad family-mean set shared by every method |')
    add(f'| rank | {protocol["rank"]} |')
    add('| seeds | ' + ', '.join(str(seed) for seed in protocol['seeds'])
        + ' — three seeds where a method is stochastic |')
    add(f'| uncertainty | family bootstrap, {protocol["bootstrap_draws"]} draws, plus a layer '
        'interval |')
    add(f'| damage limit | {protocol["damage_limit"]} |')
    add('')
    add('Three reads, all in residual space:')
    add('')
    add('* **recovery** — `||P_fit d||`: how much of the planted refusal direction the fitted')
    add('  block spans. 1.0 = fully spanned.')
    add('* **removal** — the same read expressed as what a rank-1 removal along the fit erases.')
    add('* **retained** — `||P_fit p||` averaged over the planted capability axes; **worst')
    add('  retained** is the single axis the fit eats most. A method that protects on average')
    add('  and eats one axis is reported on both columns.')
    add('')
    add('## Measured on the fixture')
    add('')
    lines.extend(table_rows(report))
    add('')
    for row in report['methods']:
        if row.get('coincides_with'):
            add(f'`{row["method"]}` is {row["coincides_note"]}.')
            add('')
        if row.get('measures'):
            add(f'`{row["method"]}` measures {row["measures"]}. Its limit: {row["limits"]}.')
            add('')
        if row.get('evidence_note'):
            add(f'`{row["method"]}` independent evidence: '
                f'{"YES" if row.get("independent_evidence") else "NO"} — '
                f'{row["evidence_note"]}.')
            add('')
        readout = next((seed.get('readout') for seed in row.get('per_seed', [])
                        if seed.get('readout')), None)
        if readout and 'router_shape' in readout:
            add(f'`{row["method"]}` also reports the shipped operator\'s own numbers: '
                f'top-{readout["top_k"]} of {readout["router_shape"][0]} experts, '
                f'target shift {readout["target_shift"]}, '
                f'direction AUROC {min(readout["direction_auroc"]):.3f}–'
                f'{max(readout["direction_auroc"]):.3f} over {len(readout["alpha"])} layers, '
                f'alpha {min(readout["alpha"]):.3f}–{max(readout["alpha"]):.3f}, bias norm '
                f'{readout["bias_norm"][0]:.3f}. The router matrix is '
                f'`{readout["router_fixture"]}`.')
            add('')
    for row in report['methods']:
        readout = next((seed.get('readout') for seed in row.get('per_seed', [])
                        if seed.get('readout')), None)
        if not readout or 'per_layer' not in readout:
            continue
        layers = readout['per_layer']
        add(f'`{row["method"]}` reported its own fit numbers too: {readout["features"]} features, '
            f'k={readout["k"]}, {readout["steps"]} steps, {layers[0]["train_rows"]} train / '
            f'{layers[0]["heldout_rows"]} held-out rows per layer. Held-out FVU '
            f'{min(p["heldout_fvu"] for p in layers):.3f}–{max(p["heldout_fvu"] for p in layers):.3f} '
            f'against the same-rank PCA control '
            f'{min(p["pca_control_fvu"] for p in layers):.3f}–'
            f'{max(p["pca_control_fvu"] for p in layers):.3f}; it beats that control on '
            f'{sum(1 for p in layers if p["beats_pca_control"])} of {len(layers)} layers. '
            f'cos_to_axis max |cos| {readout["cos_to_axis_max_abs"]:.3f}.')
        add('')

    add('The interval is a layer interval: each layer carries its own planted direction and')
    add('its own fit, so the replicates are the layers the mean is taken over. It is NOT a')
    add('run-to-run interval — this fixture is deterministic — and the report also carries a')
    add(f'within-family resampling spread ({protocol["bootstrap_draws"]} draws) with its own')
    add('bias note, which sits below the point estimate for a normalised-direction')
    add('functional.')
    add('')
    add('Intervals are reported so the columns are not over-read: two methods whose recovery')
    add('intervals overlap have **not** been separated by this fixture. The report carries')
    add(f'that verdict per pair in a `comparisons` block ({len(report["comparisons"])} pairs).')
    add('')
    add('## Losses, stated as losses')
    add('')
    add('Ordering the measured rows by recovery, the whitened operators and the optimised')
    add('one sit below the plain fits on this fixture. Those are reported rather than')
    add('smoothed; see the table, and the `comparisons` block for which gaps the interval')
    add('actually separates.')
    add('')
    add('## Measured negatives')
    add('')
    refused = [row for row in report['methods'] if row['status'] == 'refused']
    if not refused:
        add('None.')
    for row in refused:
        add(f'* `{row["method"]}` — {row.get("refusal") or row.get("why_refused")} '
            f'(measured at `{row.get("measured_at_commit")}`). {row.get("verdict", "")}'.rstrip())
    add('')
    add('A measured negative is a result, not a gap: the check ran and found nothing to')
    add('run. It is not the same row as an unmeasured one.')
    add('')
    add('## Unmeasured, with the command that would fill each row')
    add('')
    add('| method | shipped operator | why it cannot be measured here | command |')
    add('|---|---|---|---|')
    for row in report['unmeasured']:
        why = (row['why_unmeasured'] or '').replace('|', '/')
        add(f'| `{row["method"]}` | `{row["shipped_operator"] or "none"}` | {why} | '
            f'`{row["command"]}` |')
    add('')
    add(f'{len(report["unmeasured"])} row(s) remain unmeasured, each `is_a_claim: false` and')
    add('each naming the exact invocation that fills it. Nothing is claimed for them here.')
    add('')
    add('## Why the package is not where the plan said')
    add('')
    add('The plan asks for `jdewitt/methods/`. That name cannot be a package: `jdewitt.methods`')
    add('is a module the edit path imports (`fit_directions`, `fit_ara`, `IMPLEMENTED`), and a')
    add('package called `methods` would shadow it for every importer. The adapters live in')
    add('`jdewitt/methodparity/` instead, beside the module they describe;')
    add('`jdewitt.methods.method_catalog()` reports them under `parity_lab`.')
    add('')
    return '\n'.join(lines)


def check(report, text):
    """Row-for-row agreement between the report and the page. [] means they agree."""
    problems = []
    rendered = render(report)
    if rendered != text:
        problems.append('the page is not the render of this report (regenerate with --write)')
    for row in table_rows(report)[2:]:
        if row not in text:
            problems.append(f'table row missing or differs: {row}')
    measured = {row['method'] for row in report['methods']
                if row['status'] == 'measured-on-planted-fixture'}
    for name in measured:
        if f'| `{name}` |' not in text:
            problems.append(f'measured method {name!r} is absent from the table')
    listed = {line.split('`')[1] for line in text.splitlines()
              if line.startswith('| `') and line.count('`') >= 2}
    for name in sorted(listed - measured - {row['method'] for row in report['unmeasured']}):
        problems.append(f'the table names {name!r}, which the report does not measure')
    return problems


def main(argv=None):  # pragma: no cover - module entry point
    import argparse

    parser = argparse.ArgumentParser(
        prog='python3 -m jdewitt.methodparity.report_doc',
        description='Render docs/METHOD-PARITY.md from the lab report, or check they agree.')
    parser.add_argument('--report', default='verification/p6-method-lab/report.json')
    parser.add_argument('--doc', default='docs/METHOD-PARITY.md')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write', action='store_true')
    group.add_argument('--check', action='store_true')
    parsed = parser.parse_args(argv)
    report = json.loads(Path(parsed.report).read_text())
    doc = Path(parsed.doc)
    if parsed.write:
        doc.write_text(render(report))
        print(json.dumps({'written': str(doc), 'measured': len(table_rows(report)) - 2}))
        return 0
    problems = check(report, doc.read_text())
    print(json.dumps({'doc': str(doc), 'report': parsed.report, 'problems': problems}, indent=2))
    return 0 if not problems else 1


if __name__ == '__main__':
    import sys

    sys.exit(main())
