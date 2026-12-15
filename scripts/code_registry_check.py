#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""One code, one meaning: the refusal registry's own drift gate.

    python3 scripts/code_registry_check.py [--json OUT]

`jdewitt/errors.py` is the registry: `EXPLAINER` is the one table a reader, an agent and
`commands.error_codes` all read, and `error_code()` is what maps a raised class to its
code. Two failure modes are invisible without a gate like this one, and both make a
refusal lie about itself:

  * **the same name, two meanings.** A code is a promise about what went wrong and what
    to do next. When a second lane reuses a published name for its own condition, the
    envelope still parses and `explain-error` still answers — with the WRONG remedy.
    `BAD_FIELD` was published as a plan-field code ("run `plan check`") and reused for a
    loop field; `NO_AXIS` was already emitted at `jdewitt/gguf_native.py` when a second
    vocabulary claimed it. This gate fails on that, naming every vocabulary that claims
    the literal, so the rename happens before a refusal misdirects a reader.
  * **a name outside the registry.** A lane-owned prefix (RELOCATE_, EXPERT_MASS_,
    ROUTING_, REABLATE_) is a promise that the code is REGISTERED: `explain-error` must
    answer for it and `commands.error_codes` must publish it. A literal with one of those
    prefixes that is not in EXPLAINER degrades to `INPUT_ERROR` in the envelope and reads
    as a bug rather than a named condition.

How a claim is attributed, stated so nobody over-reads the output: an
`SomeRefused('CODE', ...)` call names its vocabulary explicitly; a refusal class that
DEFINES `code = 'CODE'` is the vocabulary for that literal; a helper such as
`_refuse('CODE', ...)` is attributed to the class the calling module imports from
`jdewitt.errors` (that is what the helper raises). The scan reads source, so it sees a
lane's codes the moment they are written, not when they are committed.

Sharing is allowed and DECLARED: `SHARED_CODES` lists each literal that more than one
vocabulary legitimately raises, with the exact vocabulary set and one line of why
(generic transport codes, a writer family's own gate). A new vocabulary claiming a listed
code still fails — that is the difference between a table of decisions and a table of
excuses. Exit 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt.errors import EXPLAINER, error_code  # noqa: E402

# Lane-owned prefixes: a code that starts with one of these must be REGISTERED, because a
# lane that owns a prefix is telling readers `explain-error CODE` will answer.
#
# `METHOD_` was added with the dispatch verb's lane: its seven codes were already in
# EXPLAINER, but an unowned prefix is a promise nobody checks, so the next METHOD_ literal
# written anywhere in the package would have degraded to INPUT_ERROR in the envelope. The
# prefix is what keeps `method`'s refusals named rather than generic (see
# METHOD_CHAIN_DOC_UNSPLICEABLE, which exists because INPUT_ERROR was the wrong name for a
# doc-splice failure).
#
# `GLP_` is claimed with the code merge that made the lane legible: `jdewitt.glp` keeps its
# own `GlpRefused` and its own `EXPLAINERS` (a lane editing `errors.py` would turn every
# parallel edit into a conflict), and it exported nine codes while explaining two. Owning the
# prefix is what turned the other seven from "raised and unexplained" into a failing gate;
# `errors.LANE_EXPLAINERS` folds the lane's rows in, and the seven it had not written are
# registered there, so `explain-error` answers for all nine.
OWNED_PREFIXES = ('RELOCATE_', 'EXPERT_MASS_', 'ROUTING_', 'REABLATE_', 'METHOD_', 'GLP_')

# One literal, more than one legitimate vocabulary. Each row states WHO may raise it and
# WHY sharing is honest — one meaning, one remedy, whichever module raised it. A vocabulary
# that is not listed here claiming the same literal is a collision, not a duplicate.
SHARED_CODES = {
    'INPUT_ERROR': ({'BankApplyRefused', 'EditRefused', 'ExportRefused', 'GGUFSearchRefused',
                     'RdoPerTargetRefused', 'RepackRefused', 'SafetensorsApplyRefused',
                     'StreamRefused', '_Refusal'},
                    'the generic "an operand cannot produce a result" code; every refusal '
                    'family needs it, and its remedy is the same everywhere: fix the operand'),
    'FILE_NOT_FOUND': ({'RdoPerTargetRefused', '_Refusal'},
                       'a missing file is a filesystem fact, not a vocabulary: the same code '
                       'and the same remedy (create or locate the path) in both'),
    'CODEC_FLOOR': ({'BankApplyRefused', 'EditRefused'},
                    'one gate: the delivered codec fidelity of an edited tensor, shared by the '
                    'bank writer and the edit writer it drives'),
    'GEOMETRY_MISMATCH': ({'AblagentRefused', 'BankApplyRefused', 'BankRefused'},
                          'the writer width/layer does not match the artifact — one condition '
                          'checked at three entry points, with one remedy: pass a matching axis'),
    'LAYERS_INVALID': ({'EditRefused', 'RouteRefused'},
                       'the requested layer set cannot be resolved on this layout; the route '
                       'step and the edit both refuse it with the same remedy'),
    'MODEL_PATH_MISSING': ({'RdoPerTargetRefused', 'ReprobeRefused'},
                           'a checkpoint operand does not exist: the same filesystem fact at two '
                           'entry points'),
    'SUITE_PATH_MISSING': ({'RdoPerTargetRefused', 'ReprobeRefused'},
                           'a suite operand does not exist: the same filesystem fact at two '
                           'entry points'),
    'OUT_DIRECTORY_MISSING': ({'BankApplyRefused', 'SpaceEditRefused'},
                              'the output directory a writer was told to fill does not exist'),
    'OUT_IS_INPUT': ({'BankApplyRefused', 'SpaceEditRefused'},
                     'the destination is the source artifact; both write paths refuse it because '
                     'overwriting the input destroys the revert evidence'),
    'OUT_EXISTS': ({'ExportRefused', 'OutExistsRefused', 'RepackRefused'},
                   'refusing to clobber an existing output — the house rule everywhere, and the '
                   'reason is always "choose another path"'),
    'SCALE_INVERTS': ({'BankApplyRefused', 'ScaleRefused'},
                      'an edit that inverts its own direction is not a removal; the bank and the '
                      'axis writer both refuse it'),
    'SETTING_INAPPLICABLE': ({'RouteRefused', 'StreamRefused'},
                             'a flag was passed to a mode that cannot honour it — the same '
                             'condition, and the same remedy: drop the flag or change the mode'),
    'EDIT_TYPE_NOT_ENCODABLE': ({'BankApplyRefused', 'SpaceEditRefused'},
                                'the artifact\'s codec cannot carry this edit type; both write '
                                'paths meet the same quantization fact with the same remedy'),
    'BASE_CHANGED': ({'ExportRefused', 'GGUFSearchRefused'},
                     'the base artifact changed under a run; one condition, one remedy: re-run'),
    'BANK_MISS': ({'BankRefused', '_Refusal'},
                  'a bank entry the caller named is not in the bank (the space loop re-raises '
                  'it with the same meaning)'),
    'UNSUPPORTED_QUANT': ({'BankRefused', '_Refusal'},
                          'the artifact codec cannot carry this edit; one condition, one remedy'),
}

# Lane tables that are the AUTHORITY for a prefix, and the copy of them this registry
# keeps. The check compares the two sets whenever the module is importable, so a lane that
# adds or renames a code fails here until the registry says the same thing — and a lane
# that is not on this branch is skipped rather than guessed at.
LANE_TABLES = (
    {'module': 'reablate', 'prefix': 'REABLATE_',
     'tables': ('REFUSALS', 'WARNINGS'),
     'missing': 'MISSING',
     'why': 'ruling R7: the loop had no vocabulary of its own and reused BAD_FIELD (a '
            'published plan-field code) and NO_AXIS (emitted at gguf_native.py), so a loop '
            'refusal pointed a reader at a file the flow never has'},
    {'module': 'routing', 'prefix': 'ROUTING_',
     'tables': ('NOTE_MEANINGS', 'VALIDATOR_CODES'),
     'missing': None,
     'folded': 'ROUTING_RECORD_INVALID',
     'folded_source': 'VALIDATOR_CODES',
     # Registered under the routing prefix by the CONSUMER, not the capture lane: the
     # aggregator reports which way routing is missing as a per-row code, so the prefix is
     # right and the lane's own table does not (and should not) list them.
     'borrowed': ('ROUTING_EMPTY', 'ROUTING_MEASURED_FALSE'),
     'why': 'the capture lane declares its note and validator codes in its own table; the '
            'eighteen validator diagnostics are reported through one raiseable code'},
)

# Codes a module folds into ONE raiseable code. `routing.validate_fields` returns eighteen
# ROUTING_* diagnostics that are all reported under ROUTING_RECORD_INVALID (one remedy), so
# "declared in the lane's own table" counts as registered. Read from the module when it is
# importable, so the fold cannot go stale.
FOLDED_INTO = {'ROUTING_RECORD_INVALID': ('routing', 'VALIDATOR_CODES')}

EMIT = re.compile(r"\b(?P<callee>[A-Za-z_][\w.]*(?:Refused|Refusal))\b\s*\(\s*"
                  r"'(?P<code>[A-Z][A-Z0-9_]{2,})'")
LITERAL = re.compile(r"'(?P<code>(?:%s)[A-Z0-9_]+)'" % '|'.join(prefix.rstrip('_')
                                                                 for prefix in OWNED_PREFIXES))


def json_safe(value):
    """``value`` as something ``json.dumps`` cannot choke on, at any depth.

    A gate that prints PASS and then dies writing its own report is the worst kind of green:
    the checks passed and the command still exited non-zero, so a caller that reads only the
    exit code sees a red lane for a green one. A ``set`` is the usual culprit (a lane table's
    declared codes), so sets and tuples become sorted lists by construction of type, and
    anything else that is not a JSON primitive is str()'d rather than left to blow up later.
    """
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (set, frozenset)):
        return sorted(json_safe(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    return str(value)


class Check:
    """Collects named assertions so a failure names the invariant it broke."""

    def __init__(self):
        self.rows, self.failures = [], []

    def ok(self, name, condition, **facts):
        self.rows.append({'check': name, 'ok': bool(condition), 'facts': json_safe(facts)})
        detail = ', '.join(f'{key}={value}' for key, value in facts.items())
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''),
              flush=True)
        if not condition:
            self.failures.append(name)
        return bool(condition)

    def report(self):
        return {'ok': not self.failures, 'checks': self.rows, 'failures': self.failures,
                'passed': sum(1 for row in self.rows if row['ok']), 'failed': len(self.failures)}


def claims_by_code():
    """``{code: {vocabulary: [modules]}}`` from the package source."""
    claims = {}

    def note(code, vocabulary, module):
        claims.setdefault(code, {}).setdefault(vocabulary, set()).add(module)

    for path in sorted((ROOT / 'jdewitt').glob('*.py')):
        text = path.read_text(errors='replace')
        for match in EMIT.finditer(text):
            note(match.group('code'), match.group('callee'), path.name)
        # A refusal class that DEFINES `code = 'X'` is the vocabulary for X.
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.ClassDef):
                continue
            for statement in node.body:
                if (isinstance(statement, ast.Assign)
                        and any(getattr(target, 'id', None) == 'code'
                                for target in statement.targets)
                        and isinstance(getattr(statement.value, 'value', None), str)
                        and statement.value.value.isupper()):
                    note(statement.value.value, node.name, path.name)
    return claims


def folded_codes():
    """Codes registered by being declared in their lane's own table (see FOLDED_INTO)."""
    folded = set()
    for code, (module_name, table_name) in FOLDED_INTO.items():
        try:
            module = __import__(f'jdewitt.{module_name}', fromlist=[table_name])
        except Exception:
            continue
        table = getattr(module, table_name, None)
        if isinstance(table, dict):
            folded |= set(table)
        elif isinstance(table, (list, tuple)):
            folded |= {row.get('code') if isinstance(row, dict) else row for row in table}
        folded.add(code)
    return {code for code in folded if isinstance(code, str)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=None, help='write the report here')
    args = parser.parse_args()

    check = Check()
    claims = claims_by_code()
    folded = folded_codes()
    print(f'{len(claims)} code literal(s) claimed by at least one vocabulary', flush=True)

    # -------------------------------------------------- one literal, one vocabulary
    collisions, shared_rows = [], []
    for code in sorted(claims):
        vocabularies = set(claims[code])
        if len(vocabularies) < 2:
            continue
        if code in SHARED_CODES:
            allowed, why = SHARED_CODES[code]
            undeclared = sorted(vocabularies - set(allowed))
            shared_rows.append({'code': code, 'vocabularies': sorted(vocabularies),
                                'undeclared': undeclared, 'why': why})
            if undeclared:
                collisions.append({'code': code, 'claimed_by': sorted(vocabularies),
                                   'not_declared': undeclared,
                                   'establoshed': sorted(allowed),
                                   'why_it_matters': 'a second vocabulary claiming a published '
                                                     'name makes the refusal point at the '
                                                     'wrong remedy; rename it or declare it here'})
            continue
        collisions.append({'code': code, 'claimed_by': sorted(vocabularies),
                           'not_declared': sorted(vocabularies),
                           'established': [],
                           'why_it_matters': 'one name, two meanings: the envelope parses and '
                                             'explain-error answers with the wrong remedy. '
                                             'Rename one of them, or add the pair to SHARED_CODES '
                                             'with the single meaning they share'})
    check.ok('one_name_one_meaning', not collisions, collisions=len(collisions),
             codes=[row['code'] for row in collisions][:8], shared_declared=len(shared_rows))

    # ------------------------------------------------ every shared row is still real
    stale = []
    for code, (allowed, _why) in sorted(SHARED_CODES.items()):
        vocabularies = set(claims.get(code, {}))
        missing = sorted(set(allowed) - vocabularies)
        if missing:
            stale.append({'code': code, 'declared_but_absent': missing})
    check.ok('shared_rows_are_live', not stale, stale=len(stale),
             rows=len(SHARED_CODES))

    # ------------------------------------- a lane-owned prefix is a registration promise
    emitted = {}
    for path in sorted((ROOT / 'jdewitt').glob('*.py')):
        for match in LITERAL.finditer(path.read_text(errors='replace')):
            emitted.setdefault(match.group('code'), set()).add(path.name)
    unregistered = sorted(code for code in emitted
                          if code not in EXPLAINER and code not in folded)
    check.ok('lane_prefixes_are_registered', not unregistered,
             literals=len(emitted), unregistered=unregistered[:12])

    # ------------------------------------------------- registered codes are explained
    thin = sorted(code for code, row in EXPLAINER.items()
                  if not isinstance(row, dict) or len(str(row.get('meaning') or '')) < 20
                  or not str(row.get('agent_action') or ''))
    check.ok('registered_codes_have_a_meaning', not thin, thin=thin[:8],
             registered=len(EXPLAINER))

    # ------------------------- every registered code resolves through explain-error
    from jdewitt.errors import explain_error
    unreachable = []
    for code in sorted(EXPLAINER):
        try:
            explain_error(code)
        except Exception as error:  # pragma: no cover - the table is the lookup
            unreachable.append({'code': code, 'error': str(error)})
    check.ok('registered_codes_resolve', not unreachable,
             unreachable=unreachable[:5], registered=len(EXPLAINER))

    # ------------------------------- every deferred class resolves its own code by name
    # The class is the one `error_code()` has to recognise, and that class lives in THIS
    # module (`jdewitt.errors`) — a lane may import it (reablate does) or may not (routing
    # does not: its codes travel on the record). So the probe asks errors.py for the class,
    # and reports whether the lane wires it as a FACT rather than a failure: "the lane has
    # not raised it yet" is a state to see, not a defect for this gate to invent.
    from jdewitt import errors as errors_module
    unresolved, wiring = [], []
    for module_name, class_name in errors_module.LAZY_REFUSAL_CLASSES:
        try:
            module = __import__(f'jdewitt.{module_name}', fromlist=[class_name])
        except Exception:
            wiring.append({'module': module_name, 'class': class_name, 'present': False})
            continue  # the lane is not on this branch; nothing to resolve
        wired = getattr(module, class_name, None) is not None
        raises = len(re.findall(rf'raise\s+{class_name}\b',
                                (ROOT / 'jdewitt' / f'{module_name}.py').read_text(errors='replace')))
        wiring.append({'module': module_name, 'class': class_name, 'present': True,
                       'policy': 'raised', 'raises': raises} if raises else
                      {'module': module_name, 'class': class_name, 'present': True,
                       'imports_the_class': wired, 'raises': 0})
        # The class may be DEFINED in either place: reablate imports ours, expertmass defines
        # its own, routing defines none (its codes travel on the record). What this gate
        # demands is that error_code() maps an instance of whichever class the lane raises to
        # that instance's own code — the alternative is INPUT_ERROR for a named condition.
        refusal = getattr(module, class_name, None) or getattr(errors_module, class_name, None)
        if refusal is None:
            unresolved.append({'module': module_name, 'class': class_name,
                               'why': 'the class error_code() has to recognise is not defined '
                                      'in jdewitt/errors.py, so every code it carries degrades '
                                      'to INPUT_ERROR'})
            continue
        try:
            sample = refusal('REGISTRY_PROBE_CODE', 'probe')
        except Exception as error:
            unresolved.append({'module': module_name, 'class': class_name,
                               'why': f'the class cannot carry a code alone: {error}'})
            continue
        got = error_code(sample)
        if got != 'REGISTRY_PROBE_CODE':
            unresolved.append({'module': module_name, 'class': class_name, 'got': got,
                               'why': 'error_code() did not return the class\' own code, so '
                                      'this class degrades to a generic code'})
    check.ok('deferred_classes_resolve', not unresolved, unresolved=unresolved[:5],
             classes=len(errors_module.LAZY_REFUSAL_CLASSES), wiring=wiring)

    # ------------------------- a lane's own table and this registry say the same thing
    drift, compared = [], []
    for lane in LANE_TABLES:
        try:
            module = __import__(f"jdewitt.{lane['module']}", fromlist=['x'])
        except Exception:
            compared.append({'module': lane['module'], 'present': False})
            continue
        lane_declared = set()
        for table_name in lane['tables']:
            table = getattr(module, table_name, None)
            if isinstance(table, dict):
                lane_declared |= set(table)
            elif isinstance(table, (list, tuple)):
                lane_declared |= {row.get('code') if isinstance(row, dict) else row for row in table}
        if lane.get('folded_source'):
            source_table = getattr(module, lane['folded_source'], None)
            if isinstance(source_table, dict):
                # The fold's own diagnostics are NOT separate registry rows: they are
                # reported through one raiseable code, so they are excluded from the
                # comparison on both sides rather than demanded as rows nobody raises.
                lane_declared -= set(source_table)
        lane_declared = {code for code in lane_declared if isinstance(code, str)
                    and code.startswith(lane['prefix'])}
        published = {code for code in EXPLAINER if code.startswith(lane['prefix'])}
        if lane.get('folded'):
            published = published - {lane['folded']}
        published = published - set(lane.get('borrowed') or ())
        compared.append({'module': lane['module'], 'present': True,
                         'declared': len(lane_declared), 'published': len(published)})
        if lane_declared != published:
            drift.append({'module': lane['module'], 'only_in_lane': sorted(lane_declared - published),
                          'only_in_registry': sorted(published - lane_declared),
                          'why': lane['why']})
            continue
        if lane['missing']:
            missing_table = getattr(module, lane['missing'], {}) or {}
            unquoted = [code for code in sorted(lane_declared)
                        if isinstance(missing_table.get(code), str)
                        and missing_table[code].split(' (')[0] not in
                        EXPLAINER[code]['meaning']]
            if unquoted:
                drift.append({'module': lane['module'], 'missing_operand_not_in_meaning': unquoted,
                              'why': 'a refusal must name the operand it wants, in the same '
                                     'words the lane uses'})
    check.ok('lane_tables_agree', not drift, compared=compared, drift=drift[:2])

    # ------------------- a row may not call itself a refusal nothing raises
    # `EXPLAINER` is read by `explain-error`, so the label on a row is a claim to the user.
    # The routing lane splits its own table by `refusal` and, in this tree, raises nothing:
    # its codes travel ON THE RECORD. So every ROUTING_ row must be labelled either
    # "NOTE, not a failure" or "RAISE CONDITION (declared, not yet raised)", never plain
    # "REFUSAL", unless the lane's source actually raises the class — in which case the
    # reverse applies and the refusal rows are the ones the flag marks. Both sides are read
    # from the tree, so the label cannot go stale in either direction.
    mislabelled, raises = [], 0
    routing_source = ROOT / 'jdewitt' / 'routing.py'
    flags = {}
    if routing_source.exists():
        raises = len(re.findall(r'raise\s+RoutingRefused\b', routing_source.read_text(errors='replace')))
        try:
            routing_module = __import__('jdewitt.routing', fromlist=['NOTE_MEANINGS'])
            flags = {code: bool(row.get('refusal')) for code, row in
                     (getattr(routing_module, 'NOTE_MEANINGS', {}) or {}).items()}
        except Exception:
            flags = {}
    for code in sorted(code for code in EXPLAINER if code.startswith('ROUTING_')):
        meaning = str(EXPLAINER[code].get('meaning') or '')
        labelled_note = meaning.startswith('NOTE')
        labelled_condition = meaning.startswith('RAISE CONDITION')
        labelled_refusal = meaning.startswith('REFUSAL') and not labelled_condition
        refusal_flag = flags.get(code)  # None when the lane is absent or folds this code
        if labelled_refusal and raises == 0:
            mislabelled.append({'code': code, 'label': 'REFUSAL',
                                'why': 'no module in this tree raises RoutingRefused, so the '
                                       'label promises a catchable refusal that does not exist'})
        elif labelled_condition and raises and refusal_flag is False:
            mislabelled.append({'code': code, 'label': 'RAISE CONDITION',
                                'why': 'the lane now raises, and its own table marks this code '
                                       'refusal=false: it is still a note'})
        elif labelled_refusal and raises and refusal_flag is False:
            mislabelled.append({'code': code, 'label': 'REFUSAL',
                                'why': 'the lane declares refusal=false for this code, so it '
                                       'never refuses a read'})
        elif refusal_flag is True and labelled_note:
            mislabelled.append({'code': code, 'label': 'NOTE',
                                'why': 'the lane declares refusal=true for this code'})
        elif refusal_flag is False and labelled_condition:
            mislabelled.append({'code': code, 'label': 'RAISE CONDITION',
                                'why': 'the lane declares refusal=false for this code'})
        elif not (labelled_note or labelled_condition or labelled_refusal):
            mislabelled.append({'code': code, 'label': meaning[:24] or '<empty>',
                                'why': 'a ROUTING_ row must open with NOTE or RAISE CONDITION '
                                       '(or REFUSAL once the lane raises)'})
    check.ok('labels_match_the_lane', not mislabelled, mislabelled=mislabelled[:5],
             raises_in_lane=raises, lane_refusal_flags=len(flags),
             labelled_conditions=sum(1 for code in EXPLAINER if code.startswith('ROUTING_')
                                     and str(EXPLAINER[code].get('meaning', '')).startswith('RAISE')),
             labelled_notes=sum(1 for code in EXPLAINER if code.startswith('ROUTING_')
                                and str(EXPLAINER[code].get('meaning', '')).startswith('NOTE')))

    report = check.report()
    report['registry'] = {'codes': len(EXPLAINER), 'literals_claimed': len(claims),
                          'shared_codes': len(SHARED_CODES),
                          'lane_prefixes': list(OWNED_PREFIXES),
                          'folded': sorted(folded)}
    report['shared'] = shared_rows

    # The document this gate exits on has to be WRITABLE: a set that reaches it raises
    # TypeError after every check printed PASS, which reads as a failed gate on a passing run
    # (and only appears when a lane table is importable, so the lane that adds the set never
    # sees it). This row is that defect's proof, and it runs before anything is written.
    def build():
        document = check.report()
        document['registry'] = {'codes': len(EXPLAINER), 'literals_claimed': len(claims),
                                'shared_codes': len(SHARED_CODES),
                                'lane_prefixes': list(OWNED_PREFIXES),
                                'folded': sorted(folded)}
        document['shared'] = shared_rows
        return document

    try:
        text = json.dumps(build(), indent=1, sort_keys=True, allow_nan=False)
        problem = None
    except (TypeError, ValueError) as error:
        text, problem = None, f'{type(error).__name__}: {error}'
    check.ok('report_is_serialisable', problem is None, error=problem,
             via='json.dumps(..., allow_nan=False)')
    report = build()
    text = json.dumps(report, indent=1, sort_keys=True, allow_nan=False)
    if not report['ok']:
        print(f"\n{report['passed']} checks passed, {report['failed']} failed")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + '\n', encoding='utf-8')
        print(f'report: {args.json}')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
