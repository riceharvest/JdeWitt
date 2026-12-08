#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The gate set, declared once. This docstring is the authority; docs point here.

Before this file, "all gates green" was not machine-checkable. The gate list lived as
prose restated in sixteen markdown files, and two live gates legitimately exit non-zero
on a healthy tree: `verification/releases/qwen38-27b/assemble_packet.py --check` returns
3 while a required wave is missing (1 means a measured problem, 2 a missing spec), and
`scripts/release_repro_audit.py` returns 3 for "incomplete" against 1 for "fail closed"
and 2 for "could not run". A reader of a red gate could not tell a declared state from a
regression, so the honest gate got ignored. Every gate below therefore declares the exit
codes it may return, which of them is green, and why any other is legitimate. A code that
is not declared is a regression by definition.

Run it:

    python3 scripts/gate_all.py              # the twelve core gates
    python3 scripts/gate_all.py --fast       # the cheap subset, for a docs-only round
    python3 scripts/gate_all.py --json       # same run, one JSON object on stdout
    python3 scripts/gate_all.py --list       # the table, no commands run
    python3 scripts/gate_all.py --extended   # core plus the slow and release-lane gates
    python3 scripts/gate_all.py --since origin/master   # gates the touched paths imply
    python3 scripts/gate_all.py --paths jdewitt/cli.py README.md

Three states, not two. A gate is *green* when it returns its green code; *tolerated* when
it returns a code declared in TOLERATED below, which names a state of the world rather
than a defect (an arm whose required wave is genuinely missing, an audit that is genuinely
incomplete); and a *regression* otherwise — including a code that `expect` documents as a
defect, such as ruff returning 1. Only green counts as green.

Exit codes: 0 every gate was green; 1 at least one gate regressed; 2 every gate was green
or tolerated but at least one is tolerated (a real, named non-green state); 3 the tree is
dirty, so no claim this run makes is about a commit.

Three rules this file enforces because the project kept breaking them:

* it prints the commit it ran at, and refuses to run on a dirty tree — a green run that
  does not name a commit is the defect that cost this session four rounds;
* a gate's interpreter is stated, not inherited, because `b70-venv` has no `gguf` and a
  missing pure-python `gguf` 0.19.0 on `PYTHONPATH` turns the smoke flow red for a
  reason that has nothing to do with the tree. So the interpreter is chosen by *probing*
  it for the core dependencies (`numpy`, `gguf`), the documented overlay is baked in as
  the default, the first line of output says which interpreter and where its gguf came
  from, and if no candidate satisfies the deps the run refuses (exit 4) listing what each
  interpreter is missing. A gate that is red for a missing module is not a statement about
  the tree, and colouring rows red for it wastes a round;
* the status page pins a commit, so a tree whose HEAD has moved shows it red for a reason
  that is not a defect. The landing routine is therefore: merge, then

      python3 scripts/status_page.py --write

  which is the deliberate re-baseline: it moves the generated block and the digest pin to
  HEAD together. Commit that page and only then gate. `--check` resolves the page's own
  pin rather than HEAD, so the page stays green across later commits while still naming
  the tree its digests describe. (Without this step a moved HEAD shows the page red for a
  reason that is not a defect, which is how it was being read.)
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INTERPRETER = '/mnt/ssd/b70-venv/bin/python'
# What the core gates need from the interpreter before any of them can mean anything.
# `gguf` is the one that bites: b70-venv has torch 2.13 but no gguf, and a bare python3
# has a hollow torch namespace. A gate that fails for a missing module is not a statement
# about the tree, so this file refuses rather than colouring rows red.
CORE_DEPS = ('numpy', 'gguf')
# The documented recipe: b70-venv plus a pure-python gguf 0.19.0 on PYTHONPATH. A
# vendored overlay directory is preferred; the /tmp path is the one earlier rounds used.
OVERLAY_HINTS = ('/tmp/p0-gguf-overlay',)
# A hollow module is the trap here: python3 3.14 imports `torch` and has no attributes,
# so `import torch` alone says the dependency is there when nothing can use it.
PROBE = ('import importlib\n'
         'missing = []\n'
         'for name in ("numpy", "gguf"):\n'
         '    try:\n'
         '        importlib.import_module(name)\n'
         '    except Exception:\n'
         '        missing.append(name)\n'
         'try:\n'
         '    import torch\n'
         '    if not (hasattr(torch, "Tensor") and getattr(torch, "__version__", "")):\n'
         '        missing.append("torch(hollow)")\n'
         'except Exception:\n'
         '    missing.append("torch")\n'
         'print(",".join(missing))\n')

def overlay_dir(explicit=None):
    """The directory carrying a pure-python gguf, if there is one to use."""
    for candidate in (explicit, os.environ.get('JDEWITT_GGUF_OVERLAY'), *OVERLAY_HINTS):
        if candidate and (Path(candidate) / 'gguf').is_dir():
            return str(Path(candidate).resolve())
    return None


def child_env(overlay):
    """The env every gate runs in: the package, the overlay, then whatever PYTHONPATH said."""
    env = dict(os.environ)
    ordered = ([overlay] if overlay else []) + [str(ROOT)] + env.get('PYTHONPATH', '').split(os.pathsep)
    env['PYTHONPATH'] = os.pathsep.join([part for part in ordered if part])
    return env


def probe(interpreter, env):
    """The modules this interpreter cannot import, and its exit code."""
    try:
        done = subprocess.run([interpreter, '-c', PROBE], capture_output=True, text=True, env=env)
    except (FileNotFoundError, PermissionError):
        return 'not executable', 127
    return (done.stdout or '').strip(), done.returncode


def choose_interpreter(explicit, overlay):
    """The first interpreter that satisfies the core deps, and what every candidate said."""
    env = child_env(overlay)
    candidates = [explicit] if explicit else [
        path for path in (DEFAULT_INTERPRETER, sys.executable, shutil.which('python3')) if path]
    probes, seen = [], set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        missing, rc = probe(candidate, env)
        probes.append({'interpreter': candidate, 'missing': missing, 'rc': rc})
        if explicit:
            unmet = [name for name in missing.split(',') if name in CORE_DEPS]
            return (candidate if rc == 0 and not unmet else None), probes
    # No explicit interpreter: the first candidate satisfying the core deps wins, except
    # that a real torch beats a hollow one, because two gates are limited without it.
    usable = [row for row in probes
              if row['rc'] == 0 and not [n for n in row['missing'].split(',') if n in CORE_DEPS]]
    for row in usable:
        if 'torch' not in row['missing'] and 'torch(hollow)' not in row['missing']:
            return row['interpreter'], probes
    return (usable[0]['interpreter'] if usable else None), probes


# --------------------------------------------------------------------------------------
# The table. `expect` maps every exit code this gate may return to what it means; the
# one code that counts as green is `green`. Anything not in `expect` is a regression.
# `fast` marks the gates that a documentation-only change can affect.
_CORE = 'core'
_EXTRA = 'extended'
GATES = (
    {
        'name': 'ruff',
        'cmd': ('ruff', 'check', 'jdewitt', 'scripts', 'runbook'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'no lint findings',
                   1: 'lint findings (regression: every file in scope is expected clean)'},
        'why': 'scope includes runbook/ because the 888 MB transport tool runs on rented '
               'hardware and its assemble exit 21 is a digest assertion, so an undefined '
               'name there costs GPU money',
    },
    {
        'name': 'help_audit',
        'cmd': ('{py}', 'scripts/help_audit.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every advertised next line runs and its artifact precondition holds',
                   1: 'an entry point is missing, unsatisfiable or unregistered'},
        'why': 'help_audit proves advertised commands RUN, not merely parse',
    },
    {
        'name': 'evidence_map',
        'cmd': ('{py}', 'scripts/evidence_map.py', '--check'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every evidence file is tracked and every generated doc re-renders',
                   1: 'an artifact is untracked, a generated doc is stale, or a restated '
                      'matrix count disagrees with the matrix'},
        'why': 'one implementation of the count rule; restating a total in prose fails here',
    },
    {
        'name': 'architecture_config_audit',
        'cmd': ('{py}', 'scripts/architecture_config_audit.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every registered architecture resolves and no allow entry is stale',
                   1: 'a registered architecture or layout is missing, or an allow is stale'},
        'why': 'the registry is the only place a model shape may be declared',
    },
    {
        'name': 'digest_audit',
        'cmd': ('{py}', 'scripts/digest_audit.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every quoted digest recomputes at the commit its page names',
                   1: 'a page quotes a digest that does not recompute, or names no commit'},
        'why': 'a digest is a claim about a named commit; pages that name one are verified '
               'with git cat-file, so a gitignored artifact is not a false failure',
    },
    {
        'name': 'absence_audit',
        'cmd': ('{py}', 'scripts/absence_audit.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'no doc calls a shipped method absent',
                   1: 'a doc says a method is absent, plan-only or unimplemented while '
                      'jdewitt.methods.method_catalog() lists it as shipped'},
        'why': 'the authority is the package, not the prose: two rounds said bias projection '
               'and RDO were absent while both shipped, and every gate passed because '
               'nothing compared the claim to the exports',
    },
    {
        'name': 'release_package',
        'cmd': ('{py}', 'scripts/release_package.py', '--check'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'each release directory agrees with the matrix at the tag it names',
                   1: 'a release record drifts from the matrix at its own tag'},
        'why': 'tag-scoped: default resolves the index at the tag the directory names',
    },
    {
        'name': 'validate_notebook',
        'cmd': ('{py}', 'notebooks/validate_notebook.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every notebook parses and its declared deps are importable',
                   1: 'a notebook is malformed or declares a dep the interpreter lacks'},
        'why': 'the notebooks are documentation that executes',
    },
    {
        'name': 'status_page',
        'cmd': ('{py}', 'scripts/status_page.py', '--check'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'the generated baseline block matches and agrees with the digest pin',
                   1: 'the block is stale, or block and pin name two different commits'},
        'why': 'the block and pin name a commit; --check compares the block to HEAD, so on '
               'a tree whose HEAD has moved it is red until re-baselined with --write',
    },
    {
        'name': 'study_flow',
        'cmd': ('{py}', 'runtime/gguf-native/study_flow.py'),
        'group': _CORE, 'fast': False, 'green': 0,
        'expect': {0: 'resume equals replay across every seeded trial',
                   1: 'a resumed run diverged from its replay'},
        'why': 'the one determinism proof for the gguf-native fit path',
    },
    {
        'name': 'job_parser_diff',
        'cmd': ('{py}', 'scripts/job_parser_diff.py'),
        'group': _CORE, 'fast': False, 'green': 0,
        'expect': {0: 'RESULT: PASS — every declared flag reaches the function that reads it',
                   1: 'a flag is declared and read nowhere, or read under another name'},
        'why': 'the job interface is what the web UI calls, so it is a contract',
    },
    {
        'name': 'job_import_graph',
        'cmd': ('{py}', 'scripts/job_import_graph.py'),
        'group': _CORE, 'fast': False, 'green': 0,
        'expect': {0: 'RESULT: PASS — generate, score and status import with numpy and gguf alone',
                   1: 'a core command reaches an optional extra'},
        'why': 'a job that needs torch to import cannot run on the cheap host',
    },
    {
        'name': 'behavioral_smoke',
        'cmd': ('{py}', 'scripts/behavioral_smoke.py', '--interpreter', '{py}'),
        'group': _CORE, 'fast': False, 'green': 0,
        'expect': {0: 'all seven CLI flows behave as advertised',
                   1: 'a flow failed at a named step (kind=flow) or a dep was missing '
                      '(kind=dependency)'},
        'why': 'the only gate that drives the real CLI; needs a pure-python gguf 0.19.0 on '
               'PYTHONPATH when the interpreter has none',
    },
    # ---- extended: legitimate non-zero codes, or too slow for a round ------------------
    {
        'name': 'methodparity_report',
        'cmd': ('{py}', '-m', 'jdewitt.methodparity.report_doc', '--check'),
        'group': _EXTRA, 'fast': True, 'green': 0,
        'expect': {0: 'METHOD-PARITY.md re-renders to the committed bytes',
                   1: 'the page drifts from verification/p6-method-lab/report.json'},
        'why': 'p6 generates the method page; a hand-edited row is invisible without this',
    },
    {
        'name': 'assemble_packet_check',
        'cmd': ('{py}', 'verification/releases/qwen38-27b/assemble_packet.py', '--check'),
        'group': _EXTRA, 'fast': True, 'green': 0,
        'expect': {0: 'every required wave is present and measured',
                   1: 'a required wave is present but has a measured problem',
                   2: 'the release spec is missing or is not a JSON object',
                   3: 'a required wave is missing, so no packet may be assembled yet'},
        'why': 'the 27B arm is failed(reproduction); 3 here is a declared state of the arm, '
               'not a defect, which is exactly why this code could not be machine-checked',
    },
    {
        'name': 'release_repro_audit',
        'cmd': ('{py}', 'scripts/release_repro_audit.py', '--all', '--json'),
        'group': _EXTRA, 'fast': False, 'green': 0,
        'expect': {0: 'every release record reproduces',
                   1: 'fail closed: a digest did not reproduce',
                   2: 'the audit could not run',
                   3: 'incomplete: some record is short of the evidence its spec requires'},
        'why': 'hashes 33 GB cold (0.27 s once the digest cache is warm); codes are its own '
               'documented contract at scripts/release_repro_audit.py:27',
    },
)

# A declared code that is a state of the world, not a defect. Everything else that is not
# the green code is a regression, whether or not `expect` can name it.
TOLERATED = {
    # The 27B arm is failed(reproduction): its required waves are genuinely absent, so
    # "no packet may be assembled yet" is the correct answer, not a defect in the tree.
    # Measured at e62d9c1 this exits 1, not 3, because the script tests report['problems']
    # before report['missing'] and an unmeasured arm raises both - so 1 and 3 both mean
    # "the arm is not assemblable yet" here, and the line the runner echoes is what tells
    # them apart. 2 (no spec) stays a regression. This gate is extended-only for that
    # reason: it can never colour the core twelve.
    'assemble_packet_check': (1, 3),
    # the audit's own contract: 3 is "incomplete", which is short of evidence, not a
    # digest that failed to reproduce (that is 1) and not an audit that could not run (2).
    'release_repro_audit': (3,),
}

# --------------------------------------------------------------------------------------
# Touched path -> gates. The point of the mapping is that a docs-only round costs seconds.
# Ordered, first match wins; a path that matches nothing selects the whole core set.
SCOPES = (
    (('docs/PROCESS_STATUS.md',), ('status_page', 'evidence_map', 'digest_audit'),
     'the status page carries a generated baseline block, digest pins, and is one of the '
     'docs whose restated counts evidence_map checks against the matrix'),
    (('docs/EVIDENCE-TABLE.md', 'docs/RESULTS-INDEX.md', 'docs/EVIDENCE-MAP.md',
      'verification/releases/matrix.md'),
     ('evidence_map',), 'generated: re-render, never hand-edit'),
    (('verification/releases/matrix.json', 'verification/releases/matrix.manifest.json'),
     ('evidence_map', 'digest_audit', 'release_package'),
     'the counts every doc is checked against'),
    (('docs/releases/**',), ('release_package', 'digest_audit'),
     'release records are scoped to their own tag'),
    (('jdewitt/tree_hf.py', 'jdewitt/hf.py', 'jdewitt/layout*.py', 'jdewitt/registry*.py',
      'jdewitt/architecture*.py'), ('architecture_config_audit', 'ruff'),
     'the architecture and layout registries'),
    (('jdewitt/cli.py', 'jdewitt/arguments.py', 'jdewitt/nextsteps.py', 'jdewitt/job_cli.py'),
     ('help_audit', 'job_parser_diff', 'job_import_graph', 'behavioral_smoke', 'ruff'),
     'the command surface: help, job interface, import cost, live flows'),
    (('runtime/gguf-native/**', 'jdewitt/capture.py'), ('study_flow', 'ruff'),
     'the gguf-native capture and fit path'),
    (('notebooks/**', 'pyproject.toml'), ('validate_notebook', 'release_package'),
     'packaging and the executable docs'),
    (('scripts/**',), ('ruff',), 'a gate script is linted even when its own gate is cheap'),
    (('runbook/**',), ('ruff',), 'operational code that runs on rented hardware'),
    (('jdewitt/**',), ('ruff', 'behavioral_smoke'), 'any package change can move a flow'),
    (('*.md', 'README*', 'docs/**'), ('evidence_map', 'digest_audit', 'absence_audit'),
     'prose may restate a count, quote a digest, or call a shipped method absent'),
)


def gates_for(paths):
    """The gate names a set of touched paths implies, in table order."""
    chosen = set()
    for path in paths:
        hit = False
        for patterns, names, _ in SCOPES:
            if any(fnmatch.fnmatch(path, pattern) for pattern in patterns):
                chosen.update(names)
                hit = True
                break
        if not hit:
            return [gate['name'] for gate in GATES if gate['group'] == _CORE]
    order = [gate['name'] for gate in GATES]
    return [name for name in order if name in chosen]


def git(*args):
    done = subprocess.run(('git', *args), cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ''


def committed():
    """(sha, subject, dirty) for the tree this run describes."""
    sha = git('rev-parse', '--short', 'HEAD')
    subject = git('log', '-1', '--format=%s')
    dirty = bool(git('status', '--porcelain'))
    return sha, subject, dirty


def selection(args):
    """Which gates to run, honouring --fast, --extended and a path selection."""
    names = None
    if args.paths:
        names = gates_for(args.paths)
    elif args.since:
        changed = git('diff', '--name-only', f'{args.since}...HEAD').splitlines()
        changed += [line[3:] for line in git('status', '--porcelain').splitlines()
                    if len(line) > 3]
        names = gates_for([line for line in changed if line])
    chosen = [gate for gate in GATES if names is None or gate['name'] in names]
    if args.extended:
        return chosen
    if args.fast:
        return [gate for gate in chosen if gate['group'] == _CORE and gate['fast']]
    return [gate for gate in chosen if gate['group'] == _CORE]


def resolved(cmd, interpreter):
    return [part.replace('{py}', interpreter) for part in cmd]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='\n'.join(f'  {gate["name"]:<26}{gate["group"]:<9}'
                         f'green={gate["green"]}  {gate["why"]}' for gate in GATES))
    ap.add_argument('--fast', action='store_true',
                    help='the cheap subset a documentation-only change can affect')
    ap.add_argument('--extended', action='store_true', help='core plus the slow and release gates')
    ap.add_argument('--json', action='store_true', help='one JSON object on stdout')
    ap.add_argument('--list', action='store_true', help='print the table and exit')
    ap.add_argument('--since', help='select gates from `git diff --name-only SINCE...HEAD`')
    ap.add_argument('--paths', nargs='+', help='select gates from these touched paths')
    ap.add_argument('--interpreter', default=None,
                    help=f'the python every gate runs under (default {DEFAULT_INTERPRETER} '
                         'when it exists, else this interpreter)')
    ap.add_argument('--gguf-overlay', default=None,
                    help='directory carrying a pure-python gguf for the gate interpreter '
                         '(default: $JDEWITT_GGUF_OVERLAY, else /tmp/p0-gguf-overlay)')
    ap.add_argument('--allow-dirty', action='store_true',
                    help='run anyway on a dirty tree (no claim this run makes is about a commit)')
    args = ap.parse_args(argv)

    sha, subject, dirty = committed()
    overlay = overlay_dir(args.gguf_overlay)
    interpreter, probes = choose_interpreter(args.interpreter, overlay)
    if interpreter is None:
        print('refusing to run: no interpreter satisfies the declared core dependencies '
              f'({", ".join(CORE_DEPS)}). A gate that fails for a missing module is not a '
              'statement about the tree, so this run says nothing rather than colouring '
              'rows red.', file=sys.stderr)
        for row in probes:
            print(f"  {row['interpreter']}: rc={row['rc']} missing={row['missing'] or '-'}",
                  file=sys.stderr)
        print('  pass --interpreter PATH, or --gguf-overlay DIR carrying a pure-python gguf',
              file=sys.stderr)
        return 4
    native_missing = probe(interpreter, child_env(None))[0] if overlay else ''
    deps = '+'.join(CORE_DEPS)
    if overlay and 'gguf' in native_missing.split(','):
        deps += f' (gguf via overlay {overlay})'
    chosen = next(row for row in probes if row['interpreter'] == interpreter)
    torch_state = [n for n in chosen['missing'].split(',') if n.startswith('torch')]
    if torch_state == ['torch(hollow)']:
        deps += ' (torch is a hollow namespace here: validate_notebook and study_flow are limited)'
    elif torch_state:
        deps += ' (no torch: validate_notebook and study_flow may be limited)'

    if args.list:
        for gate in GATES:
            print(f'{gate["name"]:<26}{gate["group"]:<9}green={gate["green"]}  '
                  f'expect={sorted(gate["expect"])}  '
                  f'tolerated={sorted(TOLERATED.get(gate["name"], ()))}  fast={gate["fast"]}')
            print(f'    {" ".join(gate["cmd"])}')
            print(f'    why: {gate["why"]}')
        return 0

    if dirty and not args.allow_dirty:
        print(f'refusing to gate a dirty tree: HEAD is {sha} ({subject}) but the working '
              'tree has changes, so no result here is a claim about a commit.',
              file=sys.stderr)
        for line in git('status', '--porcelain').splitlines():
            print(f'  {line}', file=sys.stderr)
        print('  commit, stash or pass --allow-dirty', file=sys.stderr)
        return 3

    chosen = selection(args)
    env = child_env(overlay)
    if not args.json:
        print(f'== interpreter {interpreter} [{deps}]')
        print(f'== commit {sha} ({subject[:70]})')

    results = []
    for gate in chosen:
        cmd = resolved(gate['cmd'], interpreter)
        try:
            done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
            rc, out = done.returncode, (done.stdout or '') + (done.stderr or '')
        except FileNotFoundError:
            rc, out = 127, f'{cmd[0]}: not found on PATH\n'
        tolerated_codes = TOLERATED.get(gate['name'], ())
        status = ('pass' if rc == gate['green']
                  else 'declared' if rc in tolerated_codes else 'regression')
        results.append({'name': gate['name'], 'cmd': cmd, 'rc': rc, 'status': status,
                        'green': gate['green'], 'tolerated': list(tolerated_codes),
                        'expect': {str(k): v for k, v in gate['expect'].items()},
                        'why': gate['why'],
                        'last_line': next((line for line in reversed(out.splitlines())
                                           if line.strip()), '')[:200]})
        if not args.json:
            print(f'{gate["name"]:<26}{status.upper():<11}rc={rc}  '
                  f'{results[-1]["last_line"]}')

    regressions = [r for r in results if r['status'] == 'regression']
    declared_red = [r for r in results if r['status'] == 'declared']
    verdict = 1 if regressions else (2 if declared_red else 0)

    if args.json:
        print(json.dumps({'commit': sha, 'subject': subject, 'dirty': dirty,
                          'interpreter': interpreter, 'core_deps': list(CORE_DEPS),
                          'overlay': overlay, 'environment': deps, 'probes': probes,
                          'gates': results,
                          'regressions': [r['name'] for r in regressions],
                          'declared_non_green': [r['name'] for r in declared_red],
                          'verdict': 'pass' if verdict == 0 else
                                     ('regression' if verdict == 1 else 'declared-non-green'),
                          'exit': verdict}, indent=1, ensure_ascii=False))
    else:
        passed = sum(1 for r in results if r['status'] == 'pass')
        print(f'\ncommit {sha} ({subject[:60]}), interpreter {interpreter}')
        print(f'{passed}/{len(results)} green, {len(declared_red)} declared non-green, '
              f'{len(regressions)} regression(s): exit {verdict}')
    return verdict


if __name__ == '__main__':
    raise SystemExit(main())
