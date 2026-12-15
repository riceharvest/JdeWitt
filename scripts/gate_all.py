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

* a row may carry its own ``timeout`` (seconds) when its cost is known: the 900 s default
  is a budget for cheap rows, and a slow row that borrows it reports contention as a
  regression. ``pytest_ratchet`` carries 2400.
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
import re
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
        'cmd': ('ruff', 'check', 'jdewitt', 'scripts', 'runbook', 'tests'),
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
        'name': 'method_reachability',
        'cmd': ('{py}', '-m', 'jdewitt.cli', 'methods', '--parity'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every catalogue row names a command that resolves, or an explicit '
                      'reason it cannot run, and every documented chain step is a live verb',
                   1: 'a row has neither a door nor a reason, a claimed door does not resolve, '
                      'or a chain step is not a verb this build ships'},
        'why': 'usability P12 was a catalogue advertising entry points that did not open and a '
               'documented chain whose steps were not verbs; this compares the description to '
               'the tree instead of trusting either',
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
        'name': 'capability_matrix',
        'cmd': ('{py}', 'scripts/capability_matrix_check.py', '--check', '--json'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'the committed matrix and page equal what this tree generates',
                   1: 'a row is stale, a verb is unclassified, or the page lags the JSON'},
        'why': 'the artifact an agent reads instead of the source: a new verb, a changed help '
               'string or a hand-edited row is invisible to every other gate here, and an '
               'agent that cannot enumerate the surface cannot use it',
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
        # --all checks every release directory that has a tag, at that tag: the invariant
        # "never move or contradict a record" is what a routine row must protect. The
        # default (tag-scoped, resolving docs/releases/<name>) cannot pass for a version
        # that has not been cut - v0.3.0 names a tag that does not exist yet, and
        # --against head reports the two files a cut still has to produce - so running it
        # here would be a permanent red with no defect behind it.
        'cmd': ('{py}', 'scripts/release_package.py', '--check', '--all'),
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
    {
        'name': 'expertmass_check',
        'cmd': ('{py}', 'scripts/expertmass_check.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'the per-expert mass estimator holds on hand-countable fixtures: the '
                      'inside/outside split, the capped riser, an unmeasured expert refused '
                      'rather than reported as zero, and a deterministic document',
                   1: 'a named check failed: mass conservation, the ratio cap, an unmeasured '
                      'entry without its missing operand, or a document that differs per run'},
        'why': 'the mass report is quoted as evidence of whether an edit removed refusal or '
               'moved it, so the arithmetic and the refusal path have to be checked without a '
               'checkpoint: numpy plus stdlib only, and the document byte-identical across '
               'hash seeds',
    },
    {
        'name': 'routing_capture_check',
        'cmd': ('{py}', 'scripts/routing_capture_check.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'the capture-side routing read holds: the flag-off path leaves a record '
                      'byte-identical, a dense model reports routing_measured false rather than '
                      'zeros, and the record validates against its own fields',
                   1: 'a named check failed: the self-rejecting record, a silently dropped '
                      'layer, the residue field, or a stream that is not one JSON document'},
        'why': 'per-expert attribution is only possible because this lane records which experts '
               'fired, and the failure it is most likely to hide is a run that reports "no '
               'routing" when the router was there: the check drives both the read and the '
               'refusal, and proves the record round-trips',
    },
    {
        'name': 'glp_check',
        'cmd': ('{py}', 'scripts/glp_check.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'the projective container holds: emit/apply/bake all run, the mode '
                      'travels with the data, and both directions of the additive/projective '
                      'mistake are typed refusals',
                   1: 'a named check failed: a projective container read additively, an '
                      'unknown spec version, an unplaceable hook point, or a codec floor that '
                      'the bake did not publish'},
        'why': 'a glp container is the exact shape the additive direction path consumes, so the '
               'guard is the point: without it the tool answers a projective file with an '
               'additive edit and raises nothing',
    },
    {
        'name': 'relocate_check',
        'cmd': ('{py}', 'scripts/relocate_check.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'the relocate surface, both record forms, the four typed refusals and '
                      'one schema-valid document all hold with the model runtime blocked',
                   1: 'a named check failed: a refusal code, the schema gate, the --out bytes, '
                      'determinism, or a next line that does not parse'},
        'why': 'the per-expert report is quoted as evidence of whether an edit removed refusal '
               'or moved it, so its emit path, its refusals and its published schema have to be '
               'checked on a torch-free box: the check runs under the same meta-path blocker '
               'as help_audit and uses the .jsonl record form, so a torch-stub interpreter '
               'still proves the whole surface',
    },
    {
        'name': 'code_registry',
        'cmd': ('{py}', 'scripts/code_registry_check.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'one name, one meaning: no literal is claimed by two vocabularies that '
                      'were not declared as sharing it, every lane-owned prefix is registered, '
                      'and every lane table agrees with the registry',
                   1: 'a code is claimed by a vocabulary that is not declared, a lane-owned '
                      'prefix is unregistered, or a lane table and EXPLAINER disagree'},
        'why': 'a refusal is a promise: a reused name still parses and `explain-error` still '
               'answers, with the WRONG remedy (BAD_FIELD published as a plan-field code and '
               'reused for a loop field; NO_AXIS already emitted at gguf_native.py). The same '
               'gate catches a lane-owned code nobody registered, which degrades to '
               'INPUT_ERROR in the envelope',
    },
    # ---- extended: legitimate non-zero codes, or too slow for a round ------------------
    {
        'name': 'methodparity_report',
        'cmd': ('{py}', '-m', 'jdewitt.methodparity.report_doc', '--check'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'METHOD-PARITY.md re-renders to the committed bytes',
                   1: 'the page drifts from verification/p6-method-lab/report.json'},
        'why': 'p6 generates the method page; a hand-edited row is invisible without this',
    },
    {
        'name': 'assemble_packet_check',
        'cmd': ('{py}', 'verification/releases/qwen38-27b/assemble_packet.py', '--check'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every required wave is present and measured',
                   1: 'a required wave is present but has a measured problem',
                   2: 'the release spec is missing or is not a JSON object',
                   3: 'a required wave is missing, so no packet may be assembled yet'},
        'why': 'the 27B arm is retracted (status void): its bytes are a mirrored edit and no '
               'clean host rebuilds them, so there is no artifact identity to bind and 3 is the '
               'declared state, not a defect - the script now says RETRACTED and names the '
               'record instead of crashing on a spec that no longer declares an artifact',
    },
    {
        'name': 'gate_registry',
        # This check used to exist ONLY when it failed: the row was synthesised at report time
        # if an unregistered gate-shaped script turned up, so a passing registry was
        # indistinguishable from no registry at all. p2 read the absent row as "an unregistered
        # provenance_audit.py" on a base that predates the row for it. A check that appears only
        # when it is red cannot be read as green, which is the same defect as an unrun gate
        # vanishing from the output.
        'cmd': ('{py}', 'scripts/gate_all.py', '--check-registry'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every gate-shaped script in scripts/ is a row in this table or is named '
                      'in the ledger of known-unregistered ones',
                   1: 'a gate-shaped script exists that no row runs, so it is invisible to '
                      'every run of this table'},
        'why': 'a gate-shaped script outside the table is invisible to every run; the check is '
               'a row so that its passing is visible, not inferred from its absence',
    },
    {
        'name': 'provenance_audit',
        'cmd': ('{py}', 'scripts/provenance_audit.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every committed record names its base and the command that served it, '
                      'and the debt register has not grown',
                   1: 'a record is anonymous (no base, no serve argv) or the debt register grew: '
                      'debt may only shrink'},
        'why': 'p0: a board that cannot name the bytes it ran on and the argv that served them '
               'is a screen with no provenance. Registered here because a gate-shaped script '
               'outside the table is invisible to every run',
    },
    {
        'name': 'pytest_ratchet',
        'cmd': ('{py}', 'scripts/pytest_ratchet.py'),
        # 4.4 min alone, but a shared box running another suite at the same time took it
        # past the global 900 s and the row reported a timeout that was contention, not a
        # regression. A row whose cost is known gets its own budget instead of borrowing
        # the default; the default stays 900 s for everything cheap.
        'timeout': 2400,
        'group': _CORE, 'fast': False, 'green': 0,
        'expect': {0: 'failed+errors at or under the recorded ratchet, and collected has not '
                      'shrunk',
                   1: 'the failure count grew, or tests were deleted/skipped to hide one',
                   2: 'the suite could not be measured at all (no summary, crash, or a path '
                      'with a space in it)'},
        'why': 'release-0.3: pytest was in NO table, which is how 84 failing tests and 8 import '
               'errors coexisted with a green report. A ratchet, not a full pass, because a row '
               'that cannot be green is a row everyone learns to ignore. Runs from a git-archive '
               'copy under /tmp because a space in the worktree path corrupts judge readings; '
               'about 4.5 minutes, so --fast skips it',
    },
    {
        'name': 'rate_audit',
        'cmd': ('{py}', 'scripts/rate_audit.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'every published rate carries a resolvable directive and its identifiers '
                      'resolve against the artifact',
                   1: 'a page states a rate with no rate-audit directive, or a declared '
                      'identifier does not resolve'},
        'why': 'p0: a rate with no denominator, exclusions, judge identity and reasoning '
               'setting is prose, not a measurement. This row is RED on the tree at the commit '
               'it was added and that red is the finding',
    },
    {
        'name': 'readme_verbatim',
        'cmd': ('{py}', 'scripts/readme_verbatim.py'),
        'group': _CORE, 'fast': False, 'green': 0,
        'expect': {0: 'every fenced README command either runs or is marked exempt',
                   1: 'a fenced command failed, or a network/hub/device command is unmarked'},
        'why': 'p3: the README is run, not read - the only gate that treats documentation '
               'as an executable claim, and it found a command that had never worked. It is '
               'CORE and it is RED until the schema fix lands: a red that is true beats a '
               'green that never ran. Earlier this row sat in extended because its own state '
               'was red, and four lines still need marking. Preceding note kept for history: '
               'without pretending it passes',
    },
    {
        'name': 'reablate_check',
        'cmd': ('{py}', 'scripts/reablate_check.py'),
        'group': _CORE, 'fast': True, 'green': 0,
        'expect': {0: 'the loop sequence, its operand chain, every REABLATE_* code and the '
                      'decision table all hold',
                   1: 'a row inside the loop proof failed (the JSON document names which)'},
        'why': 'the ablate->repair->re-ablate loop is the only place a repair is asked whether it '
               'reinstated what the edit removed; the failure mode there is an unmeasured expert '
               'or board reading as a zero, and only a driven check can see that',
    },
    {
        'name': 'release_repro_audit',
        'cmd': ('{py}', 'scripts/release_repro_audit.py', '--all', '--json'),
        'group': _CORE, 'fast': False, 'green': 0,
        'expect': {0: 'every live record reproduces and every retraction is complete',
                   1: 'fail closed: a digest did not reproduce, or a claim survived a retraction',
                   2: 'the audit could not run',
                   3: 'incomplete: some record is short of the evidence its spec requires'},
        'why': 'was declared and then recorded NOT RUN for two rounds because 33 GB sounds '
               'like a disk cost; it is bytes to HASH, the digest cache makes a warm rerun '
               '0.27 s, and running it is what found the three defects it now checks: a '
               'cosine published over a mirrored edit, a contract naming eleven inputs no '
               'clone has, and two arms that should be retracted rather than failed. The cost '
               'is hashing only. Codes are its own documented contract, '
               'scripts/release_repro_audit.py:27; a run in which nothing passes is 3, not 0',
    },
)

# A declared code that is a state of the world, not a defect. Everything else that is not
# the green code is a regression, whether or not `expect` can name it.
TOLERATED = {
    # The 27B arm is failed(reproduction): its required waves are genuinely absent and the
    # spec declares that no arbitrary clean host returns its bytes, so "nothing may be
    # assembled yet" (3) is the correct answer, not a defect. assemble_packet now returns 3
    # for exactly those declared states and 1 for a present wave with a measured problem,
    # so 1 is no longer tolerated. 2 (no spec) is a regression.
    'assemble_packet_check': (3,),
    # 3 is "incomplete": short of evidence, not a digest that failed to reproduce. After the
    # severity fix in release.py a failure cannot hide inside this code, and PINNED below
    # makes the tolerance a count rather than a boolean.
    'release_repro_audit': (3,),
}

# A tolerated code is only tolerated at a pinned count, read from the gate's own --json.
# Pinned here; a record arriving or leaving incomplete changes the number and fails, which
# is the point: the tolerance states the tree it was granted on.
PINNED = {
    # 1 pass, 3 incomplete (external bytes not supplied here), 3 retracted. Pinned so an arm
    # arriving or leaving retracted changes the number and fails: "void" is a state someone
    # has to declare, and a silent slide into it is exactly what a pin catches.
    'release_repro_audit': {'fail': 0, 'incomplete': 3, 'void': 3},
}

# The table's own floor. A table that silently loses rows reports a pass over less than
# the gate set, which is the defect this file exists to prevent.
MIN_GATES = 13

# A gate-shaped script that is in scripts/ but in no row is invisible to every run. It is
# a finding unless it is named here, with the reason it is not part of the shipped set.
GATE_SHAPED = re.compile(r'_(audit|check|probe|verify|verbatim|diff|graph)\.py$')
# Gate-shaped scripts a row deliberately does not run, each with the reason and the gate
# that DOES cover its logic. A waiver is a claim that the script has no artifact-free run,
# not that its code is untested: write the covering gate in the value or the entry is
# silence wearing a reason.
WAIVED = {
    'scale_audit.py': (
        'needs --base and --edited, so there is no artifact-free run to put in the table; '
        'the engine it drives (jdewitt.scaleaudit) is gated by pytest_ratchet through '
        'tests/test_scale_band.py, which measures the factor from two files and fails an '
        'inversion, and the shipped-artifact case is re-derived by '
        'scripts/integrity_falsifiers.py --case S2/S3'),
}

# The gate-shaped scripts that existed before this table did, frozen here so they are
# visible debt rather than silence. Anything gate-shaped that is NOT in the table and NOT
# in this ledger is a finding and fails the run: that is how an always-failing probe can
# no longer sit in scripts/ invisible. Renaming or deleting one here is a deliberate act.
KNOWN_UNREGISTERED = (
    # Written on `repro/certify`, salvaged onto the landing without its producer, and it
    # used to die at import (`from jdewitt.board import provenance_reasons`). The producer
    # is landed now and the script runs, so what keeps it out of the table is its verdict,
    # not its code: 37 of 42 committed boards claim a clears/refuses their record cannot
    # support, so a `--check` row would be a permanent red for a data state. The row that
    # covers the same rule today is `provenance_audit`. Add the row and re-record the
    # boards together, or not at all.
    'board_provenance_audit.py',
    # Needs two operands (input, output): a comparison tool, not a self-running gate.
    # tests/test_vocab_restring.py is what covers it.
    'vocab_restring_check.py',
    'axis_audit.py',
    'bias_projection_check.py',
    'bigmodel_check.py',
    'build_ppl_probe.py',
    'capability_format_audit.py',
    'cascade_verify.py',
    'codec_solve_probe.py',
    'cpu_queue_audit.py',
    'denial_grammar_check.py',
    'directions_check.py',
    'eval_engine_check.py',
    'frames_check.py',
    'layout_verify_probe.py',
    'mla_hybrid_check.py',
    'moe_check.py',
    'mpoa_check.py',
    'p5_merge_verify.py',
    'pair_axis_check.py',
    'preset_check.py',
    'projection_modes_check.py',
    'publish_check.py',
    'qwen35_baseline_probe.py',
    'qwen35_lens_probe.py',
    'recipe_check.py',
    'refusal_shape_audit.py',
    'registry_escape_probe.py',
    'repack_check.py',
    'rounding_check.py',
    'router_check.py',
    'sae_contract_check.py',
    'safeio_probe.py',
    'scorers_check.py',
    'stream_check.py',
    'update_engine_check.py',
    'vocab_remap_audit.py',
    'whitened_fit_check.py',
)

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
    (('verification/**',), ('provenance_audit',),
     'every committed record must name its base and the argv that served it, or be in the '
     'debt register'),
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
    (('jdewitt/reablate.py', 'scripts/reablate_check.py', 'tests/test_reablate.py',
      'docs/REABLATE.md'), ('reablate_check', 'ruff'),
     'the closed loop: its sequence, its codes and the decision table it decides with'),
    (('jdewitt/**',), ('ruff', 'behavioral_smoke'), 'any package change can move a flow'),
    (('*.md', 'README*', 'docs/**'), ('evidence_map', 'digest_audit', 'absence_audit'),
     'prose may restate a count, quote a digest, or call a shipped method absent'),
)


def gate_scripts():
    """The script path each row runs, so a change to a gate's own code selects that gate."""
    mapping = {}
    for gate in GATES:
        for part in gate['cmd']:
            if part.endswith('.py') and ('/' in part) and not part.startswith('-'):
                mapping[part] = gate['name']
    return mapping


def unregistered():
    """Gate-shaped scripts in scripts/ that no row names, minus the waiver ledger."""
    known = {Path(path).name for path in gate_scripts()}
    return sorted(path.name for path in (ROOT / 'scripts').glob('*.py')
                  if GATE_SHAPED.search(path.name)
                  and path.name not in known and path.name not in WAIVED)


def self_check():
    """The table's own invariants. A table that lies about itself is worse than none."""
    problems, names = [], [gate['name'] for gate in GATES]
    if len(names) != len(set(names)):
        problems.append('duplicate gate name in the table')
    if len(GATES) < MIN_GATES:
        problems.append(f'only {len(GATES)} gates declared, floor is {MIN_GATES}: '
                        'a table that loses rows reports a pass over less than the gate set')
    for gate in GATES:
        tolerated = TOLERATED.get(gate['name'], ())
        if not gate['cmd']:
            problems.append(f"{gate['name']}: no command")
        if not gate.get('why'):
            problems.append(f"{gate['name']}: no reason recorded")
        if gate['green'] not in gate['expect']:
            problems.append(f"{gate['name']}: green {gate['green']} is not a declared code")
        if gate['green'] in tolerated:
            problems.append(f"{gate['name']}: green {gate['green']} is also tolerated, so a "
                            'green run and a defect are the same exit code')
        stray = sorted(set(tolerated) - set(gate['expect']))
        if stray:
            problems.append(f"{gate['name']}: tolerated {stray} not declared in expect")
    for name in PINNED:
        if name not in names:
            problems.append(f'PINNED names {name}, which is not a gate')
    for name in WAIVED:
        if name not in {Path(path).name for path in gate_scripts()}:
            pass  # a waiver for a script that is not a gate is fine; it is documentation
    return problems


def gates_for(paths):
    """The gate names a set of touched paths implies, in table order."""
    chosen, scripts = set(), gate_scripts()
    for path in paths:
        if path in scripts:
            # Changing a gate's own implementation must select that gate: mapping
            # scripts/** to ruff alone meant a change to digest_audit.py ran only lint.
            chosen.update({scripts[path], 'ruff'})
            continue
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


def describe_selection(args) -> str:
    """The scope of this run, in words, so a green can never be quoted without it.

    Five declared rows sat behind --extended and never ran in a round that was reported as
    "15/15 green". A count without its selection is not a weaker claim, it is a different
    one, so every run prints this line and the JSON carries it.
    """
    if args.paths:
        return f'--paths {len(args.paths)} path(s)'
    if args.since:
        return f'--since {args.since}'
    if args.extended:
        return '--extended (every declared row)'
    if args.fast:
        return '--fast (core rows that are cheap)'
    return 'core (default; the slow and 33 GB rows are NOT included)'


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
    ap.add_argument('--timeout', type=float, default=900.0,
                    help='seconds any single gate may run before it is a regression (default 900)')
    ap.add_argument('--list-unregistered', action='store_true',
                    help='print gate-shaped scripts that no row names, then exit')
    ap.add_argument('--check-registry', action='store_true',
                    help='exit 0 when every gate-shaped script is a row or ledgered, else 1 '
                         '(the body of the gate_registry row)')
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

    if args.list_unregistered:
        for name in unregistered():
            print(f'{name}{"  (in the ledger)" if name in KNOWN_UNREGISTERED else "  (FINDING)"}')
        return 0

    if args.check_registry:
        fresh = [name for name in unregistered() if name not in KNOWN_UNREGISTERED]
        if fresh:
            print('gate-shaped and in no row: ' + ', '.join(fresh))
            print('  either add a row, or name it in KNOWN_UNREGISTERED with the gate that '
                  'covers its logic; a script no row runs is invisible to every run of this '
                  'table')
            return 1
        print(f'every gate-shaped script in scripts/ is a row in this table or in the ledger '
              f'({len(unregistered())} known-unregistered, 0 findings)')
        return 0

    problems = self_check()
    if problems:
        print('refusing to run: the gate table contradicts itself, so its verdict would '
              'mean nothing.', file=sys.stderr)
        for problem in problems:
            print(f'  {problem}', file=sys.stderr)
        return 6

    if args.since and not git('rev-parse', '--verify', '--quiet', f'{args.since}^{{commit}}'):
        print(f'refusing to run: --since {args.since} is not a commit in this clone. An empty '
              'diff is not a pass, and a typo or a shallow clone must never look green.',
              file=sys.stderr)
        return 5

    if dirty and not args.allow_dirty:
        print(f'refusing to gate a dirty tree: HEAD is {sha} ({subject}) but the working '
              'tree has changes, so no result here is a claim about a commit.',
              file=sys.stderr)
        for line in git('status', '--porcelain').splitlines():
            print(f'  {line}', file=sys.stderr)
        print('  commit, stash or pass --allow-dirty', file=sys.stderr)
        return 3

    chosen = selection(args)
    if not chosen:
        print('refusing to run: the selection is empty, so there is nothing to report. A run '
              'over zero gates is not a pass - it is the absence of a verdict.',
              file=sys.stderr)
        return 5
    env = child_env(overlay)
    scope = describe_selection(args)
    declared = [gate['name'] for gate in GATES]
    skipped = [gate['name'] for gate in GATES if gate not in chosen]
    if not args.json:
        print(f'== interpreter {interpreter} [{deps}]')
        print(f'== commit {sha} ({subject[:70]})')
        print(f'== selection {scope}: {len(chosen)} of {len(declared)} declared rows run')
        if skipped:
            print(f'== NOT RUN this round ({len(skipped)}): '
                  + ', '.join(f'{name} [{next(g["group"] for g in GATES if g["name"] == name)}]'
                              for name in skipped))
            print('   an unrun gate is not a green gate; the verdict below is scoped to the '
                  'selection, not to the table')

    results = []
    fresh = [name for name in unregistered() if name not in KNOWN_UNREGISTERED]
    if fresh:
        results.append({'name': 'gate_registry', 'cmd': ['(table)'], 'rc': 1,
                        'status': 'regression', 'green': 0, 'tolerated': [],
                        'expect': {'0': 'every gate-shaped script is in the table or the ledger'},
                        'why': 'a gate-shaped script no row runs is invisible to every gate',
                        'last_line': 'gate-shaped and in no row: ' + ', '.join(fresh)})
    for gate in chosen:
        cmd = resolved(gate['cmd'], interpreter)
        try:
            budget = min(args.timeout, gate['timeout']) if gate.get('timeout') else args.timeout
            done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env,
                                  stdin=subprocess.DEVNULL, timeout=budget)
            rc, out = done.returncode, (done.stdout or '') + (done.stderr or '')
        except subprocess.TimeoutExpired:
            rc, out = 'timeout', f'{gate["name"]}: exceeded {budget}s and was killed\n'
        except FileNotFoundError:
            rc, out = 127, f'{cmd[0]}: not found on PATH\n'
        tolerated_codes = TOLERATED.get(gate['name'], ())
        status = ('pass' if rc == gate['green']
                  else 'declared' if rc in tolerated_codes else 'regression')
        if status == 'declared' and gate['name'] in PINNED:
            # A tolerated code is only tolerated at the pinned counts it was granted on.
            try:
                payload = json.loads(out[out.index('{'):]) if '[' not in out[:out.index('{')] else json.loads(out)
                rows = payload if isinstance(payload, list) else [payload]
                counts = {}
                for row in rows:
                    verdict = row.get('verdict')
                    counts[verdict] = counts.get(verdict, 0) + 1
                want = PINNED[gate['name']]
                off = {key: (counts.get(key, 0), value) for key, value in want.items()
                       if counts.get(key, 0) != value}
                if off:
                    status = 'regression'
                    out += (f'{gate["name"]}: tolerated code {rc} but the counts moved '
                            f'{{name: (found, pinned)}} = {off}\n')
            except (ValueError, AttributeError):
                status = 'regression'
                out += f'{gate["name"]}: tolerated code {rc} without parseable counts\n'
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
                          'selection': scope, 'declared_rows': len(declared),
                          'rows_run': [gate['name'] for gate in chosen],
                          'rows_not_run': skipped,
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
        # The same trick evidence_map.py uses, for the same reason: a gate set that is
        # habitually read with `tail -3` must put its verdict where a tail cannot miss it,
        # and name the gates that are not green instead of leaving them above the fold.
        not_green = ','.join(r['name'] for r in declared_red + regressions) or 'none'
        print(f'gates: {passed}/{len(results)} green, {len(declared_red)} declared, '
              f'{len(regressions)} regression (not green: {not_green}) exit={verdict}')
    return verdict


if __name__ == '__main__':
    raise SystemExit(main())
