#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate, render and enforce the capability matrix: what this tool can do, to what.

The complaint this exists for is not that a capability is missing. It is that no one
place can enumerate the capabilities this tree HAS: 142 CLI verbs, 18 method rows, 31
registered architectures, five declared extras, a gate registry, script-only paths
(`scripts/p5_sae_train.py`, the methodparity lab) and one verb (`evaluate`) that the
parser declares and no branch of `main()` names. An agent reading documentation cold
cannot answer "what can this tool do to this artifact, on this machine, right now"
without reading the source, and the page it does read is not authoritative:
`docs/AGENT-FIRST.md` names `spanfit` and `certify` as steps and neither is a verb.

So the answer is an artifact, generated rather than written:

  ``jdewitt/assets/capability-matrix.json``  one row per user-facing capability
  ``docs/CAPABILITIES.md``                   the human projection of the same rows

This program is the only thing that produces either, and it is also the freshness
gate that keeps them from rotting.

WHERE A ROW COMES FROM. Nothing in the JSON is typed by hand except two taxonomies
(which agent question a verb answers, and what kind of file an artifact flag names).
Both are coverage-gated, so a new verb cannot land without being classified:

  * **The verbs.** ``jdewitt.cli.build_parser()`` -> ``command_manifest(parser)``, the
    same live self-description ``jdewitt commands`` prints. Each verb's ``summary`` is
    the parser's own help; its ``arguments`` are read to derive what it operates on.
  * **The dispatch.** ``jdewitt/cli.py`` is parsed with ``ast``: for every branch of
    ``main()`` whose test names a command, the modules that branch imports are that
    command's handler. A command no branch names is attributed to the chain's terminal
    ``else`` and reported as ``dispatch: "implicit"`` -- which is how ``evaluate`` is
    dispatched, so a verb added to the parser without a branch silently inherits the
    evaluate lane instead of refusing.
  * **The needs.** Handler modules are closed over their own module-scope imports
    (``jdewitt/x.py`` importing ``torch`` makes every command that dispatches to ``x``
    need the ``fit`` extra), and each third-party root is mapped to an extra by
    ``jdewitt.errors.EXTRA_FOR_MODULE`` / ``FIT_MODULES`` -- the same table the CLI's
    ``EXTRA_MISSING`` refusal uses to name the install line. Extras themselves are read
    from ``pyproject.toml``.
  * **The methods.** ``jdewitt.methods.method_catalog()``, including the rows it marks
    ``lab-reference-only`` (no edit flag) and ``rejected``. A method row inherits the
    ``needs`` of the verb its entry point names, so "this method needs the fit extra"
    is the verb's fact rather than a guess.
  * **The architectures.** ``jdewitt/assets/architecture-inventory.json``, collapsed by
    status: no row claims more than the inventory does.
  * **The scripts.** Any ``scripts/*.py`` a live surface names that no verb covers.
  * **The gates.** ``scripts/gate_all.py``'s ``GATES`` table, read as a literal and
    listed in ``surfaces`` so the matrix says which check backs which family.

``usable_now`` is computed on the running interpreter from ``needs``: a row whose extra
is not importable is ``usable_now: false`` with the missing package named in
``uses_missing``, never dropped. So ``uses_missing`` carries either one of the
``needs`` entries (an install fact) or a ``status:`` entry, which is the one other way
a row can be unusable: a method the catalog rejects, or one with no entry point. A
served model and a device are install facts too now (``external:``, ``device:``), so a
row is unusable for exactly the reasons it lists and nothing else.

THE FRESHNESS GATE, AND WHY IT IS MACHINE-INDEPENDENT. ``--check`` re-derives the
matrix from the current tree and compares it to the committed file:

  * every tree-derived field must match byte for byte, which is what makes this
    un-rottable: change a help string, add a verb, fix a dispatch branch, and the
    committed matrix is stale until it is regenerated;
  * ``usable_now`` is re-derived from the *committed* ``environment`` block, so a host
    with a different set of extras does not turn the gate red; when the live
    interpreter differs, the difference is reported as ``environment_drift`` and the
    numbers in ``docs/CAPABILITIES.md`` stay true of the host the file records.

Usage:
    python scripts/capability_matrix_check.py            # the matrix, as JSON
    python scripts/capability_matrix_check.py --write    # regenerate both artifacts
    python scripts/capability_matrix_check.py --check    # the freshness gate
    python scripts/capability_matrix_check.py --check --json
    python scripts/capability_matrix_check.py --write --probe-device

Exit codes: 0 the artifacts agree with the tree, 1 they do not (or a check failed),
2 the matrix could not be built at all.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The tree under audit, never an installed copy: every jdewitt import below is a fact
# about THIS checkout, and a `pip install -e`-less interpreter that also has the package
# in site-packages would otherwise answer for the wrong source.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MATRIX_PATH = ROOT / 'jdewitt' / 'assets' / 'capability-matrix.json'
DOC_PATH = ROOT / 'docs' / 'CAPABILITIES.md'
SCHEMA = 'capability-matrix/1'
# How a group reads: the verbs an agent can type first, then the rows that are not a
# verb, so nothing is buried behind a surface it cannot reach.
SURFACE_ORDER = {'cli': 0, 'method': 1, 'script': 2, 'architecture': 3}

# The only two hand-maintained tables in this file. Both are taxonomies, not rows:
# INTENT_OF answers "which question is this verb an answer to", KIND_OF_DEST names what
# an artifact flag points at. Coverage checks in check() hold them to the live surface:
# a verb with no intent, an intent naming a verb that no longer exists, or a path flag
# that resolves to no kind is a failure, not a silent 'other'.
INTENTS = (
    ('decide', 'Can this artifact be edited here, right now?',
     'read-only checks, preflight, provenance, layout and schema validation: what the '
     'tool knows about the artifact before anything is written'),
    ('direction', 'Where does the direction to remove come from?',
     'capture, fit and the site-ranking operators that produce or import a direction'),
    ('search', 'Which edit settings, and can I replay them?',
     'searches over the edit space, and the plan/recipe/bank registry that makes a '
     'finished setting reusable'),
    ('edit', 'Write the edited artifact.',
     'every writer: quantized and safetensors lanes, vocabulary edits, the one-command '
     'flow, and the runtime and grammar paths that do not ship bytes'),
    ('runtime', 'Can this edit run without writing a byte?',
     'steering applied at the runtime or at a container the runtime reads: the arm is '
     'resolved, served or handed on, and no artifact in this tree is rewritten'),
    ('measure', 'What did the edit actually do?',
     'boards, judges, screens, benchmark harnesses and the reports over saved readings'),
    ('revert', 'Undo it, and prove the undo.',
     'the restore paths, and the repair for an edit that collapsed a token'),
    ('compare', 'How do two artifacts, suites or studies differ?',
     'pairwise diffs and paired statistics over artifacts and saved readings'),
    ('inputs', 'Assemble what those steps read.',
     'corpora, suites, fixtures, presets and provenance imports'),
    ('release', 'Package, label and publish it.',
     'release records, signatures, cards, publish and the space loop'),
    ('track', 'Follow a run that is already going.',
     'read-only status over run directories, events and study databases'),
    ('self', 'Ask the tool about its own surface.',
     'self-description: the command surface, the method table, the error codes and the '
     'architecture inventory'),
)
INTENT_ORDER = {name: index for index, (name, _question, _note) in enumerate(INTENTS)}

INTENT_OF = {
    # self-description
    'about': 'self', 'commands': 'self', 'methods': 'self', 'schemas': 'self',
    'explain-error': 'self', 'architectures': 'self',
    # `capability-matrix` prints the artifact this table classifies, so it is the same
    # question ("what can this tool do?") asked once more; the coverage gate refuses a verb
    # that lands unclassified, and the dispatch lane landed this one.
    'capability-matrix': 'self',
    # decide
    'doctor': 'decide', 'inspect': 'decide', 'discover-graph': 'decide',
    'route': 'decide', 'describe-run': 'decide', 'validate-run': 'decide',
    'validate-auto': 'decide', 'validate-tree': 'decide', 'validate-import': 'decide',
    'verify-read': 'decide', 'gguf-inspect': 'decide', 'bank-check': 'decide',
    # direction
    'capture': 'direction', 'fit': 'direction', 'rdo-pt': 'direction',
    'reprobe': 'direction', 'ablagent-import': 'direction', 'axis-combine': 'direction',
    'direction-export': 'direction', 'sensitivity': 'direction', 'layerprobe': 'direction',
    'attribute': 'direction', 'patching': 'direction', 'graph-audit': 'direction',
    # search
    'search': 'search', 'gguf-search': 'search', 'sweep': 'search', 'tune': 'search',
    'auto': 'search', 'abliterate': 'search', 'tree-search': 'search',
    'tree-ranker-data': 'search', 'tree-ranker-train': 'search',
    'tree-ranker-audit': 'search', 'plan': 'search', 'plan-bundle': 'search',
    'plan-list': 'search', 'plan-load': 'search', 'plan-prune': 'search',
    'plan-register': 'search', 'plan-show': 'search', 'plan-unbundle': 'search',
    'recipe': 'search',
    # edit
    'edit': 'edit', 'edit-quantized': 'edit', 'gguf-edit': 'edit', 'train': 'direction',
    'vocab-restring': 'edit',
    'gguf-stream-edit': 'edit', 'gguf-meta': 'edit', 'fp8-edit': 'edit',
    'fp4-edit': 'edit', 'nf4-edit': 'edit', 'safetensors-apply': 'edit',
    'gguf-delta-pack': 'edit', 'bank-apply': 'edit', 'requant': 'edit',
    'axis-lora': 'edit', 'export-hf': 'edit', 'export-lora': 'edit',
    'export-mlx': 'edit', 'export-vllm': 'edit',
    'grammar': 'edit', 'run': 'edit', 'quickstart': 'edit',
    # `glp` is three verbs behind one name (emit / bake / apply) and its defining act is
    # turning a portable container into the operator that runs: `apply` writes nothing but
    # the serve-hf line, and `bake` is the same operator projected into bytes. Filed under
    # `runtime` for that reason, with the two sub-verbs that belong elsewhere recorded in
    # INTENT_BY_SUBCOMMAND below -- and `serve-hf`, the lane `apply` hands to, moves here
    # from `edit` because it also writes no artifact. It was misfiled: "Write the edited
    # artifact" cannot hold a verb that reads a checkpoint and steers it at a hook.
    'glp': 'runtime', 'serve-hf': 'runtime',
    'vocab-centroid': 'edit', 'vocab-conjugate': 'edit', 'vocab-delete': 'edit',
    'vocab-onset-orth': 'edit', 'vocab-remap': 'edit',
    # measure
    'board': 'measure', 'score': 'measure', 'evaluate': 'measure', 'screen': 'measure',
    'judge': 'measure', 'judge-ensemble': 'measure', 'bench': 'measure',
    'generate': 'measure', 'batch-probe': 'measure', 'export-smoke': 'measure',
    'over-refusal': 'measure', 'eval-shift': 'measure', 'verdict-audit': 'measure',
    'reasoning-audit': 'measure', 'calibration-report': 'measure',
    'robustness-report': 'measure', 'family-decay': 'measure', 'pareto': 'measure',
    'report': 'measure', 'scale-audit': 'measure', 'quants-audit': 'measure',
    'score-sensitivity': 'measure', 'verify': 'measure', 'verify-artifact': 'measure',
    'verify-release': 'measure',
    # revert
    'gguf-revert': 'revert', 'gguf-stream-revert': 'revert', 'vocab-repair': 'revert',
    # compare
    'pt-diff': 'compare', 'gguf-tensor-diff': 'compare', 'safetensors-diff': 'compare',
    'release-diff': 'compare', 'suite-diff': 'compare', 'suite-near-dup': 'compare',
    'suite-stats': 'compare', 'suites-compare': 'compare', 'score-compare': 'compare',
    'studies-compare': 'compare',
    # inputs
    'corpus-cache': 'inputs', 'hub-census': 'inputs', 'import-suite': 'inputs',
    'presets': 'inputs', 'layout-fixtures': 'inputs', 'bind-tree-lens': 'inputs',
    'xstest': 'inputs', 'multilingual': 'inputs',
    # release
    'release-assemble': 'release', 'release-certify': 'release',
    'release-claims': 'release', 'release-keygen': 'release', 'release-matrix': 'release',
    'release-repro': 'release', 'release-sign': 'release',
    'release-verify-signature': 'release', 'claim-add': 'release', 'publish': 'release',
    'space-dry-run': 'release', 'adapter-card': 'release',
    # the two verbs the method-dispatch and relocation lanes added. `relocate` reads two
    # capture records files and answers "did the edit remove refusal, or move it?" -- it
    # writes no artifact, so it is a measurement, and it sits with board/scale-audit/
    # family-decay rather than with the writers it inspects. `method` is a door over the
    # catalogue: every row it can run is owned by another verb (`methods` prints it under
    # `reachable_by`), so grouping it under `self` keeps the "what can this tool do"
    # groups free of a second name for work already listed there.
    'relocate': 'measure', 'method': 'self',
    # track
    'run-ls': 'track', 'run-doctor': 'track', 'run-events': 'track',
    'run-status': 'track', 'run-cancel': 'track', 'status': 'track',
    'studies': 'track', 'study-metrics': 'track',
}

# A verb is one intent, but a verb that ships several ACTS behind one name is not: `glp
# emit` writes a direction container, `glp bake` writes a weight plan and `glp apply`
# writes no artifact at all. Filing the verb under one of the three would hide the other
# two from the group an agent is searching, so the sub-verbs are recorded here, printed
# on the row, cross-listed in each group they belong to, and gated: an entry must name a
# real sub-verb of a real verb, its intent must be one of the declared intents, and the
# verb's own intent must be one of the intents its sub-verbs carry.
INTENT_BY_SUBCOMMAND = {
    ('glp', 'emit'): 'direction',    # fitted axis -> portable container (the projective
                                     # twin of `direction-export`)
    ('glp', 'bake'): 'edit',         # container -> weight plan / deltas over an artifact
    ('glp', 'apply'): 'runtime',     # container -> the serve-hf arm; writes nothing
}

# What a path flag points at. Kinds are a closed vocabulary so one row can be compared
# to another; `other` is the honest fallback and the coverage check reports every flag
# that lands there rather than guessing.
KIND_OF_DEST = {
    # quantized artifacts and their deltas
    'gguf': 'gguf', 'artifact': 'gguf', 'weights': 'gguf', 'pristine': 'gguf',
    'edited': 'gguf', 'other': 'gguf', 'base': 'gguf', 'adapter': 'gguf',
    'twin': 'gguf', 'merge_gguf': 'gguf', 'draft': 'gguf', 'out_gguf': 'gguf',
    'delta_gguf': 'gguf-delta', 'delta': 'tensor-delta', 'edits': 'tensor-delta',
    # checkpoint-shaped inputs
    'model': 'hf-checkpoint', 'model_dir': 'hf-checkpoint',
    'processor_from': 'hf-checkpoint', 'tokenizer_from': 'hf-checkpoint',
    'source': 'safetensors',
    # a plan: everything that says WHICH direction to apply where
    'records': 'records', 'axes': 'axes', 'axis': 'axes', 'a': 'axes', 'b': 'axes',
    'apply_axis': 'axes', 'lora_axis': 'axes', 'moe_axes': 'axes',
    'axis_from_twin': 'axes', 'biproject_basis': 'axes', 'protect_basis': 'axes',
    'bank': 'bank', 'plan': 'plan', 'bundle': 'plan', 'config': 'plan',
    'spec': 'plan', 'manifest': 'plan', 'conditional_spec': 'plan',
    'defaults': 'plan', 'registry': 'registry', 'scorers': 'config',
    'patching': 'report', 'attribution': 'report', 'layerprobe': 'report',
    'search': 'report', 'sensitivity': 'report', 'gates': 'report',
    # corpora and readings
    'suite': 'corpus', 'suites': 'corpus', 'corpus': 'corpus', 'answers': 'corpus',
    'prompts': 'corpus', 'harmful': 'corpus', 'harmless': 'corpus',
    'fit_harmful': 'corpus', 'fit_harmless': 'corpus', 'controls': 'corpus',
    'control_base': 'corpus', 'holdout': 'corpus', 'contrast_suite': 'corpus',
    'suite_contrast': 'corpus', 'families': 'corpus', 'affirmative': 'corpus',
    'base_answers': 'corpus', 'mirror_answers': 'corpus', 'frame_file': 'corpus',
    'census': 'corpus', 'table': 'corpus', 'states': 'states', 'pairs_out': 'corpus',
    'labels_out': 'corpus',
    # reports and receipts
    'report': 'report', 'reports': 'report', 'board': 'report', 'evidence': 'report',
    'evaluation': 'report', 'scores': 'report', 'ledger': 'report',
    'calibration': 'report', 'claim': 'report', 'sidecar': 'sidecar', 'json': 'report',
    'manifest_out': 'report', 'probe_margin': 'report', 'probe_tokens': 'report',
    'read_reports': 'report', 'provenance': 'report', 'journal': 'report',
    'judge_artifact': 'report',
    'summary_out': 'report', 'write_report': 'report', 'board_out': 'report',
    # directories, and the single files that are not artifacts
    'workdir': 'run-dir', 'out': 'out', 'output': 'out', 'directory': 'run-dir',
    'run': 'run-dir', 'run_output': 'run-dir', 'root': 'run-dir',
    'lora_workdir': 'run-dir', 'dequant_cache': 'run-dir', 'into': 'run-dir',
    'schema_dir': 'run-dir', 'fixture': 'fixture', 'paths': 'run-dir',
    'records_out': 'records', 'fit_out': 'run-dir', 'revert_out': 'artifact',
    'revert': 'artifact', 'revert_path': 'sidecar',
    'doc': 'document', 'readme': 'document', 'map': 'document',
    'markdown': 'document', 'plans': 'plan', 'recipe': 'plan', 'recipes': 'plan',
    'write_doc': 'document', 'matrix': 'report',
    # The GLP container: a portable per-layer direction set plus the operator it is meant
    # for. It says WHICH direction to apply where, exactly like a plan or a bank, so it
    # maps to that label -- but it is its own kind, because `direction-export` writes an
    # axis and this writes a container that also carries the operator.
    'glp': 'direction-container',
    'answer_files': 'corpus', 'fitted': 'run-dir', 'held': 'run-dir', 'eval': 'report',
    'model_id': 'hf-checkpoint',
    'card_out': 'document', 'model_identity': 'document',
    # external binaries and keys
    'serve': 'external-binary', 'serve_lib': 'external-binary',
    'server': 'external-binary', 'llama_server': 'external-binary',
    'quantizer': 'external-binary', 'converter': 'external-binary',
    'converter_python': 'external-binary', 'perplexity': 'external-binary',
    'key': 'key', 'secret': 'key', 'public': 'key',
    # remaining single-file operands, resolved by help text when ambiguous
    'file': 'artifact', 'before': 'artifact', 'after': 'artifact',
    'left': 'artifact', 'right': 'artifact', 'lens': 'artifact', 'check': 'artifact',
    'input': 'artifact', 'plan_out': 'plan',
}
# Dests whose meaning changes between commands, resolved from the flag's own help.
REFINE = {
    'model': ((r'\bgguf\b', 'gguf'), (r'hub|checkpoint|transformers|hf', 'hf-checkpoint')),
    'file': ((r'\bgguf\b', 'gguf'), (r'safetensors', 'safetensors'), (r'jsonl', 'corpus')),
    'directory': ((r'\bgguf\b', 'gguf'), (r'plan', 'plan'), (r'json', 'report'),
                  (r'run|output', 'run-dir')),
    'input': ((r'\bgguf\b', 'gguf'), (r'safetensors', 'safetensors'), (r'npy', 'tensor-delta')),
    'check': ((r'\bgguf\b', 'gguf'),),
    # `relocate` reads capture records, not artifacts, through flags every other verb
    # points at a GGUF: the help text is the only place that difference is written down.
    'base': ((r'records', 'records'), (r'\bgguf\b', 'gguf')),
    'edited': ((r'records', 'records'), (r'\bgguf\b', 'gguf')),
    'pristine': ((r'records', 'records'), (r'\bgguf\b', 'gguf')),
    'artifact': ((r'safetensors', 'safetensors'), (r'hf |checkpoint', 'hf-checkpoint')),
}
# The dests that are ALWAYS a written path, whatever the help says.
WRITTEN_DESTS = frozenset({
    'out', 'output', 'out_gguf', 'pairs_out', 'labels_out', 'manifest_out',
    'records_out', 'plan_out', 'board_out', 'fit_out', 'card_out', 'summary_out',
    'write_report', 'revert_out', 'schema_dir', 'into', 'json', 'doc', 'map',
})
# A flag whose dest says nothing still has a shape; these keywords resolve the
# residual cases without a per-command table.
HELP_KINDS = (
    (r'\bcontainer\b', 'direction-container'),
    (r'\bgguf\b', 'gguf'),
    (r'safetensors', 'safetensors'),
    (r'\b(axis|axes)\b', 'axes'),
    (r'\brecords\b', 'records'),
    (r'\bbank\b', 'bank'),
    (r'\bjsonl\b', 'corpus'),
    (r'\bplan (file|json)\b|\bplan\b(?= json)', 'plan'),
    (r'\b(json|report|packet|manifest)\b', 'report'),
    (r'\b(dire(cto)?ry|folder|workdir)\b', 'run-dir'),
    (r'\b(server|binary|executable)\b', 'external-binary'),
)
# A row whose reading needs a program rather than a Python package. `usable_now`
# probes these on PATH, so `board` says so instead of pretending a server exists.
EXTERNAL_BINARIES = {
    'serve': 'llama-server', 'server': 'llama-server', 'llama_server': 'llama-server',
}
CORE_MODULES = frozenset({'numpy', 'gguf'})
STDLIB = frozenset(getattr(sys, 'stdlib_module_names', ()))


# --------------------------------------------------------------------------------------
# live surfaces
# --------------------------------------------------------------------------------------
def repo_modules():
    """Every `jdewitt` module name, so an intra-package import is not called third-party."""
    return frozenset(path.stem for path in (ROOT / 'jdewitt').glob('*.py')
                     if path.stem not in ('__init__', '__main__'))


IMPORT_CACHE = {}
LAZY_CACHE = {}
FUNCTION_CACHE = {}
DEFINED_CACHE = {}


def module_scope_imports(module, modules):
    """(intra-package modules, third-party roots) imported at module scope by `module`.

    Memoised: 142 verbs close over ~140 modules and each file is parsed once, because
    a per-command parse of the whole package is a 10-second gate and this one runs on
    every commit.
    """
    if module in IMPORT_CACHE:
        return IMPORT_CACHE[module]
    IMPORT_CACHE[module] = _module_scope_imports(module, modules)
    return IMPORT_CACHE[module]


def _module_scope_imports(module, modules):
    path = ROOT / 'jdewitt' / f'{module}.py'
    if not path.is_file():
        return frozenset(), frozenset()
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    inside, outside = set(), set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots = [alias.name.split('.')[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = ([node.module.split('.')[0]]
                     if node.module is not None and node.level <= 1 else [])
        else:
            continue
        for root in roots:
            if root in modules:
                inside.add(root)
            elif root in STDLIB or root in CORE_MODULES:
                continue
            else:
                outside.add(root)
    return frozenset(inside), frozenset(outside)


def _command_names(test, job_commands):
    """Command names a dispatch test matches: `== 'x'`, `in {..}`, `in JOB_COMMANDS`."""
    names = set()
    for node in ast.walk(test):
        if not (isinstance(node, ast.Compare) and isinstance(node.left, ast.Attribute)
                and node.left.attr == 'command'):
            continue
        for operator, comparator in zip(node.ops, node.comparators):
            if isinstance(operator, ast.Eq) and isinstance(comparator, ast.Constant) \
                    and isinstance(comparator.value, str):
                names.add(comparator.value)
            elif isinstance(operator, ast.In):
                if isinstance(comparator, (ast.Set, ast.Tuple, ast.List)):
                    names.update(element.value for element in comparator.elts
                                 if isinstance(element, ast.Constant)
                                 and isinstance(element.value, str))
                elif isinstance(comparator, ast.Name) and comparator.id == 'JOB_COMMANDS':
                    names.update(job_commands)
    return names


def _imported_modules(nodes):
    """Package-relative and absolute modules imported anywhere under `nodes`.

    ``from . import recipes`` carries no ``module``, so the names are the modules: a
    reader that only looks at ``ImportFrom.module`` reports `plan` and `recipe` as
    dispatching to nothing, and their rows then lose the extras they really need.
    """
    modules = set()
    for node in ast.walk(nodes if isinstance(nodes, ast.AST)
                         else ast.Module(body=list(nodes), type_ignores=[])):
        if isinstance(node, ast.ImportFrom):
            if node.level <= 1:
                if node.module:
                    modules.add(node.module.split('.')[0])
                else:
                    modules.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.Import):
            modules.update(alias.name.split('.')[0] for alias in node.names)
    return modules


def _cli_function_imports(tree, names):
    """Modules imported by cli.py functions of these names (the `plan_command` shape).

    `plan_command` and `command_manifest` are defined at module scope beside `main()`,
    not inside it, so the search is the whole file: looking only under `main` reports
    `plan`, `recipe` and `commands` as dispatching to nothing.
    """
    functions = [node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    return _imported_modules(functions)


def dispatch_map(command_names):
    """({command: [modules]}, {commands no branch names}, [terminal-else modules]).

    The terminal `else` of `main()`'s chain is the `evaluate` lane, so a command that
    appears in the parser and in no branch of `main()` is dispatched there by
    accident. It is reported as `implicit` rather than given a branch it does not have.
    """
    from jdewitt.arguments import JOB_COMMANDS
    source = (ROOT / 'jdewitt' / 'cli.py').read_text(encoding='utf-8')
    tree = ast.parse(source, filename='jdewitt/cli.py')
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    modules_of = repo_modules()
    found = {}
    for node in ast.walk(main):
        if not isinstance(node, ast.If):
            continue
        names = _command_names(node.test, set(JOB_COMMANDS))
        if not names:
            continue
        branch = _imported_modules(node.body)
        if not branch:
            called = {call.func.id for call in ast.walk(ast.Module(body=node.body,
                                                                  type_ignores=[]))
                      if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)}
            branch = _cli_function_imports(tree, called) if called else set()
        for name in names:
            found.setdefault(name, set()).update(branch & modules_of)
    terminal = []
    for node in ast.walk(main):
        if not isinstance(node, ast.Try):
            continue
        for statement in node.body:
            if not isinstance(statement, ast.If):
                continue
            tail = statement
            # An `elif` is an If whose test matches `args.command`; the chain's `else`
            # body is whatever follows the last one and may itself START with an If, so
            # structure alone cannot tell them apart. The test can.
            while tail.orelse and isinstance(tail.orelse[0], ast.If) \
                    and _command_names(tail.orelse[0].test, set(JOB_COMMANDS)):
                tail = tail.orelse[0]
            if tail.orelse:
                terminal = sorted(_imported_modules(tail.orelse) & modules_of)
        break
    implicit = {name for name in command_names if name not in found}
    without = {name for name in command_names if not found.get(name)}
    return ({name: sorted(module) for name, module in found.items()}, implicit,
            without, terminal)


def module_closure(seeds, modules):
    """Close handler modules over their own module-scope intra-package imports."""
    seen, third, frontier = set(), set(), set(seeds)
    while frontier:
        nxt = set()
        for module in sorted(frontier):
            if module in seen:
                continue
            seen.add(module)
            inside, outside = module_scope_imports(module, modules)
            third |= outside
            nxt |= set(inside)
        frontier = nxt - seen
    return sorted(seen), sorted(third)


def lazy_imports(module, modules, depth=2):
    """Third-party roots the code `module` runs imports, following the call sites.

    The difference is load-bearing and this tree uses it on purpose: `serve_hf` imports
    torch inside the function that runs the model, so `import jdewitt.serve_hf` costs
    nothing and the command still cannot run without torch. A module-scope closure
    answers "does running this command import torch"; this answers "will its work reach
    torch", and it is reported as a may, because a branch not taken costs nothing.

    FOLLOWING THE CALL SITE IS THE WHOLE POINT. A deferred import does not have to live
    in the module a command dispatches to: `capture` imports `render_chat` from `chat`,
    and `chat.render_chat` is where `jinja2.exceptions` is imported. Reading only
    `capture.py`'s own function bodies reported that dependency NOWHERE -- not as a need,
    not as a may -- so the one page an agent reads to find out what `capture` costs
    omitted it. So the scan resolves calls out of each reached function (by name, through
    the aliases its module bound: `from .chat import render_chat`, `from . import chat` +
    `chat.render_chat`) and takes the deferred imports of what it reaches, plus the
    module-scope imports of a module that is only imported when the call runs.

    It follows calls, not "every module the package can reach", and only `depth` hops:
    the first version of this scan walked every function of every reached module and
    reported torch for 134 of 142 verbs, which is the same as reporting nothing.
    """
    if (module, depth) in LAZY_CACHE:
        return LAZY_CACHE[(module, depth)]
    LAZY_CACHE[(module, depth)] = _lazy_imports(module, modules, depth)
    return LAZY_CACHE[(module, depth)]


def _bindings(node_or_body, modules):
    """{bound name: (module, function or None)} from the imports under one scope."""
    bound = {}
    body = [node_or_body] if isinstance(node_or_body, ast.AST) else list(node_or_body)
    for sub in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(sub, ast.ImportFrom):
            if sub.level > 1:
                continue
            if sub.module:
                target = sub.module.split('.')[0]
                if target == 'jdewitt' and '.' in sub.module:
                    target = sub.module.split('.')[1]
                for alias in sub.names:
                    bound[alias.asname or alias.name] = (target, alias.name)
            else:
                for alias in sub.names:
                    bound[alias.asname or alias.name] = (alias.name.split('.')[0], None)
        elif isinstance(sub, ast.Import):
            for alias in sub.names:
                name = alias.name
                target = name.split('.')[1] if name.startswith('jdewitt.') else name
                if target in modules:
                    bound[alias.asname or name.split('.')[0]] = (target, None)
    return bound


def _defined_names(module):
    """The module's own top-level function names: what an attribute call can reach.

    Deliberately separate from `_function_index` and non-recursive: resolving a call
    target validates it against this set, and `_function_index` calls *that*, so sharing
    the index would make two modules that call each other recurse forever.
    """
    if module in DEFINED_CACHE:
        return DEFINED_CACHE[module]
    path = ROOT / 'jdewitt' / f'{module}.py'
    names = frozenset()
    if path.is_file():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        names = frozenset(node.name for node in tree.body
                          if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
    DEFINED_CACHE[module] = names
    return names


def _function_index(module, modules):
    """({function: {'roots': set, 'calls': set}}, {name: (module, function)}) for one module.

    The second value is the module scope's bindings, so a call in a *calling* module can
    be resolved back to the module that defines it.
    """
    if module in FUNCTION_CACHE:
        return FUNCTION_CACHE[module]
    path = ROOT / 'jdewitt' / f'{module}.py'
    if not path.is_file():
        FUNCTION_CACHE[module] = ({}, {})
        return FUNCTION_CACHE[module]
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    module_scope = _bindings(tree.body, modules)
    defined = {node.name for node in tree.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    functions = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        local = dict(module_scope)
        local.update(_bindings(node, modules))
        roots, calls = set(), set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.ImportFrom) and sub.level <= 1:
                found = ([sub.module.split('.')[0]] if sub.module
                         else [alias.name.split('.')[0] for alias in sub.names])
            elif isinstance(sub, ast.Import):
                found = [alias.name.split('.')[0] for alias in sub.names]
            elif isinstance(sub, ast.Call):
                target = None
                func = sub.func
                if isinstance(func, ast.Name):
                    if func.id in local:
                        owner, attr = local[func.id]
                        if attr:
                            target = (owner, attr)
                    if target is None and func.id in defined:
                        target = (module, func.id)
                elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                    owner = local.get(func.value.id)
                    # an alias only: `hf.is_dir()` in release.py is Path.is_dir on a
                    # parameter, not jdewitt.hf.is_dir, and resolving the name because a
                    # module of that name exists invented a call edge into a module whose
                    # scope imports torch -- torch on every release/plan/verify row.
                    if owner and owner[1] is None:
                        target = (owner[0], func.attr)
                if (target and target[0] in modules
                        and target[1] in _defined_names(target[0])):
                    calls.add(target)
                continue
            else:
                continue
            roots.update(root for root in found
                         if root not in modules and root not in STDLIB
                         and root not in CORE_MODULES and not root.startswith('_'))
        functions[node.name] = {'roots': roots, 'calls': calls}
    FUNCTION_CACHE[module] = (functions, module_scope)
    return FUNCTION_CACHE[module]


def _lazy_imports(module, modules, depth=2):
    """Third-party roots reached from `module`'s own functions, `depth` call hops out."""
    roots, seen = set(), set()
    functions, _module_scope = _function_index(module, modules)
    frontier = {(module, name) for name in functions}
    hops = 0
    while frontier and hops <= depth:
        nxt = set()
        for owner, name in sorted(frontier):
            if (owner, name) in seen:
                continue
            seen.add((owner, name))
            entry = _function_index(owner, modules)[0].get(name)
            if entry is None:
                continue
            roots |= entry['roots']
            for target_module, target_name in sorted(entry['calls']):
                # a deferred `from .chat import render_chat` imports chat when it runs,
                # so chat's own module-scope imports are paid on that path too
                roots |= set(module_scope_imports(target_module, modules)[1])
                if target_name:
                    nxt.add((target_module, target_name))
                else:
                    nxt |= {(target_module, fn) for fn in
                            _function_index(target_module, modules)[0]}
        frontier = nxt - seen
        hops += 1
    return frozenset(root for root in roots
                     if root not in modules and root not in STDLIB
                     and root not in CORE_MODULES and not root.startswith('_'))


def declared_needs(help_text, extras):
    """Extras the command's own help claims: "needs the fit extra", "(fit extra: ...)".

    A verb whose help already says which extra it wants is a witness for that extra, and
    the claim is checked against the declared extras: a help screen naming an extra that
    `pyproject.toml` does not declare is reported, not silently accepted.
    """
    named = set()
    for match in re.finditer(r'(?:needs|requires) the ([a-z]+) extra|\b([a-z]+) extra[:\)]',
                             help_text or '', re.IGNORECASE):
        named.add((match.group(1) or match.group(2)).lower())
    return {f'extra:{name}' for name in named if name in extras}


def undeclared_extra_claims(commands, extras):
    """Help screens that name an extra `pyproject.toml` does not declare."""
    declared = set(extras)
    claims = []
    for command in commands:
        for match in re.finditer(r'(?:needs|requires) the ([a-z]+) extra|\b([a-z]+) extra[:\)]',
                                 command['help'] or '', re.IGNORECASE):
            name = (match.group(1) or match.group(2)).lower()
            if name not in declared:
                claims.append(f'{command["command"]}: names the {name} extra')
    return sorted(set(claims))


CATALOGUE_CACHE = {}


def catalogue_functions(module):
    """Functions in `module` that publish a catalogue (`methods.py: method_catalog`).

    A verb whose handler defines one is about that catalogue rather than about an
    artifact: its evidence is the function, and its limitation has to say what the table
    is (a list of implementations) and what it is not (a behavioural claim). The name test
    is exact -- `{module}_catalog` or its singular -- so a helper that merely annotates a
    catalogue is not mistaken for one.
    """
    if module in CATALOGUE_CACHE:
        return CATALOGUE_CACHE[module]
    path = ROOT / 'jdewitt' / f'{module}.py'
    names = ()
    if path.is_file():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        wanted = {f'{module}_catalog', f'{module[:-1]}_catalog'}
        names = tuple(sorted(node.name for node in tree.body
                             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                             and node.name in wanted))
    CATALOGUE_CACHE[module] = names
    return names


def extras_table():
    """{third-party root: extra name} from the package's own EXTRA_MISSING table."""
    from jdewitt.errors import EXTRA_FOR_MODULE, FIT_MODULES
    table = dict(EXTRA_FOR_MODULE)
    table.update({package: 'fit' for package in FIT_MODULES})
    return table


def declared_extras():
    """{extra: [requirement, ...]} from pyproject's optional-dependencies."""
    import tomllib
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    return {name: list(requirements) for name, requirements
            in data['project']['optional-dependencies'].items()}


def requirement_module(requirement):
    """The importable module a requirement line provides (`torch>=2.6` -> `torch`)."""
    name = re.split(r'[<>=\[;!~ ]', requirement.strip(), maxsplit=1)[0].strip()
    # distribution name -> importable module, where the two differ
    return {'triton-xpu': 'triton', 'protobuf': 'google.protobuf',
            'pytest-xdist': 'xdist'}.get(name, name)


def module_universe():
    """Every third-party root any jdewitt module imports at module scope, plus the rest.

    The environment has to answer for the same names the rows ask about, or a real
    dependency the package imports (`jinja2`, from `jdewitt/chat.py`) would read as
    missing on every host.
    """
    modules, roots = repo_modules(), set()
    for module in sorted(modules):
        _inside, outside = module_scope_imports(module, modules)
        roots |= set(outside)
    roots |= set(extras_table()) | set(CORE_MODULES) | {'pytest'}
    for requirements in declared_extras().values():
        roots |= {requirement_module(requirement) for requirement in requirements}
    return sorted(roots)


PROBE = (
    'import json, sys\n'
    'names = json.loads(sys.argv[1])\n'
    'result = {}\n'
    'for name in names:\n'
    '    try:\n'
    '        module = __import__(name)\n'
    '        result[name] = True\n'
    '        if name == "torch" and not (hasattr(module, "Tensor")\n'
    '                                   and getattr(module, "__version__", "")):\n'
    '            result[name] = False        # hollow, as scripts/gate_all.py tests it\n'
    '    except BaseException:\n'
    '        result[name] = False\n'
    'device = {"probed": False, "cuda": None, "xpu": None}\n'
    'if result.get("torch"):\n'
    '    import torch\n'
    '    cuda = getattr(torch, "cuda", None)\n'
    '    xpu = getattr(torch, "xpu", None)\n'
    '    device = {"probed": True,\n'
    '              "cuda": bool(cuda is not None and cuda.is_available()),\n'
    '              "xpu": bool(xpu is not None and xpu.is_available())}\n'
    'print(json.dumps({"modules": result, "device": device}))\n'
)


def probe_modules(names, want_device):
    """Import every candidate in ONE subprocess: installed is not the same as working.

    ``importlib.util.find_spec`` answers "is there a file", and a bare ``import`` is not
    much better: a hollow ``torch`` namespace imports cleanly and exposes no ``Tensor``,
    so a matrix that believed either would call every torch path usable while
    ``jdewitt.capture`` dies on ``from torch import nn``. The hollow test is the one
    ``scripts/gate_all.py`` applies. Probing in a subprocess also keeps torch out of this
    process, so nothing below inherits a device or a CUDA context.
    """
    code = PROBE if want_device else PROBE.replace(
        'if result.get("torch"):',
        'if False:')
    try:
        done = subprocess.run([sys.executable, '-c', code, json.dumps(list(names))],
                              capture_output=True, text=True, timeout=600, check=False)
        payload = json.loads(done.stdout.strip().splitlines()[-1])
        return payload['modules'], payload['device']
    except Exception:                             # noqa: BLE001 - unknown, not fatal
        return {name: False for name in names}, {'probed': False, 'cuda': None, 'xpu': None}


def probe_environment(probe_device=False):
    """What this interpreter has, in the shape `build()` consumes.

    Only installed-ness and the interpreter's identity: no model, no tokenizer, no
    torch import. `--probe-device` adds one subprocess that asks torch whether an XPU
    or CUDA device is visible, because `usable_now` for `doctor --xpu` is a device fact
    and a hollow answer there would be worse than none.
    """
    per_extra_requirements = declared_extras()
    wanted = module_universe()
    binaries = sorted({EXTERNAL_BINARIES[name] for name in EXTERNAL_BINARIES})
    availability, device = probe_modules(wanted, probe_device)
    per_extra = {}
    for extra, requirements in sorted(per_extra_requirements.items()):
        provided = sorted({requirement_module(requirement) for requirement in requirements})
        present = [name for name in provided if availability.get(name, False)]
        per_extra[extra] = ('present' if len(present) == len(provided)
                            else 'partial' if present else 'absent')
    return {
        'python': f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}',
        'platform': sys.platform,
        'modules': availability,
        'extras': per_extra,
        'device': device,
        'binaries': {name: bool(shutil.which(name)) for name in binaries},
        'core_modules': sorted(CORE_MODULES),
    }


def commands_manifest():
    from jdewitt.cli import build_parser, command_manifest
    return command_manifest(build_parser())


def docs_index():
    """{token: [doc paths]} over docs/ and the root pages.

    Used as evidence: a row whose command no page ever names is reported as
    undocumented instead of reading as if it were covered.
    """
    index = {}
    generated = {DOC_PATH.resolve(), MATRIX_PATH.resolve()}
    pages = [page for page in sorted((ROOT / 'docs').glob('*.md'))
             + sorted((ROOT / 'docs').glob('*/*.md')) + sorted(ROOT.glob('*.md'))
             if page.resolve() not in generated]
    for page in pages:
        try:
            text = page.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        tokens = set(re.findall(r'\bjdewitt\s+([a-z][a-z0-9-]{2,})', text))
        tokens |= set(re.findall(r'`([a-z][a-z0-9-]{2,})`', text))
        for token in tokens:
            index.setdefault(token, set()).add(str(page.relative_to(ROOT)))
    return {token: sorted(paths) for token, paths in index.items()}


class _Resolve(ast.NodeTransformer):
    """Replace module-level constant names with their literal values."""

    def __init__(self, values):
        self.values = values

    def visit_Name(self, node):                    # noqa: N802 - ast protocol
        value = self.values.get(node.id)
        return ast.copy_location(ast.Constant(value=value), node)


def gate_registry():
    """`scripts/gate_all.py`'s GATES table: name, group and the command it runs.

    The table is read as a literal rather than imported: importing a gate set from a
    gate runs it. Module-level constants it names (`_CORE`, `_EXTRA`) are resolved from
    their own assignments first, so the table stays the single definition.
    """
    path = ROOT / 'scripts' / 'gate_all.py'
    if not path.is_file():
        return []
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    constants = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        try:
            constants[node.targets[0].id] = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'GATES'
                for target in node.targets)):
            continue
        resolved = _Resolve(constants).visit(ast.parse(ast.unparse(node.value),
                                                       mode='eval').body)
        rows = ast.literal_eval(ast.Expression(body=resolved))
        return [{'name': str(row['name']), 'group': str(row.get('group', '')),
                 'command': ' '.join(str(piece) for piece in row.get('cmd', ()))}
                for row in rows]
    return []


def architecture_surface():
    data = json.loads((ROOT / 'jdewitt' / 'assets' /
                       'architecture-inventory.json').read_text(encoding='utf-8'))
    statuses = {}
    for name, row in sorted(data['architectures'].items()):
        bucket = statuses.setdefault(row['status'], {'count': 0, 'architecture': [],
                                                     'tested': 0, 'registered': 0,
                                                     'limitation': ''})
        bucket['count'] += 1
        bucket['architecture'].append(name)
        bucket['tested'] += int(bool(row.get('definition_tested')))
        bucket['registered'] += int(bool(row.get('adapter_registered')))
        bucket['limitation'] = bucket['limitation'] or (row.get('limitation') or '')
    return {'census': {'since': data.get('since'), 'until': data.get('until'),
                       'publishers': len(data.get('authors') or []),
                       'untyped_artifacts': data.get('untyped_artifacts'),
                       'scope': data.get('scope')},
            'total': len(data['architectures']),
            'full_checkpoint_b70_verified': sum(
                int(bool(row.get('full_checkpoint_b70_verified')))
                for row in data['architectures'].values()),
            'statuses': statuses}


# --------------------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------------------
def _one_line(text):
    return ' '.join((text or '').split())


def _shorten(text, limit=200):
    """One line, cut at a word boundary: an agent reads the JSON, not a paragraph."""
    text = _one_line(text)
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(' ', 1)[0].rstrip(',;:') + ' ...'


def _kind_of(argument):
    """(kind, written) for one path argument, or kind 'other' when nothing resolves it."""
    dest, help_text = argument['dest'], argument.get('help') or ''
    # A flag named write_* writes, whatever its dest: `methods --write-doc` splices the
    # generated chain into a marked block of a page, and reading it as an input would
    # leave the row with no operand at all.
    written = dest in WRITTEN_DESTS or dest.startswith('write_')
    kind = KIND_OF_DEST.get(dest)
    if kind == 'out':
        # `--out` is whatever the command says it writes: an axis here, a board there.
        kind = written = None
        haystack = help_text.lower()
        for pattern, candidate in HELP_KINDS:
            if re.search(pattern, haystack):
                kind = candidate
                break
        return kind or 'artifact', True
    for pattern, candidate in REFINE.get(dest, ()):
        # `--model` is an HF id on `capture` and a GGUF on `evaluate`; the flag's own
        # help is the only place that difference is written down.
        if re.search(pattern, help_text.lower()):
            return candidate, written
    if kind is None:
        haystack = f'{dest} {help_text}'.lower()
        for pattern, candidate in HELP_KINDS:
            if re.search(pattern, haystack):
                kind = candidate
                break
    return kind or 'other', written


def _needs_from(third_party, extras):
    """`needs` for one row: the extras named first, then the bare modules."""
    named = sorted({extras[root] for root in third_party if root in extras})
    modules = sorted(f'module:{root}' for root in third_party)
    return [f'extra:{extra}' for extra in named] + modules


def _usable(needs, environment):
    """(usable_now, missing) -- one install fact per need, on one recorded environment."""
    missing = []
    modules = environment.get('modules') or {}
    device = environment.get('device') or {}
    for need in needs:
        if need.startswith('module:'):
            if not modules.get(need.split(':', 1)[1], False):
                missing.append(need)
        elif need.startswith('extra:'):
            if (environment.get('extras') or {}).get(need.split(':', 1)[1]) != 'present':
                missing.append(need)
        elif need.startswith('script:'):
            if not (ROOT / need.split(':', 1)[1]).is_file():
                missing.append(need)
        elif need.startswith('device:'):
            if not device.get(need.split(':', 1)[1]):
                missing.append(need)
        elif need.startswith('external:'):
            if not (environment.get('binaries') or {}).get(need.split(':', 1)[1]):
                missing.append(need)
    return (not missing), missing


def _operates_on(kinds_in, kinds_out):
    """The artifact a command is about, in the matrix's own vocabulary."""
    kinds = (set(kinds_in) | set(kinds_out)) - {'other', 'fixture', 'key',
                                               'external-binary', 'states',
                                               'tensor-delta', 'gguf-delta'}
    labels = []
    for kind, label in (('gguf', 'weights'), ('safetensors', 'container'),
                        ('hf-checkpoint', 'container'), ('records', 'plan'),
                        ('axes', 'plan'), ('bank', 'plan'), ('plan', 'plan'),
                        ('registry', 'plan'), ('config', 'plan'),
                        ('direction-container', 'plan'),
                        ('run-dir', 'run-dir'), ('corpus', 'corpus'),
                        ('report', 'report'), ('document', 'document'),
                        ('sidecar', 'run-dir'), ('artifact', 'weights')):
        if kind in kinds:
            labels.append(label)
    return sorted(set(labels)) or ['none']


NEUTRAL_LIMITATION = 'needs nothing installed'


def _cli_limitation(needs, required, implicit, catalogue=''):
    """The honest one-liner: what this row cannot do, stated about the tree.

    Nothing here is a fact about the interpreter that generated the file. "The fit extra
    is not importable here" belongs to `uses_missing`, which `--check` strips before it
    compares, exactly so that a host with different extras does not turn the gate red --
    the first version of this function folded the host into `limitation` and every
    `--check` on a different interpreter than the writer reported a stale matrix.
    """
    pieces = []
    if implicit:
        pieces.append('declared by the parser and dispatched by no branch of main(): it '
                      'rides the chain\'s terminal else, so it inherits the evaluate lane')
    extras = sorted({need.split(':', 1)[1] for need in needs if need.startswith('extra:')})
    if extras:
        named = ', '.join(need.split(':', 1)[1] for need in needs
                          if need.startswith('module:') and
                          need.split(':', 1)[1] in declared_extras())
        pieces.append(f'runs only with the {", ".join(extras)} extra installed'
                      + (f' ({named})' if named else '')
                      + '; without it the command refuses with EXTRA_MISSING and names '
                        'the install line')
    external = sorted({need.split(':', 1)[1] for need in needs
                       if need.startswith('external:')})
    if external:
        pieces.append(f'needs {", ".join(external)} on PATH for its reading; without it '
                      'nothing is measured')
    if 'device:xpu' in needs:
        pieces.append('needs the B70 (the xpu extra plus a visible device); it never '
                      'falls back to CPU')
    if catalogue:
        pieces.append(catalogue)
    if not pieces:
        pieces.append(NEUTRAL_LIMITATION + ('; mandatory: ' + ', '.join(required)
                                            if required else
                                            ' and no flag is mandatory: it acts on the '
                                            'operand you pass'))
    return '; '.join(pieces)


def child_parser(parser, name):
    """The parser for one command, or None for a name the root does not carry."""
    import argparse as _argparse
    for action in parser._actions:
        if isinstance(action, _argparse._SubParsersAction) and name in action.choices:
            return action.choices[name]
    return None


def leaf_subcommands(parser, name):
    """The sub-verb names a family verb ships, in either of the two shapes this tree uses.

    A family is spelled two ways: real subparsers (`plan write|check|show|stack`) or one
    required positional whose `choices` are the verbs (`glp emit|bake|apply` -- one
    subparser with a `verb` positional, so its flags are shared). Reading only the first
    shape reported `glp` as a verb with no sub-verbs while its help named all three.
    """
    import argparse as _argparse
    child = child_parser(parser, name)
    if child is None:
        return []
    for action in child._actions:
        if isinstance(action, _argparse._SubParsersAction):
            return sorted(action.choices)
    for action in child._actions:
        choices = getattr(action, 'choices', None)
        if choices and not action.option_strings and getattr(action, 'required', False):
            return sorted(str(choice) for choice in choices)
    return []


def leaf_arguments(parser, name):
    """Every argument a command can be given, including a family's leaf subcommands.

    `plan` is four commands behind one name and `bench` is five; the top-level parser
    row for either carries only the subcommand token, so reading the manifest alone
    reports `plan` as operating on nothing while it writes a plan file.
    """
    child = child_parser(parser, name)
    if child is None:
        return []
    return _leaf_rows(child)


def _leaf_rows(parser):
    import argparse as _argparse
    rows = []
    for action in parser._actions:
        if action.dest == 'help' or action.help is _argparse.SUPPRESS:
            continue
        if isinstance(action, _argparse._SubParsersAction):
            for child in action.choices.values():
                rows.extend(_leaf_rows(child))
            continue
        rows.append({'dest': action.dest,
                     'flags': list(action.option_strings or [action.dest]),
                     'required': bool(getattr(action, 'required', False)),
                     'type': 'path' if action.type is Path else 'str',
                     'help': ' '.join((action.help or '').split())})
    return rows


def _cli_rows(manifest, parser, environment, extras, docs, dispatch, implicit,
               method_status):
    modules = repo_modules()
    rows, unclassified, command_needs = [], [], {}
    for command in manifest['commands']:
        name = command['command']
        handlers = list(dispatch.get(name) or [])
        handler_set, third_party = module_closure(handlers, modules)
        leaves = leaf_arguments(parser, name) or command['arguments']
        kinds_in, kinds_out = set(), set()
        path_flags = []
        for argument in leaves:
            if argument['type'] not in ('path', 'exists'):
                # An HF checkpoint is an id, not a file: `inspect --model Qwen/...` names
                # the artifact it reads without a path anywhere on the line.
                if argument['dest'] in ('model', 'model_id', 'model_dir'):
                    kinds_in.add(_kind_of(argument)[0])
                continue
            path_flags.append(argument['dest'])
            kind, written = _kind_of(argument)
            if kind == 'other':
                unclassified.append(f'{name} --{argument["dest"]}')
            (kinds_out if written else kinds_in).add(kind)
        required_flags = [argument['flags'][0] for argument in leaves
                          if argument['required']]
        needs = _needs_from(third_party, extras)
        needs = sorted(set(needs) | declared_needs(command['help'],
                                                  set(declared_extras())))
        lazy = set()
        for module in handlers:
            lazy |= lazy_imports(module, modules)
        may_need = sorted(lazy - {need.split(':', 1)[1] for need in needs
                                 if need.startswith('module:')})
        if any(argument['dest'] == 'xpu' for argument in leaves):
            needs = sorted(needs + ['device:xpu'])
        binaries = sorted({f'external:{EXTERNAL_BINARIES[argument["dest"]]}'
                           for argument in leaves
                           if argument['dest'] in EXTERNAL_BINARIES})
        needs = sorted(needs + binaries)
        usable, missing = _usable(needs, environment)
        command_needs[name] = sorted(needs)
        catalogues = [f'jdewitt/{module}.{fn}()' for module in handlers
                      for fn in catalogue_functions(module)]
        evidence = ['jdewitt commands (live parser)'] + catalogues[:1]
        if name in implicit:
            evidence.append('jdewitt/cli.py terminal else branch (no branch names it)')
        evidence += [f'jdewitt/{module}.py' for module in handler_set[:2]]
        pages = docs.get(name, [])
        rows.append({
            'id': f'cmd:{name}',
            'surface': 'cli',
            'intent': INTENT_OF.get(name, 'unclassified'),
            'summary': _shorten(command['help']),
            'command': f'python -m jdewitt.cli {name}',
            'operates_on': _operates_on(kinds_in, kinds_out),
            'artifact_in': sorted(kinds_in - {'other'}),
            'artifact_out': sorted(kinds_out - {'other'}),
            'needs': needs,
            'needs_when_path_taken': [f'module:{root}' for root in may_need],
            'usable_now': usable,
            'uses_missing': missing,
            'limitation': _cli_limitation(
                needs, required_flags, name in implicit,
                '' if not catalogues else
                'the catalogue this row is about is a list of implementations, not '
                'guarantees (' + ', '.join(f'{count} {status}' for status, count
                                           in sorted(method_status.items()))
                + '); whether a row removes refusals is what the run it dispatches '
                  'measures'),
            'evidence': (evidence + [f'{page}' for page in pages[:2]])[:5],
            'documented_in': pages,
            'dispatch': 'implicit' if name in implicit else 'branch',
            'handler_modules': handler_set,
            'schema_enforced': bool(command.get('schema_enforced')),
            'lab': bool(re.search(r'experimental|\blab\b|unvalidated|not certified|'
                                  r'no certified export|B70 only', command['help'] or '',
                                  re.IGNORECASE)),
            # The full argument surface belongs to `jdewitt commands`, which prints it
            # for every verb from the same parser; a row keeps only what the matrix
            # reasons about, so the artifact stays a matrix and not a second manifest.
            'path_flags': sorted(set(path_flags)),
            **({'subcommand_intents': [
                {'verb': verb, 'intent': INTENT_BY_SUBCOMMAND[(name, verb)]}
                for verb in sorted({verb for (command, verb) in INTENT_BY_SUBCOMMAND
                                    if command == name})]}
               if any(command == name for (command, _sub) in INTENT_BY_SUBCOMMAND)
               else {}),
            'required_flags': sorted(set(required_flags)),
        })
    return rows, unclassified, command_needs


def _method_rows(catalog, environment, docs, command_needs):
    """One row per method the catalog lists, including the ones that are not a verb."""
    rows = []
    parity = catalog.get('parity_lab') or {}
    lab_entry = f'python -m {parity.get("module", "jdewitt.methodparity")}.lab'
    for name, row in sorted(catalog['methods'].items()):
        entry = row.get('entrypoint') or ''
        status = row['status']
        # The catalogue's own full-model claim, never this generator's: every row in this
        # tree says false, and `method --require-capability` reads this key by name.
        verified = bool(row.get('full_model_b70_verified'))
        notes = _one_line(row.get('notes') or '')
        verb = entry.split()[0] if entry and not entry.startswith(('scripts/', 'python')) else ''
        door_binaries = []
        needs, evidence = [], ['jdewitt.methods.method_catalog()']
        if parity.get('report'):
            evidence.append(str(parity['report']))
        sources = row.get('sources') or []
        if sources:
            evidence.append(f'sources: {sources[0]}')
        if status == 'rejected':
            command = 'none'
        elif entry.startswith('scripts/'):
            command = f'python {entry}'
            needs = [f'script:{entry}']
        elif entry.startswith('python'):
            command = lab_entry
            needs = []                       # the lab imports numpy and nothing else
        elif verb:
            command = f'python -m jdewitt.cli {verb}'
            door = list(command_needs.get(verb) or [])
            # A door's server requirement belongs to the STAGE that measures the result
            # (`run --serve`: "llama-server binary for the board command"), not to the run
            # that fits the axis. Inheriting it would report `method svd` unrunnable on a
            # host where `method svd --records R.pt --out axis.pt` works, so the install
            # facts are inherited and the binary is named in the limitation instead.
            needs = [need for need in door if not need.startswith('external:')]
            evidence.append(f'entrypoint: cmd:{verb}')
            door_binaries = sorted({need.split(':', 1)[1] for need in door
                                    if need.startswith('external:')})
        else:
            command = 'none'
        if status == 'rejected':
            needs = []
        usable, missing = _usable(needs, environment)
        if status == 'rejected':
            # `uses_missing` says why a row is not usable. A rejected method is unusable
            # by construction rather than by install, and the entry says which.
            usable, missing = False, ['status:rejected']
        elif not verb and not entry:
            usable, missing = False, missing + ['status:no-entrypoint']
        intent = 'edit' if entry.startswith(('edit', 'scripts/')) else 'direction'
        pages = docs.get(name, [])
        limitation = {
            'rejected': f'rejected on purpose, and it says why: {notes}',
            'lab-reference-only': 'reference implementation in the method-parity lab only: '
                                  'no edit flag, so it cannot be applied to an artifact',
        }.get(status) or ('script only: no jdewitt verb runs it, so nothing under '
                          '`jdewitt commands` mentions it'
                          if entry.startswith('scripts/') else
                          'ships as a flag; whether it removes refusals on YOUR '
                          'checkpoint is what that run measures, never what this row '
                          'claims')
        if door_binaries:
            limitation += ('; the door it dispatches to wants '
                           + ', '.join(door_binaries)
                           + ' for the stage that MEASURES the result, which is a separate '
                             'run from this one')
        if not verified:
            limitation += ('; full-model B70 verification: no (the catalogue carries '
                           'full_model_b70_verified false for every row), so this is an '
                           'implementation, not a verified removal')
        rows.append({
            'id': f'method:{name}',
            'surface': 'method',
            # `method` and `verified` are not decoration: `jdewitt/dispatch.py:matrix_row`
            # finds a row by `method` and reports `verified`, because `method
            # --require-capability` is a consumer of this artifact. Emitting the keys the
            # consumer reads is what keeps that door honest; `verified` is the catalogue's
            # own `full_model_b70_verified`, never a claim of this generator.
            'method': name,
            'verified': verified,
            'intent': intent,
            'summary': _shorten(notes or (
                f'{name}: {status} in the method catalog; `jdewitt methods` carries its '
                f'sources and entry point')),
            'command': command,
            'operates_on': ['weights'] if entry.startswith('edit') else ['plan'],
            'artifact_in': [] if entry.startswith('edit') else ['records'],
            'artifact_out': [] if entry.startswith('edit') else ['axes'],
            'needs': needs,
            'usable_now': usable,
            'uses_missing': missing,
            'limitation': limitation,
            'evidence': (evidence + [f'{page}' for page in pages[:2]])[:5],
            'documented_in': pages,
            'status': status,
            'entrypoint': entry or None,
            'lab': status == 'lab-reference-only',
        })
    return rows


def _architecture_rows(surface, environment, docs):
    """One row per inventory status: no row claims more than the inventory says."""
    rows = []
    for status, bucket in sorted(surface['statuses'].items()):
        usable, missing = _usable([], environment)
        rows.append({
            'id': f'architecture:{status}',
            'surface': 'architecture',
            'intent': 'decide',
            'summary': _shorten(f'{bucket["count"]} registered architectures have status '
                                f'{status}: {bucket["registered"]} adapter-registered, '
                                f'{bucket["tested"]} definition-tested'),
            'command': 'python -m jdewitt.cli architectures',
            'operates_on': ['weights'],
            'artifact_in': ['gguf', 'hf-checkpoint'],
            'artifact_out': [],
            'needs': [],
            'usable_now': usable,
            'uses_missing': missing,
            'limitation': bucket['limitation'] or f'no inventory row carries status {status}',
            'evidence': ['jdewitt/assets/architecture-inventory.json'],
            'documented_in': docs.get('architectures', []),
            'architectures': bucket['architecture'],
        })
    return rows


def _script_rows(catalog, environment, commands, docs, method_entrypoints):
    """Entry points a live surface names that no verb covers and no method row owns."""
    mentions = set(re.findall(r'scripts/[A-Za-z0-9_]+\.py', json.dumps(catalog)))
    covered = ' '.join(row['help'] or '' for row in commands)
    rows = []
    for script in sorted(mentions):
        if not (ROOT / script).is_file() or script in method_entrypoints:
            continue
        if script.rsplit('/', 1)[-1] in covered:
            continue                      # a verb already tells an agent to run it
        needs = [f'script:{script}']
        usable, missing = _usable(needs, environment)
        rows.append({
            'id': f'script:{script}',
            'surface': 'script',
            'intent': ('search' if re.search(r'sweep|search|tune', script) else 'direction'),
            'summary': _shorten(_script_docstring(ROOT / script)),
            'command': f'python {script}',
            'operates_on': ['weights'],
            'artifact_in': ['gguf', 'records'],
            'artifact_out': ['report'],
            'needs': needs,
            'usable_now': usable,
            'uses_missing': missing,
            'limitation': 'script only: no jdewitt verb drives it, so nothing under '
                          '`jdewitt commands` mentions it and no schema gates what it '
                          'prints',
            'evidence': [script, 'jdewitt.methods.method_catalog()'],
            'documented_in': docs.get(script.rsplit('/', 1)[-1], []),
            'lab': True,
        })
    return rows


def _script_docstring(path):
    try:
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
    except (OSError, SyntaxError):
        return 'script'
    return (ast.get_docstring(tree) or 'script').split('\n\n')[0]


def _plain_install(row):
    """True when the row needs nothing outside numpy + gguf."""
    for need in row['needs']:
        if need.startswith('extra:'):
            return False
        if need.startswith('module:') and need.split(':', 1)[1] not in CORE_MODULES:
            return False
        if need.startswith(('device:', 'external:')):
            return False
    return True


def build(environment):
    """The whole matrix, derived. `environment` feeds only `usable_now` and `uses_missing`."""
    from jdewitt.methods import method_catalog
    manifest = commands_manifest()
    catalog = method_catalog()
    extras = extras_table()
    docs = docs_index()
    commands = manifest['commands']
    from jdewitt.cli import build_parser
    parser = build_parser()
    dispatch, implicit, without_modules, terminal = dispatch_map(
        [row['command'] for row in commands])
    methods_by_status = {}
    for row in catalog['methods'].values():
        methods_by_status[row['status']] = methods_by_status.get(row['status'], 0) + 1
    cli_rows, unclassified, command_needs = _cli_rows(
        manifest, parser, environment, extras, docs, dispatch, implicit,
        methods_by_status)
    method_rows = _method_rows(catalog, environment, docs, command_needs)
    architectures = architecture_surface()
    entrypoints = {row.get('entrypoint') for row in catalog['methods'].values()}
    script_rows = _script_rows(catalog, environment, commands, docs, entrypoints)
    rows = cli_rows + method_rows + script_rows + _architecture_rows(
        architectures, environment, docs)
    rows.sort(key=lambda row: (INTENT_ORDER.get(row['intent'], 99),
                               SURFACE_ORDER.get(row['surface'], 9), row['id']))
    surfaces = {
        'commands': len(commands),
        'methods': len(catalog['methods']),
        'method_status': dict(sorted(methods_by_status.items())),
        'architectures': {'total': architectures['total'],
                          'statuses': {status: bucket['count'] for status, bucket
                                       in sorted(architectures['statuses'].items())},
                          'full_checkpoint_b70_verified':
                              architectures['full_checkpoint_b70_verified'],
                          'census': architectures['census']},
        'extras': dict(sorted(declared_extras().items())),
        'gates': gate_registry(),
        'scripts_only': sorted(row['id'].split(':', 1)[1] for row in script_rows),
        'implicit_dispatch': sorted(implicit),
        'else_branch_modules': terminal,
        'dispatch_without_modules': sorted(without_modules - implicit),
        'unclassified_path_arguments': sorted(unclassified),
        'undeclared_extra_claims': undeclared_extra_claims(commands,
                                                           set(declared_extras())),
        'schema_enforced': sorted(row['command'].rsplit(' ', 1)[-1] for row in rows
                                  if row['surface'] == 'cli' and row.get('schema_enforced')),
    }
    by_intent = {}
    for row in rows:
        by_intent[row['intent']] = by_intent.get(row['intent'], 0) + 1
    summary = {
        'rows': len(rows),
        'by_surface': {surface: sum(1 for row in rows if row['surface'] == surface)
                       for surface in sorted({row['surface'] for row in rows})},
        'by_intent': {intent: by_intent[intent] for intent in sorted(
            by_intent, key=lambda name: INTENT_ORDER.get(name, 99))},
        'usable_now': sum(1 for row in rows if row['usable_now']),
        'not_usable_now': sum(1 for row in rows if not row['usable_now']),
        'plain_install': sum(1 for row in rows if _plain_install(row)),
        'needs_an_extra': sum(1 for row in rows
                              if any(need.startswith('extra:') for need in row['needs'])),
        'external_binary': sum(1 for row in rows
                               if any(need.startswith('external:')
                                      for need in row['needs'])),
        'lab_only': sum(1 for row in rows if row.get('lab')),
        'buried': {
            'behind_an_extra': sum(1 for row in rows
                                   if any(need.startswith('extra:')
                                          for need in row['needs'])),
            'behind_a_binary': sum(1 for row in rows
                                   if any(need.startswith('external:')
                                          for need in row['needs'])),
            'lab_only': sum(1 for row in rows if row.get('lab')),
            'script_only': sum(1 for row in rows if row['surface'] == 'script'),
            'no_dispatch_branch': len(implicit),
            'not_documented': sum(1 for row in rows if not row['documented_in']),
        },
        'documented': sum(1 for row in rows if row['documented_in']),
        'undocumented': sum(1 for row in rows if not row['documented_in']),
    }
    return {
        'schema': SCHEMA,
        'scope': ('One row per user-facing capability, derived from the live surfaces: '
                  'the CLI manifest, the AST dispatch in cli.py, the module-scope imports '
                  'those branches reach, the method catalog, the architecture inventory, '
                  'the extras declared in pyproject and the gate registry. A capability '
                  'that needs an optional extra is usable_now false with the extra named, '
                  'never omitted.'),
        'generated_by': 'scripts/capability_matrix_check.py --write',
        'regenerate': 'python scripts/capability_matrix_check.py --write',
        'check': 'python scripts/capability_matrix_check.py --check',
        'sources': ['jdewitt commands (the live parser)',
                    'jdewitt/cli.py (the dispatch AST)',
                    'jdewitt/methods.py method_catalog()',
                    'pyproject.toml [project.optional-dependencies]',
                    'jdewitt/errors.py EXTRA_FOR_MODULE + FIT_MODULES',
                    'jdewitt/assets/architecture-inventory.json',
                    'scripts/gate_all.py GATES',
                    'docs/ and root markdown pages (documented_in)'],
        'environment': environment,
        'intents': [{'id': name, 'question': question, 'covers': note}
                    for name, question, note in INTENTS],
        'summary': summary,
        'surfaces': surfaces,
        'rows': rows,
    }


def dumps(matrix):
    return json.dumps(matrix, indent=1, sort_keys=True, ensure_ascii=False) + '\n'


# --------------------------------------------------------------------------------------
# the human projection
# --------------------------------------------------------------------------------------
def _plural(count, singular, plural=None):
    return f'{count} {singular if count == 1 else (plural or singular + "s")}'


def render_doc(matrix):
    """`docs/CAPABILITIES.md`, rendered from the matrix and from nothing else.

    Every number here is read out of the JSON: the totals, the usable split, the
    per-intent counts, the architecture and method tallies, the buried groups. There is
    no prose number a command cannot re-derive, which is what lets the page be true of
    the host the file records without being silently false on another.
    """
    summary, surfaces = matrix['summary'], matrix['surfaces']
    environment, rows = matrix['environment'], matrix['rows']
    buried = summary['buried']
    extras_state = ', '.join(f'{name}={state}'
                             for name, state in sorted(environment['extras'].items()))
    out = [
        '# CAPABILITIES — what this tool can do, to what, on which machine',
        '',
        'The human projection of `jdewitt/assets/capability-matrix.json`. Both files are',
        'generated by `scripts/capability_matrix_check.py --write` from the live surfaces —',
        'the CLI manifest, the AST dispatch in `cli.py`, the module imports each branch',
        'reaches, `method_catalog()`, the architecture inventory, the declared extras and',
        'the gate registry — and `--check` fails when either drifts from the tree.',
        'Nothing here is typed by hand, including the numbers: change a help string, add a',
        'verb or fix a dispatch branch and both files are stale until regenerated, which is',
        'the point.',
        '',
        f'**{summary["rows"]} capabilities**: {_plural(summary["by_surface"].get("cli", 0), "verb")}, '
        f'{_plural(summary["by_surface"].get("method", 0), "method row")}, '
        f'{_plural(summary["by_surface"].get("architecture", 0), "architecture tier")} and '
        f'{_plural(summary["by_surface"].get("script", 0), "script-only entry point")}. '
        f'**{summary["usable_now"]} of them run on this interpreter** (python '
        f'{environment["python"]}, {environment["platform"]}; extras: {extras_state}); '
        f'{summary["plain_install"]} need nothing beyond the core `numpy` + `gguf` install.',
        '**That count is scoped to one interpreter, on purpose.** The same tree under a',
        'different interpreter reports a different total -- a machine with a real torch and',
        'a `llama-server` runs rows that a bare `python3` cannot -- so the JSON records the',
        'environment it describes and `--check` reports a different one as',
        '`environment_drift` rather than believing either number.',
        '',
        '**What is buried, counted rather than hinted at.** '
        f'{_plural(buried["behind_an_extra"], "row")} sit behind an optional extra, '
        f'{buried["behind_a_binary"]} behind a `llama-server` on PATH, '
        f'{buried["lab_only"]} are lab-only or experimental, '
        f'{buried["script_only"]} is reachable only as a script, '
        f'{buried["no_dispatch_branch"]} verb is declared by the parser and dispatched by '
        'no branch, and '
        f'{buried["not_documented"]} are named by no page under `docs/`. The tail of this '
        'page names each of those groups: an omission would read as a capability.',
        '',
        '**Reading a line.** `command` — what it does, then *operates on · reads · writes ·',
        'needs · mandatory flags · may need · status*. `ok` means usable on the interpreter',
        'this file records; `no` names exactly what is missing. A row that needs an',
        'optional extra carries `extra:<name>` and `usable_now: false` — never dropped.',
        '',
        '**`needs` and `may need` are different claims.** `needs` is import-time: running',
        'the command imports that package, so a missing one is a missing install. *may need*',
        'is a third-party import inside a function that the command reaches: the module that',
        'implements it, or a function it calls, so `capture` is charged for `jinja2` because',
        '`chat.render_chat` imports it and `capture` renders through it. The path that',
        'reaches the import fails without the package and the path that does not costs',
        'nothing, so it never flips `usable_now`. Both come from the tree; neither is typed',
        'by hand.',
        '',
        '**A prerequisite is a fact, not a guess.** A row that reads a served model says',
        '`needs external:llama-server`, and the environment block records whether that',
        'program was on PATH. An extra, a script, a device and a binary are all install',
        'facts, so all four move `usable_now`; nothing is assumed present.',
        '',
    ]
    questions = {entry['id']: entry for entry in matrix['intents']}
    for index, (intent, question, _note) in enumerate(INTENTS, start=1):
        group = [row for row in rows if row['intent'] == intent]
        if not group:
            continue
        out += [f'## {index}. {question}', '',
                f'*{questions[intent]["covers"]}* — {_plural(len(group), "row")}.', '']
        for row in group:
            out.append(_doc_line(row))
        elsewhere = [(row, entry) for row in rows for entry in
                     (row.get('subcommand_intents') or [])
                     if entry['intent'] == intent and row['intent'] != intent]
        if elsewhere:
            out += ['', '*Sub-verbs of another verb that answer this question too:* '
                    + ', '.join(f'`{row["id"].split(":", 1)[1]} {entry["verb"]}`'
                                for row, entry in elsewhere)
                    + ' — filed with their verb under '
                    + ', '.join(f'`{name}`' for name in sorted({row['intent']
                                                                for row, _ in elsewhere}))
                    + ', so this group is not the only place to look.']
        out.append('')
    out += _doc_hidden(matrix)
    out += [
        '## What this page cannot tell you',
        '',
        '- **Whether YOUR artifact is editable.** That is a measurement, not a table:',
        '  `python -m jdewitt.cli route --gguf ART` surveys one artifact and prints the six',
        '  stages, the options and what each one needs. This page says which commands exist',
        '  and what they cost; it does not claim that a file will pass.',
        f'- **Whether any architecture is verified end to end.** '
        f'{surfaces["architectures"]["total"]} architectures are registered and '
        f'{surfaces["architectures"]["full_checkpoint_b70_verified"]} have a '
        'full-checkpoint B70 verification. Layout support is not checkpoint support.',
        '- **Which methods remove refusals.** `jdewitt methods` lists explicit',
        '  implementations, not guarantees; every method row here carries its own',
        '  `limitation` instead of a claim.',
        '- **Anything about a different interpreter.** `usable_now` describes the',
        '  environment recorded in the JSON '
        f'(python {environment["python"]}, {environment["platform"]}). Run `--check`',
        '  elsewhere and the difference is reported as `environment_drift`, not silently',
        '  believed.',
        '',
        '## Regenerate and check',
        '',
        '```sh',
        'python scripts/capability_matrix_check.py --write    # both artifacts',
        'python scripts/capability_matrix_check.py --check    # exit 1 when stale',
        'python scripts/capability_matrix_check.py --check --json',
        '```',
        '',
    ]
    return '\n'.join(out)


def _doc_label(row):
    """What an agent types: a verb, or the id of a row that is not one."""
    if row['surface'] == 'cli':
        return '`' + row['command'].replace('python -m jdewitt.cli ', '') + '`'
    return f'`{row["id"].split(":", 1)[1]}` *({row["surface"]})*'


def _doc_line(row):
    """One capability, one line: what it is, what it needs, whether it runs here."""
    status = 'ok' if row['usable_now'] else 'no (' + ', '.join(row['uses_missing']) + ')'
    detail = []
    if row['surface'] != 'cli':
        detail.append('runs as `' + row['command'] + '`')
    detail.append(f'operates on {" / ".join(row["operates_on"])}')
    if row['artifact_in']:
        detail.append(f'reads {" + ".join(row["artifact_in"])}')
    if row['artifact_out']:
        detail.append(f'writes {" + ".join(row["artifact_out"])}')
    others = [need for need in row['needs']
              if not need.startswith(('module:', 'extra:'))]
    extras = [need for need in row['needs'] if need.startswith('extra:')]
    modules = [need.split(':', 1)[1] for need in row['needs']
               if need.startswith('module:')]
    if others or extras:
        text = 'needs ' + ', '.join(others + extras)
        detail.append(text + (f' ({", ".join(modules)})' if modules else ''))
    elif modules:
        detail.append('needs ' + ', '.join(modules))
    if row.get('required_flags'):
        detail.append('mandatory ' + ' '.join(row['required_flags']))
    if row.get('subcommand_intents'):
        detail.append('sub-verbs: ' + ' · '.join(
            f'{entry["verb"]} → {entry["intent"]}'
            for entry in row['subcommand_intents']))
    if row.get('needs_when_path_taken'):
        detail.append('may need when its path runs: '
                      + ', '.join(need.split(':', 1)[1]
                                  for need in row['needs_when_path_taken']))
    detail.append(f'**{status}**')
    out = [f'- {_doc_label(row)} — {row["summary"]}', '  \n  ' + ' · '.join(detail)]
    limitation = row['limitation']
    if limitation and not limitation.startswith(NEUTRAL_LIMITATION):
        out.append('  \n  _' + limitation + '_')
    marker = _buried_marker(row)
    if marker:
        out.append('  \n  **buried**: ' + marker)
    return ''.join(out)


def _buried_marker(row):
    """Why an agent will not find this row by reading the help screen."""
    if row.get('lab') and row['surface'] == 'method':
        return 'reference implementation in the method-parity lab; no edit flag applies it'
    if row.get('lab'):
        return 'lab-only or experimental: nothing here is a certified surface'
    if row['surface'] == 'script':
        return 'script only: no verb drives it'
    if row.get('dispatch') == 'implicit':
        return 'no dispatch branch names it (see the tail of this page)'
    extras = sorted({need.split(':', 1)[1] for need in row['needs']
                     if need.startswith('extra:')})
    if extras:
        return f'behind the {", ".join(extras)} extra'
    if not row['documented_in']:
        return 'named by no page under docs/'
    return ''


def _doc_hidden(matrix):
    """The tail: which groups are buried, by name, with the count that proves it."""
    rows, surfaces = matrix['rows'], matrix['surfaces']
    lab_methods = [row for row in rows
                   if row['surface'] == 'method' and row.get('lab')]
    lab_verbs = [row for row in rows if row['surface'] == 'cli' and row.get('lab')]
    scripts = [row for row in rows if row['surface'] == 'script']
    out = ['## Not a verb — the buried half, said rather than omitted', '',
           'A capability nobody can enumerate is a capability nobody has. These are the',
           'groups that no help screen and no single page used to name.', '']
    if lab_methods:
        out += ['### Methods the catalog has and no flag applies', '',
                'Listed by `jdewitt methods` as `lab-reference-only`. Each one runs in the',
                'method-parity lab (' + ', '.join(
                    f'`{row["command"]}`' for row in lab_methods[:1]) + ') and none of',
                'them is reachable from an edit command:', '']
        for row in lab_methods:
            out.append(f'- `{row["id"].split(":", 1)[1]}` — {row["summary"]}')
        out.append('')
    if scripts:
        out += ['### Script-only entry points', '',
                'Named by a live surface and driven by no verb, so nothing under',
                '`jdewitt commands` mentions them and no schema gates what they print:', '']
        for row in scripts:
            out.append(f'- `{row["command"]}` — {row["summary"]}  \n  _'
                       f'{" ".join(row["limitation"].split())}_')
        out.append('')
    if lab_verbs:
        out += ['### Verbs that ship and are not certified', '',
                ', '.join(f'`{row["command"].replace("python -m jdewitt.cli ", "")}`'
                          for row in lab_verbs)
                + ' — each says so in its own help and in its row above: lab-only,',
                'experimental or unvalidated output. They are listed here because an agent',
                'that finds them by accident deserves to know before it spends a device.', '']
    implicit = surfaces.get('implicit_dispatch') or []
    if implicit:
        out += ['### Declared by the parser, dispatched by nothing', '',
                ', '.join(f'`{name}`' for name in implicit)
                + (': no branch of `main()` names it' if len(implicit) == 1
                   else ': no branch of `main()` names them')
                + ', so it rides the chain\'s terminal `else` — the lane whose modules are '
                + ', '.join(f'`jdewitt/{module}.py`'
                            for module in (surfaces.get('else_branch_modules') or []))
                + '. A verb added to the parser without a branch inherits that lane '
                  'instead of refusing, which is a defect the matrix reports every run.', '']
    unclassified = surfaces.get('unclassified_path_arguments') or []
    if unclassified:
        out += ['### Path flags this matrix cannot classify', '',
                f'{len(unclassified)}: '
                + ', '.join(f'`{item}`' for item in unclassified)
                + '. Reported rather than guessed: those flags contribute no artifact kind '
                  'to their row.', '']
    methods = surfaces.get('method_status') or {}
    if methods:
        out += ['### Method rows by status', '',
                ', '.join(f'{status}: {count}' for status, count in sorted(methods.items()))
                + ', from the catalog `jdewitt methods` prints. A `rejected` method is',
                'listed on purpose: an absence nobody can enumerate reads as a capability',
                'that might exist.', '']
    gates = surfaces.get('gates') or []
    if gates:
        out += ['### Gates', '',
                f'{_plural(len(gates), "entry", "entries")} in `scripts/gate_all.py`, the '
                'checks behind these claims: '
                + ', '.join(f'`{gate["name"]}`' for gate in gates
                            if gate['group'] == 'core') + '.', '']
    schemas = [name for name in (surfaces.get('schema_enforced') or []) if name]
    if schemas:
        out += ['### Schemas', '',
                f'{len(schemas)} verbs fail their own command when the writer drifts from '
                'a published schema: ' + ', '.join(f'`{name}`' for name in schemas) + '.',
                '']
    return out


# --------------------------------------------------------------------------------------
# the freshness gate
# --------------------------------------------------------------------------------------
HOST_DECIDED_ROW_KEYS = ('usable_now', 'uses_missing')
HOST_DECIDED_SUMMARY_KEYS = ('usable_now', 'not_usable_now')


def strip_environment(matrix):
    """The matrix with everything the host decides removed, for a strict comparison.

    Three places carry a fact about the interpreter rather than about the tree, and all
    three are stripped: the `environment` block, the two per-row verdicts, and the two
    summary counters that add them up. Missing the counters was the second leak of the
    same kind -- `--check` under a bare `python3` reported `$.summary.not_usable_now: 34
    != 25` against a file written under the venv, which is a fact about the interpreter
    and not a stale matrix.
    """
    stripped = {key: value for key, value in matrix.items() if key != 'environment'}
    stripped['summary'] = {key: value for key, value in matrix['summary'].items()
                           if key not in HOST_DECIDED_SUMMARY_KEYS}
    stripped['rows'] = [{key: value for key, value in row.items()
                         if key not in HOST_DECIDED_ROW_KEYS} for row in matrix['rows']]
    return stripped


def first_difference(left, right, path='$'):
    """A short breadcrumb to the first place two documents disagree, or None."""
    if type(left) is not type(right):
        return f'{path}: {type(left).__name__} != {type(right).__name__}'
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left:
                return f'{path}.{key}: absent from the generated matrix'
            if key not in right:
                return f'{path}.{key}: absent from the committed matrix'
            found = first_difference(left[key], right[key], f'{path}.{key}')
            if found:
                return found
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return f'{path}: {len(left)} entries != {len(right)}'
        for index, (one, two) in enumerate(zip(left, right)):
            found = first_difference(one, two, f'{path}[{index}]')
            if found:
                return found
        return None
    return None if left == right else f'{path}: {left!r} != {right!r}'


def subcommand_intent_problems(command_names, rows, surfaces):
    """Why a sub-verb intent entry is wrong, or an empty list.

    A table that quietly outlives its sub-verbs is how a taxonomy rots: the entry keeps
    claiming a capability the parser no longer has. Three conditions, all cheap: the verb
    is parsed, the sub-verb is one of its leaves, the intent is declared -- and the verb's
    own intent has to be one of the intents its sub-verbs carry, or the entry is filed
    somewhere the verb is not.
    """
    parser = None
    problems = []
    for (command, sub), intent in sorted(INTENT_BY_SUBCOMMAND.items()):
        if intent not in INTENT_ORDER:
            problems.append(f'{command} {sub}: {intent} is not a declared intent')
        if command not in command_names:
            problems.append(f'{command} {sub}: {command} is not a parsed verb')
            continue
        if parser is None:
            from jdewitt.cli import build_parser
            parser = build_parser()
        if sub not in leaf_subcommands(parser, command):
            problems.append(f'{command} {sub}: {command} has no {sub} sub-verb '
                            f'({", ".join(leaf_subcommands(parser, command))})')
    carried = {}
    for (command, _sub), intent in INTENT_BY_SUBCOMMAND.items():
        carried.setdefault(command, set()).add(intent)
    for row in rows:
        if row['surface'] != 'cli':
            continue
        recorded = {entry['intent'] for entry in row.get('subcommand_intents') or []}
        if recorded and row['intent'] not in recorded:
            problems.append(f'{row["id"]}: filed under {row["intent"]}, which none of its '
                            f'sub-verbs carries ({", ".join(sorted(recorded))})')
    for command, intents in sorted(carried.items()):
        row = next((row for row in rows if row['id'] == f'cmd:{command}'), None)
        if row is None:
            continue
        if len(intents) < 2:
            problems.append(f'{command}: every sub-verb carries {sorted(intents)[0]}, so '
                            'the entry says nothing the verb row does not')
    return problems


def check(matrix_path=None, doc_path=None, environment=None, probe_device=False):
    """The freshness gate plus the coverage checks. Returns {ok, checks, failures}."""
    matrix_path = Path(matrix_path or MATRIX_PATH)
    doc_path = Path(doc_path or DOC_PATH)
    checks, failures = [], []

    def record(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        if not ok:
            failures.append(f'{name}: {detail}')

    if not matrix_path.is_file():
        record('matrix_present', False, f'{matrix_path} does not exist: run --write')
        return {'ok': False, 'checks': checks, 'failures': failures}
    committed = json.loads(matrix_path.read_text(encoding='utf-8'))
    record('matrix_present', True,
           f'{matrix_path.name}: {len(committed.get("rows") or [])} rows')

    live_environment = environment or probe_environment(probe_device=probe_device)
    try:
        live = build(live_environment)
    except Exception as error:                     # noqa: BLE001 - reported, not raised
        record('matrix_builds', False, f'{type(error).__name__}: {error}')
        return {'ok': False, 'checks': checks, 'failures': failures}
    record('matrix_builds', True, f'{len(live["rows"])} rows derived from this tree')

    difference = first_difference(strip_environment(live), strip_environment(committed))
    record('matrix_fresh', difference is None,
           difference or 'the committed matrix equals what this tree generates')

    rebuilt = build(committed.get('environment') or {})
    difference = first_difference(rebuilt, committed)
    record('matrix_self_consistent', difference is None,
           difference or 'usable_now recomputes from the environment the file records')

    if doc_path.is_file():
        rendered = render_doc(committed)
        text = doc_path.read_text(encoding='utf-8')
        record('doc_fresh', rendered == text,
               f'{doc_path.name} re-renders to the committed bytes' if rendered == text
               else f'{doc_path.name} is stale: re-render with --write')
    else:
        record('doc_present', False, f'{doc_path} does not exist: run --write')

    names = {row['command'].rsplit(' ', 1)[-1] for row in committed['rows']
             if row['surface'] == 'cli'}
    live_names = {row['command'].rsplit(' ', 1)[-1] for row in live['rows']
                  if row['surface'] == 'cli'}
    record('command_coverage', names == live_names,
           f'{len(names)} verb rows for {len(live_names)} parsed verbs'
           + ('' if names == live_names
              else f'; missing {sorted(live_names - names)}; stale {sorted(names - live_names)}'))
    unclassified = sorted(row['id'] for row in committed['rows']
                          if row['intent'] == 'unclassified')
    stale_intents = sorted(set(INTENT_OF) - names)
    record('intent_coverage', not unclassified and not stale_intents,
           'every verb is classified by the intent table'
           if not unclassified and not stale_intents
           else f'unclassified: {unclassified}; intent entries naming no verb: {stale_intents}')
    subcommand_problems = subcommand_intent_problems(
        names, committed['rows'], live.get('surfaces') or {})
    record('subcommand_intent_coverage', not subcommand_problems,
           'every sub-verb intent names a real sub-verb of a real verb, and its verb is '
           'filed under one of the intents its sub-verbs carry'
           if not subcommand_problems else '; '.join(subcommand_problems))
    other = (committed.get('surfaces') or {}).get('unclassified_path_arguments') or []
    record('path_argument_coverage', not other,
           'every path flag resolves to an artifact kind' if not other
           else f'{len(other)} path flags resolve to no kind: {other[:5]}')
    shapeless = [row['id'] for row in committed['rows']
                 if not row.get('evidence') or not row.get('limitation')
                 or (row.get('path_flags') and not row['artifact_in']
                     and not row['artifact_out'])]
    record('row_evidence', not shapeless,
           'every row names its evidence and its limitation' if not shapeless
           else f'rows without evidence, limitation or an operand: {shapeless[:5]}')
    dispatchless = [row['id'] for row in committed['rows']
                    if row['surface'] == 'cli' and not row.get('handler_modules')
                    and row.get('dispatch') != 'implicit']
    record('dispatch_coverage', not dispatchless,
           'every verb names the modules its branch imports' if not dispatchless
           else f'verbs with no handler module: {dispatchless[:5]}')

    recorded = committed.get('environment') or {}
    drift = {}
    for key in ('python', 'platform'):
        if recorded.get(key) != live_environment.get(key):
            drift[key] = {'recorded': recorded.get(key), 'live': live_environment.get(key)}
    for name, present in sorted((live_environment.get('modules') or {}).items()):
        if (recorded.get('modules') or {}).get(name) != present:
            drift.setdefault('modules', {})[name] = {
                'recorded': (recorded.get('modules') or {}).get(name), 'live': present}
    record('environment_drift', True,
           'the live interpreter matches the recorded environment' if not drift
           else 'usable_now describes the recorded interpreter, not this one: '
                + json.dumps(drift, sort_keys=True))
    return {'ok': not failures, 'checks': checks, 'failures': failures}


def main():
    parser = argparse.ArgumentParser(
        description='Generate, render and gate the capability matrix.')
    parser.add_argument('--write', action='store_true',
                        help='regenerate the JSON matrix and the markdown page')
    parser.add_argument('--check', action='store_true',
                        help='exit 1 when the committed artifacts are stale or a check fails')
    parser.add_argument('--json', action='store_true',
                        help='print the check verdict as one JSON document')
    parser.add_argument('--probe-device', action='store_true',
                        help='ask torch, in a subprocess, whether a device is visible')
    parser.add_argument('--matrix', type=Path, default=MATRIX_PATH)
    parser.add_argument('--doc', type=Path, default=DOC_PATH)
    args = parser.parse_args()
    if args.write:
        try:
            environment = probe_environment(probe_device=args.probe_device)
            matrix = build(environment)
        except Exception as error:                 # noqa: BLE001 - exit 2, no traceback
            print(f'{SCHEMA}: could not build the matrix: {type(error).__name__}: {error}',
                  file=sys.stderr)
            return 2
        args.matrix.parent.mkdir(parents=True, exist_ok=True)
        args.matrix.write_text(dumps(matrix), encoding='utf-8')
        args.doc.write_text(render_doc(matrix), encoding='utf-8')
        print(json.dumps({'ok': True, 'rows': matrix['summary']['rows'],
                          'usable_now': matrix['summary']['usable_now'],
                          'written': [str(args.matrix), str(args.doc)]},
                         sort_keys=True))
        return 0
    if args.check:
        verdict = check(args.matrix, args.doc, probe_device=args.probe_device)
        print(json.dumps(verdict, indent=1, sort_keys=True))
        return 0 if verdict['ok'] else 1
    print(dumps(build(probe_environment(probe_device=args.probe_device))), end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
