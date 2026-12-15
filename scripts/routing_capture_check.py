#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Routing-capture proof: discovery, the read, the record shape, and the absent cases.

Run: ``python3 scripts/routing_capture_check.py [--json OUT]`` from the repo root. No
GPU, no model, no network, and — deliberately — **no torch**: the whole read path is
numpy plus duck typing, so the thing that ships is the thing this file measures. The
fixture is a tiny module tree built here (``toy_model``), not a checkpoint: it carries
the three shapes a real MoE stack has and one it must not be confused with.

What it proves, each as an assertion:

1. **The import is torch-free.** ``import jdewitt.routing`` in a fresh interpreter leaves
   ``torch`` out of ``sys.modules``, which is the repo rule for every module outside the
   ``fit`` extra (and why a plate-only install can still read routing).
2. **Discovery is structural.** A block's expert count comes from an expert group or a
   fused stack's expert dim, and its gate is the module that reads the residual width and
   writes that many scores. Layer 0 (group + gate), layer 1 (transposed gate) and layer 2
   (dense) resolve as 2 routed layers and 1 dense one, with the count, width, layout, k
   and k's source all named.
3. **The read is the router's own distribution.** On planted hidden states the recorded
   expert ids are the top-k of the mean router distribution and the weights are that
   distribution's own values — not renormalised, so their sum is <= 1 and the residue is
   reported.
4. **The read is a SPAN MEAN.** A span where expert A owns the first positions and
   expert B the last records both, at their average shares; a last-position read would
   have shown only B.
5. **The V1 record shape holds.** ``routing`` / ``routing_measured`` / ``routing_source``
   plus the additive detail, every row exactly ``layer``/``experts``/``weights``, ids
   descending by weight, none negative, none duplicated, ``sum(weights) <= 1`` — checked
   by the module's own ``validate_fields`` rather than by a copy of it here.
6. **A dense checkpoint is unmeasured, never zero.** No expert group => no sites =>
   ``routing_measured: false``, ``routing_source: "absent"``, ``routing: []`` and a typed
   note; and no row of zeros anywhere in the record.
7. **An unreadable block is reported, not guessed.** Two gates claiming one block, an
   expert group with no gate, and a gate that returns index tuples with no weight plane
   each produce their own typed code, and the layer is left out of ``routing``.
8. **The flag is the only thing that grows a record.** ``capture_one`` gains the routing
   fields through ONE guarded ``meta.update``, and the guarded statement is the only place
   in that function that touches routing — read straight out of ``jdewitt/capture.py``
   with ``ast``, so an unguarded write cannot hide in a diff. ``capture_one``'s
   ``record_routing`` default is False, and ``capture_command`` reads it with a
   ``getattr`` default, so a caller that never heard of the flag (a bare namespace built
   by reprobe) records today's bytes.
9. **The CLI declares what the reader reads.** ``--record-routing`` and
   ``--routing-top-k`` exist on the live ``capture`` parser (``jdewitt.cli.build_parser``)
   with the dests ``capture.py`` asks for.
10. **Old records still load.** A pre-routing row (no routing keys at all) loads through
    ``spanfit.load_records`` unchanged, and a routing row keeps every key it had — the
    addition is additive in the direction that matters.
11. **The audit stays clean.** ``scripts/architecture_config_audit.py`` reports no
    family-name branch in ``jdewitt/routing.py`` (or anywhere else).
12. **Determinism.** The same hidden states and gates produce byte-identical JSON twice.

What this file does NOT measure, so that no reader infers it: the ``.pt`` bytes of a real
capture need torch and a checkpoint, and no torch exists on this machine's default
interpreter. Checks 8 and 9 are the static half of that claim (the guarded write, the
parser surface); the dynamic half — ``torch.save`` of two payloads differing only by the
flag — is not run here and is not claimed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jdewitt import routing  # noqa: E402

HIDDEN = 16
FFN = 32
EXPERTS = 8
TOP_K = 2


# ---------------------------------------------------------------- the fixture model

class Node:
    """A module-tree node: named children plus a ``named_modules`` walk.

    It exists so the discovery code can be measured against a tree that is only
    *shaped* like a torch model. Everything ``jdewitt.routing`` touches
    (``named_modules``, ``weight``, ``register_forward_hook``, ``__len__``) is
    implemented here and nothing else, which is exactly the surface a real checkpoint
    has to expose for routing to be readable.
    """

    def _named_children(self):
        return [(name, value) for name, value in vars(self).items() if isinstance(value, Node)]

    def named_modules(self, prefix=''):
        yield prefix, self
        for name, child in self._named_children():
            child_prefix = f'{prefix}.{name}' if prefix else name
            yield from child.named_modules(child_prefix)

    def modules(self):
        return [module for _name, module in self.named_modules()]

    def __repr__(self):
        return f'<{type(self).__name__}>'


class NodeList(Node):
    """A ``ModuleList``-shaped container: length, iteration and indexed children."""

    def __init__(self, items):
        self.items = tuple(items)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def __getitem__(self, index):
        return self.items[index]

    def _named_children(self):
        return [(str(index), item) for index, item in enumerate(self.items)]


class Matrix(Node):
    """A weight plane: ``weight`` of shape ``[out, in]`` (or whatever the fixture wants)."""

    def __init__(self, weight, bias=None):
        self.weight = np.asarray(weight, dtype=np.float32)
        if bias is not None:
            self.bias = np.asarray(bias, dtype=np.float32)
        self.in_features = int(self.weight.shape[-1])
        self.out_features = int(self.weight.shape[-2])

    def register_forward_hook(self, hook):  # pragma: no cover - matrices are not hooked
        raise AssertionError('a plain matrix is not a hookable gate')

    def __len__(self):
        return 0


class Gate(Matrix):
    """The module a token is routed by: reads the residual, writes one score per expert.

    ``emit`` selects what the module *returns*, which is the difference between the reads
    the real world offers: per-expert logits (the model's own arithmetic, highest
    fidelity), already-normalised weights, or an index tuple from a fused kernel that no
    hook can read.
    """

    def __init__(self, weight, *, bias=None, row_per_expert=True, emit='logits'):
        super().__init__(weight, bias=bias)
        self.row_per_expert = bool(row_per_expert)
        self.emit = emit
        self.hooks = []
        self.calls = 0

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        gate = self

        class _Handle:
            def remove(self):
                if hook in gate.hooks:
                    gate.hooks.remove(hook)

        return _Handle()

    def logits(self, hidden):
        hidden = np.asarray(hidden, dtype=np.float64)
        weight = self.weight.astype(np.float64)
        scores = hidden @ weight.T if self.row_per_expert else hidden @ weight
        bias = getattr(self, 'bias', None)
        if bias is not None:
            scores = scores + bias.astype(np.float64)
        return scores

    def fire(self, hidden):
        """Run the module: compute its output, then call every attached hook, as torch does."""
        self.calls += 1
        scores = self.logits(hidden)
        if self.emit == 'logits':
            output = scores
        elif self.emit == 'weights':
            output = routing.softmax(scores)
        elif self.emit == 'indices':
            order = np.argsort(-scores, axis=-1)[..., :TOP_K]
            output = (order.astype(np.int64), np.full(order.shape, 1.0 / TOP_K))
        else:  # pragma: no cover - fixture guard
            raise AssertionError(self.emit)
        for hook in list(self.hooks):
            hook(self, (hidden,), output)
        return output


class Expert(Node):
    """One expert: two matrices, so a group of them is FFN-shaped and not a stack of Linears."""

    def __init__(self, rng):
        self.w1 = Matrix(rng.standard_normal((FFN, HIDDEN)) * 0.05)
        self.w2 = Matrix(rng.standard_normal((HIDDEN, FFN)) * 0.05)


class Block(Node):
    """One decoder block: routed (expert group + gate), transposed, or dense."""

    def __init__(self, rng, *, experts=EXPERTS, gate=True, transposed_gate=False,
                 emit='logits', second_gate=False, bias=None, fused_stack=False,
                 group=True):
        self.attn_out = Matrix(rng.standard_normal((HIDDEN, HIDDEN)) * 0.05)
        if not experts:
            self.down = Matrix(rng.standard_normal((HIDDEN, FFN)) * 0.05)
            return
        if group:
            self.experts = NodeList([Expert(rng) for _ in range(experts)])
        if fused_stack:
            # `[out, experts, in]`, the fused-transposed layout: its expert dim is 1.
            self.fused_down = Matrix(rng.standard_normal((HIDDEN, experts, FFN)) * 0.05)
        if gate:
            weight = rng.standard_normal((experts, HIDDEN))
            if transposed_gate:
                weight = weight.T
            self.gate = Gate(weight, row_per_expert=not transposed_gate, emit=emit, bias=bias)
            if second_gate:
                self.gate_alt = Gate(rng.standard_normal((experts, HIDDEN)), emit=emit)


class BlindGate(Node):
    """A fused-kernel gate: index tuples out, and no weight plane to fall back on.

    It is the one shape a hook genuinely cannot read — the module did the selection
    inside its own compiled forward — so it is the fixture for 'unmeasured, not zero'.
    """

    def __init__(self):
        self.hooks = []
        self.calls = 0

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        gate = self

        class _Handle:
            def remove(self):
                if hook in gate.hooks:
                    gate.hooks.remove(hook)

        return _Handle()

    def fire(self, hidden):
        self.calls += 1
        output = (np.zeros((hidden.shape[0], TOP_K), dtype=np.int64),
                  np.zeros((hidden.shape[0], TOP_K)))
        for hook in list(self.hooks):
            hook(self, (np.zeros_like(hidden),), output)


class ToyModel(Node):
    """A stack whose forward is 'each block fires its gate', i.e. the routing path only."""

    def __init__(self, blocks):
        self.blocks = NodeList(blocks)

    def forward(self, hidden):
        for block in self.blocks:
            gate = getattr(block, 'gate', None)
            if gate is not None:
                gate.fire(hidden)
        return hidden


def toy_model(*, seed=17, layers=3, experts=EXPERTS, emit='logits', transposed_layer=1,
              dense_layer=2, ambiguous_layer=None, no_gate_layer=None,
              fused_stack_layer=None, no_group_layer=None):
    """The fixture model: routed, transposed-gate and dense layers in one stack."""
    rng = np.random.default_rng(seed)
    blocks = []
    for index in range(layers):
        if index == dense_layer:
            blocks.append(Block(rng, experts=0))
        elif index == ambiguous_layer:
            blocks.append(Block(rng, second_gate=True))
        elif index == no_gate_layer:
            blocks.append(Block(rng, gate=False))
        else:
            blocks.append(Block(rng, experts=experts, transposed_gate=(index == transposed_layer),
                                emit=emit, fused_stack=(index == fused_stack_layer),
                                group=(index != no_group_layer),
                                bias=(np.zeros(experts, dtype=np.float64)
                                      if index == transposed_layer else None)))
    return ToyModel(blocks)


def config_for(k):
    """A config object with the one attribute this module reads, plus nothing else."""
    return SimpleNamespace(num_experts_per_tok=k)


def planted_hidden(gate, experts, positions=6, gain=4.0):
    """Hidden states the gate reads: the span's mean is dominated by ``experts``.

    The rows are scaled copies of the named experts' own gate rows, so the top-k of the
    mean distribution is a fact about the fixture, not about the random draw.
    """
    weight = np.asarray(gate.weight, dtype=np.float64)
    if not gate.row_per_expert:
        weight = weight.T
    rows = []
    for offset in range(positions):
        rows.append(gain * weight[experts[offset % len(experts)]])
    return np.asarray(rows, dtype=np.float64)


def two_winners(gate, first, second, positions=6, split=3, gain=4.0):
    """A span whose first ``split`` positions go to one expert and the rest to another."""
    weight = np.asarray(gate.weight, dtype=np.float64)
    if not gate.row_per_expert:
        weight = weight.T
    rows = [gain * weight[first] for _ in range(split)]
    rows += [gain * weight[second] for _ in range(positions - split)]
    return np.asarray(rows, dtype=np.float64)


# ------------------------------------------------------------------------ the checks

class Check:
    """Named assertions; the run prints ONE JSON document and nothing else.

    stdout is the document, so ``... | jq .`` and ``json.load(sys.stdin)`` work. A
    readable line per check is ``--human``, never the default: prose mixed into stdout
    is not a JSON document, and a harness that has to strip it is a harness that can
    strip the wrong thing.
    """

    def __init__(self, human=False):
        self.rows = []
        self.human = bool(human)

    def ok(self, name, condition, **facts):
        clean = {key: value for key, value in facts.items()
                 if isinstance(value, (str, int, float, bool, list, dict, type(None)))}
        self.rows.append({'check': name, 'ok': bool(condition), 'facts': clean})
        if self.human:
            marker = 'PASS' if condition else 'FAIL'
            detail = ', '.join(f'{key}={value}' for key, value in clean.items())
            print(f'[{marker}] {name}' + (f'  ({detail})' if detail else ''), flush=True)
        return bool(condition)

    def document(self, **extra):
        failures = [row for row in self.rows if not row['ok']]
        return {'ok': not failures, 'schema': routing.SCHEMA,
                'checks': self.rows, 'passed': len(self.rows) - len(failures),
                'failed': len(failures),
                'failures': [{'check': row['check'], 'facts': row['facts']} for row in failures],
                **extra}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_is_torch_free():
    """``import jdewitt.routing`` in a FRESH interpreter, then report what it loaded."""
    code = ('import sys; sys.path.insert(0, %r); import jdewitt.routing as r; '
            'print(int("torch" in sys.modules), int("transformers" in sys.modules))' % str(REPO))
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    if result.returncode != 0:  # pragma: no cover - a broken import is its own failure
        return {'ok': False, 'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()[-400:]}
    torch_loaded, transformers_loaded = (int(part) for part in result.stdout.split())
    return {'ok': not torch_loaded and not transformers_loaded,
            'torch_loaded': bool(torch_loaded), 'transformers_loaded': bool(transformers_loaded)}


def capture_ast_report():
    """What ``jdewitt/capture.py`` does with routing, read out of its own syntax tree.

    The claim under test is 'the flag is the only thing that grows a record'. A grep
    cannot express it, so this walks the AST: every reference to ``routing.*`` inside
    ``capture_one`` must sit under an ``if`` that tests ``record_routing``, and the
    ``record_routing`` default must be False so a caller that never heard of the flag
    cannot switch it on by accident.
    """
    source = (REPO / 'jdewitt' / 'capture.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def enclosing_ifs(node):
        seen, cursor = [], parents.get(node)
        while cursor is not None:
            if isinstance(cursor, ast.If):
                seen.append(cursor)
            cursor = parents.get(cursor)
        return seen

    def names_a_flag(node):
        return any(isinstance(inner, ast.Name) and inner.id == 'record_routing'
                   for inner in ast.walk(node))

    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    capture_one = functions.get('capture_one')
    capture_command = functions.get('capture_command')
    report = {'capture_one_found': capture_one is not None,
              'capture_command_found': capture_command is not None}
    if capture_one is None or capture_command is None:  # pragma: no cover
        return report

    arguments = [argument.arg for argument in capture_one.args.args + capture_one.args.kwonlyargs]
    positional, defaults = capture_one.args.args, capture_one.args.defaults
    default_by_name = {}
    for argument, default in zip(positional[len(positional) - len(defaults):] if defaults else [],
                                 defaults):
        default_by_name[argument.arg] = getattr(default, 'value', '<expression>')
    for argument, default in zip(capture_one.args.kwonlyargs, capture_one.args.kw_defaults):
        if default is not None:
            default_by_name[argument.arg] = getattr(default, 'value', '<expression>')
    report['record_routing_parameter'] = 'record_routing' in arguments
    report['record_routing_default'] = default_by_name.get('record_routing', 'missing')

    unguarded, guarded, updates, taps = [], 0, 0, 0
    for node in ast.walk(capture_one):
        if (not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name)
                or node.value.id != 'routing'):
            continue
        if any(names_a_flag(statement) for statement in enclosing_ifs(node)):
            guarded += 1
        else:
            unguarded.append(f'{node.attr} at line {node.lineno}')
        if node.attr == 'RoutingCapture':
            taps += 1
    report['tap_constructed'] = taps
    for node in ast.walk(capture_one):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'update'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'meta'
                and any(names_a_flag(statement) for statement in enclosing_ifs(node))):
            updates += 1
    report['routing_references_guarded'] = guarded
    report['routing_references_unguarded'] = unguarded
    report['guarded_meta_updates'] = updates

    command_source = ast.get_source_segment(source, capture_command) or ''
    report['command_reads_flag'] = "getattr(args, \"record_routing\", False)" in command_source
    report['command_reads_top_k'] = "getattr(args, \"routing_top_k\", None)" in command_source
    report['command_passes_sites'] = 'routing_sites=routing_sites' in command_source
    report['command_passes_notes'] = 'routing_notes=routing_notes' in command_source
    report['one_measurement_update'] = command_source.count('meta.update') == 0
    report['detach_in_finally'] = 'routing_tap.detach()' in (ast.get_source_segment(source, capture_one) or '')
    return report


def cli_surface_report():
    """The live parser's own view of the flags, built through ``jdewitt.cli.build_parser``."""
    from jdewitt.arguments import ROUTING_FLAGS
    from jdewitt.cli import build_parser

    parser = build_parser()
    subparsers = next(action for action in parser._actions
                      if isinstance(action, argparse._SubParsersAction))
    capture = subparsers.choices['capture']
    declared = {option: action.dest for action in capture._actions
                for option in action.option_strings}
    wanted = {'--record-routing': 'record_routing', '--routing-top-k': 'routing_top_k'}
    return {'declared': {option: declared.get(option) for option in wanted},
            'matches_reader': all(declared.get(option) == dest for option, dest in wanted.items()),
            'declared_in_arguments': ROUTING_FLAGS == {'record-routing': 'record_routing',
                                                       'routing-top-k': 'routing_top_k'}}


def record_problems(fields):
    return routing.validate_fields(fields)


def zero_like_scan(value, path='record'):
    """Every recorded WEIGHTS vector that is all zeros — what the contract forbids.

    Only ``weights`` is scanned, and only where it sits: a layer index list such as
    ``unread_layers: [0]`` is a list holding a zero and is not a fabricated probability,
    so a blanket scan would flag the honest record and miss nothing real.
    """
    hits = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'weights' and isinstance(item, list) and item and all(
                    isinstance(number, (int, float)) and float(number) == 0.0 for number in item):
                hits.append(f'{path}.{key}')
                continue
            hits.extend(zero_like_scan(item, f'{path}.{key}'))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            hits.extend(zero_like_scan(item, f'{path}[{index}]'))
    return hits


def run(tmp, check, self_check=True):
    """Every check, in the order the docstring promises.

    ``self_check`` re-runs this file in a child interpreter to prove stdout is a JSON
    document and nothing else. The child is told not to repeat that, or the row would
    fork itself forever.
    """
    if self_check:
        # The child is this same file with the row switched off, so its own document can
        # be ok:true. A child that judged itself would report 'not ok' for having been
        # asked, and the parent would read that as a broken stdout.
        child = subprocess.run(
            [sys.executable, str(REPO / 'scripts' / 'routing_capture_check.py'), '--no-self-check'],
            capture_output=True, text=True, cwd=str(REPO))
        try:
            parsed = json.loads(child.stdout)
            clean = isinstance(parsed, dict) and 'ok' in parsed and 'checks' in parsed
        except json.JSONDecodeError:
            parsed, clean = None, False
        check.ok('stdout_is_one_json_document_and_nothing_else',
                 child.returncode == 0 and clean and parsed.get('ok') is True,
                 exit=child.returncode,
                 parsed_ok=None if parsed is None else parsed.get('ok'),
                 parsed_checks=None if parsed is None else len(parsed.get('checks') or ()),
                 stdout_bytes=len(child.stdout),
                 first_line=child.stdout.splitlines()[0][:60] if child.stdout else '')

    imported = import_is_torch_free()
    check.ok('import_jdewitt_routing_does_not_import_torch', imported['ok'], **imported)

    from scripts.architecture_config_audit import audit
    report = audit(REPO)
    own = [finding for finding in report['findings'] if finding['file'] == 'jdewitt/routing.py']
    check.ok('architecture_audit_clean_for_routing', report['ok'] and not own,
             findings=len(report['findings']), in_routing=len(own),
             allowed=len(report['allowed']))

    # --- discovery -----------------------------------------------------------
    model = toy_model()
    sites, notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    described = routing.describe_sites(sites)
    check.ok('discovery_finds_the_routed_layers_only',
             [site.layer for site in sites] == [0, 1] and not notes,
             layers=[site.layer for site in sites], notes=[note['code'] for note in notes])
    check.ok('discovery_names_module_count_width_topk',
             all(site.experts == EXPERTS and site.hidden == HIDDEN for site in sites)
             and all(site.top_k == TOP_K and site.top_k_source == 'config' for site in sites),
             sites=[{k: row[k] for k in ('layer', 'experts', 'hidden', 'top_k', 'top_k_source')}
                    for row in described])
    check.ok('discovery_reads_the_transposed_gate',
             described[1]['layout'] == 'column-per-expert'
             and described[0]['layout'] == 'row-per-expert',
             layouts=[row['layout'] for row in described])
    evidence = routing.expert_count_evidence(model.blocks[0])
    check.ok('expert_count_comes_from_the_group_not_the_gate',
             set(evidence) == {EXPERTS}
             and any('matrices' in witness for witness in evidence[EXPERTS]),
             evidence={str(count): witnesses for count, witnesses in evidence.items()})
    fused = toy_model(fused_stack_layer=1)
    fused_sites, fused_notes = routing.discover_sites(fused.blocks, width=HIDDEN,
                                                     config=config_for(TOP_K))
    stack_evidence = routing.expert_count_evidence(fused.blocks[1])
    check.ok('fused_stack_states_its_expert_dim',
             EXPERTS in stack_evidence
             and any('weight[1]' in witness for witness in stack_evidence[EXPERTS])
             and [site.layer for site in fused_sites] == [0, 1]
             and [site.experts for site in fused_sites] == [EXPERTS, EXPERTS],
             evidence={str(count): witnesses for count, witnesses in stack_evidence.items()},
             experts=[site.experts for site in fused_sites])
    check.ok('a_second_leading_dim_is_resolved_by_the_gate_not_refused',
             [note['code'] for note in fused_notes] == [routing.NOTE_COUNT_RESOLVED]
             and fused_notes[0]['experts'] == EXPERTS
             and fused_notes[0]['counts'] == [EXPERTS, HIDDEN]
             and fused_notes[0]['dropped'] == [HIDDEN],
             notes=[note['code'] for note in fused_notes],
             counts=fused_notes[0]['counts'] if fused_notes else [],
             dropped=fused_notes[0]['dropped'] if fused_notes else [])
    # A block with a fused stack and NO expert group: its two leading dims are the only
    # count evidence, and one of them is the residual width (a writeback shape).
    fused_only = toy_model(fused_stack_layer=1, no_group_layer=1)
    fused_only_sites, fused_only_notes = routing.discover_sites(
        fused_only.blocks, width=HIDDEN, config=config_for(TOP_K))
    check.ok('a_width_wide_writeback_is_never_read_as_a_router',
             [site.experts for site in fused_only_sites] == [EXPERTS, EXPERTS]
             and all(site.experts != HIDDEN for site in fused_only_sites)
             and [note['code'] for note in fused_only_notes] == [routing.NOTE_COUNT_RESOLVED],
             width=HIDDEN, experts=[site.experts for site in fused_only_sites],
             notes=[note['code'] for note in fused_only_notes])

    top_k_default = routing.discover_sites(toy_model().blocks, width=HIDDEN)[0]
    check.ok('top_k_falls_back_with_a_label',
             [site.top_k for site in top_k_default] == [routing.DEFAULT_TOP_K] * 2
             and [site.top_k_source for site in top_k_default] == ['default'] * 2,
             top_k=[site.top_k for site in top_k_default])
    forced = routing.discover_sites(toy_model().blocks, width=HIDDEN, top_k=3)[0]
    check.ok('top_k_flag_wins_and_clamps',
             [site.top_k for site in forced] == [3, 3]
             and [site.top_k_source for site in forced] == ['flag', 'flag'],
             top_k=[site.top_k for site in forced])
    clamped = routing.discover_sites(toy_model(experts=3).blocks, width=HIDDEN, top_k=99)[0]
    check.ok('top_k_never_exceeds_the_expert_count',
             [site.top_k for site in clamped] == [3, 3], experts=3,
             top_k=[site.top_k for site in clamped])

    # --- absent / refused cases ---------------------------------------------
    dense = toy_model(experts=0, layers=3)
    check.ok('dense_model_has_no_sites',
             routing.discover_sites(dense.blocks, width=HIDDEN)[0] == []
             and not any(routing.expert_count_evidence(block) for block in dense.blocks),
             blocks=len(dense.blocks))
    absent = routing.RoutingCapture([], position=0, span_end=None).measurement()
    check.ok('dense_model_is_unmeasured_never_zero',
             absent['routing'] == [] and absent['routing_measured'] is False
             and absent['routing_source'] == 'absent'
             and absent['routing_note']['code'] == routing.NOTE_ABSENT
             and not record_problems(absent),
             note=absent['routing_note']['code'])
    check.ok('unmeasured_record_holds_no_zero_row', not zero_like_scan(absent),
             hits=zero_like_scan(absent))

    ambiguous = toy_model(ambiguous_layer=1)
    ambiguous_sites, ambiguous_notes = routing.discover_sites(ambiguous.blocks, width=HIDDEN)
    check.ok('two_gates_in_one_block_are_refused_not_guessed',
             [site.layer for site in ambiguous_sites] == [0]
             and [note['code'] for note in ambiguous_notes] == [routing.NOTE_AMBIGUOUS],
             sites=[site.layer for site in ambiguous_sites],
             notes=[note['code'] for note in ambiguous_notes],
             candidates=ambiguous_notes[0]['candidates'] if ambiguous_notes else [])

    gateless = toy_model(no_gate_layer=1)
    gateless_sites, gateless_notes = routing.discover_sites(gateless.blocks, width=HIDDEN)
    check.ok('experts_without_a_gate_are_named_unmeasured',
             [site.layer for site in gateless_sites] == [0]
             and [note['code'] for note in gateless_notes] == [routing.NOTE_GATE_UNKNOWN],
             notes=[note['code'] for note in gateless_notes])

    # --- the read ------------------------------------------------------------
    model = toy_model()
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    gate = model.blocks[0].gate
    hidden = planted_hidden(gate, (5, 5, 5, 5, 5, 5))
    with routing.RoutingCapture(sites, position=0, span_end=6) as tap:
        model.forward(hidden)
    fields = tap.measurement()
    check.ok('read_is_measured_with_the_contract_keys',
             all(key in fields for key in routing.FIELDS) and fields['routing_measured'] is True
             and fields['routing_source'] == 'logits' and not record_problems(fields),
             source=fields['routing_source'], rows=len(fields['routing']),
             problems=record_problems(fields)[:2])
    check.ok('read_rows_are_exactly_layer_experts_weights',
             all(set(row) == {'layer', 'experts', 'weights'} for row in fields['routing']),
             keys=sorted(fields['routing'][0]))

    expected = routing.softmax(gate.logits(hidden)).mean(axis=0)
    order = np.argsort(-expected, kind='stable')[:TOP_K]
    row = fields['routing'][0]
    check.ok('read_is_the_router_own_distribution',
             row['experts'] == [int(index) for index in order]
             and np.allclose(row['weights'], [round(float(expected[i]), 6) for i in order],
                             atol=1e-6)
             and abs(sum(row['weights']) - float(expected[order].sum())) < 1e-6,
             experts=row['experts'], weights=row['weights'],
             expected=[round(float(expected[i]), 6) for i in order])
    check.ok('planted_expert_is_ranked_first', row['experts'][0] == 5,
             experts=row['experts'])
    soft_hidden = np.random.default_rng(4).standard_normal((6, HIDDEN))
    with routing.RoutingCapture(sites, position=0, span_end=6) as tap:
        model.forward(soft_hidden)
    soft = tap.measurement()
    soft_row = next(row for row in soft['routing'] if row['layer'] == 0)
    soft_detail = soft['routing_detail']['per_layer']['0']
    check.ok('weights_are_not_renormalised_after_truncation',
             sum(soft_row['weights']) <= 1.0 + 1e-9
             and abs(soft_detail['recorded_sum'] - sum(soft_row['weights'])) < 1e-9
             and abs(soft_detail['distribution_sum'] - 1.0) < 1e-6,
             recorded=round(sum(soft_row['weights']), 6),
             recorded_sum=soft_detail['recorded_sum'],
             distribution_sum=soft_detail['distribution_sum'],
             experts=soft_row['experts'])
    check.ok('the_residue_is_what_the_cut_removed_not_the_distribution_sum',
             soft_detail['truncated_mass'] > 0.2
             and abs(soft_detail['truncated_mass']
                     - (soft_detail['distribution_sum'] - soft_detail['recorded_sum'])) < 1e-9,
             truncated_mass=soft_detail['truncated_mass'],
             distribution_sum=soft_detail['distribution_sum'],
             recorded_sum=soft_detail['recorded_sum'])
    check.ok('detail_names_the_derivation_and_the_span',
             'module-output-logits' == fields['routing_detail']['per_layer']['0']['derivation']
             and fields['routing_detail']['positions'] == 6
             and fields['routing_detail']['layers'] == [0, 1],
             detail={k: fields['routing_detail'][k] for k in ('positions', 'layers')})
    check.ok('record_fields_projects_just_the_contract',
             set(routing.record_fields(fields)) == set(routing.FIELDS),
             keys=sorted(routing.record_fields(fields)))

    # the span mean, not the last position
    model = toy_model()
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    gate = model.blocks[0].gate
    hidden = two_winners(gate, 3, 6, positions=6, split=3)
    with routing.RoutingCapture(sites, position=0, span_end=6) as tap:
        model.forward(hidden)
    rows = tap.measurement()['routing']
    first = next(row for row in rows if row['layer'] == 0)
    last_position = routing.softmax(gate.logits(hidden))[-1]
    check.ok('read_averages_the_span_not_the_last_token',
             set(first['experts'][:2]) == {3, 6}
             and abs(first['weights'][0] - first['weights'][1]) < 0.05
             and int(np.argmax(last_position)) == 6,
             experts=first['experts'], weights=first['weights'],
             last_position_argmax=int(np.argmax(last_position)))
    model = toy_model()
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    gate = model.blocks[0].gate
    hidden = planted_hidden(gate, (2,), positions=5)
    with routing.RoutingCapture(sites, position=4, span_end=None) as tap:
        model.forward(hidden)
    single = next(row for row in tap.measurement()['routing'] if row['layer'] == 0)
    at_four = routing.softmax(gate.logits(hidden))[4]
    order = np.argsort(-at_four, kind='stable')[:TOP_K]
    check.ok('single_position_read_is_that_position',
             single['experts'] == [int(index) for index in order],
             experts=single['experts'], expected=[int(index) for index in order])

    # --- R2: a wide uniform gate must not accuse itself of renormalising -----
    wide = toy_model(experts=1024)
    wide_sites, _notes = routing.discover_sites(wide.blocks, width=HIDDEN,
                                                config=config_for(1024))
    uniform = np.zeros((2, HIDDEN)) + 0.0
    wide_rows = routing.RoutingCapture(wide_sites, position=0, span_end=2)
    wide_gate = wide.blocks[0].gate
    wide_gate.weight = np.zeros((1024, HIDDEN), dtype=np.float32)  # every logit equal
    with wide_rows:
        wide.forward(uniform)
    wide_fields = wide_rows.measurement()
    wide_row = next(row for row in wide_fields['routing'] if row['layer'] == 0)
    wide_detail = wide_fields['routing_detail']['per_layer']['0']
    check.ok('a_wide_uniform_gate_sums_at_most_one_and_validates',
             len(wide_row['weights']) == 1024
             and sum(wide_row['weights']) <= 1.0 + 1e-12
             and not record_problems(wide_fields),
             experts=len(wide_row['weights']),
             recorded_sum=round(sum(wide_row['weights']), 6),
             problems=[problem['code'] for problem in record_problems(wide_fields)][:3],
             truncated_mass=wide_detail['truncated_mass'])

    # --- R3: a count equal to the residual width is SAID, not dropped -------
    width_is_count = toy_model(experts=HIDDEN, transposed_layer=None)
    width_sites, width_notes = routing.discover_sites(width_is_count.blocks, width=HIDDEN)
    check.ok('a_count_equal_to_the_width_is_a_note_not_a_silent_drop',
             width_sites == []
             and [note['code'] for note in width_notes]
             == [routing.NOTE_COUNT_IS_WIDTH] * 2
             and [note['layer'] for note in width_notes] == [0, 1]
             and all(note['hidden'] == HIDDEN for note in width_notes),
             notes=[note['code'] for note in width_notes],
             layers=[note['layer'] for note in width_notes])
    unread_record = routing.RoutingCapture([], position=0, span_end=2,
                                           notes=width_notes).measurement()
    check.ok('an_unreadable_block_is_not_reported_as_nothing_routing',
             unread_record['routing_measured'] is False
             and unread_record['routing'] == []
             and unread_record['routing_note']['code'] == routing.NOTE_COUNT_IS_WIDTH
             and unread_record['routing_note']['code'] != routing.NOTE_ABSENT
             and unread_record['routing_detail']['unread_layers'] == [0, 1],
             note=unread_record['routing_note']['code'],
             unread_layers=unread_record['routing_detail']['unread_layers'])
    partially = toy_model(ambiguous_layer=1)
    partial_sites, partial_notes = routing.discover_sites(partially.blocks, width=HIDDEN,
                                                          config=config_for(TOP_K))
    with routing.RoutingCapture(partial_sites, position=0, span_end=2,
                               notes=partial_notes) as tap:
        partially.blocks[0].gate.fire(planted_hidden(partially.blocks[0].gate, (0,), positions=2))
    partial_fields = tap.measurement()
    check.ok('a_dropped_layer_rides_along_as_an_unread_layer',
             partial_fields['routing_measured'] is True
             and partial_fields['routing_note']['code'] == routing.NOTE_PARTIAL
             and partial_fields['routing_note']['unread_layers'] == [1]
             and partial_fields['routing_detail']['discovery_notes'],
             note=partial_fields['routing_note']['code'],
             unread=partial_fields['routing_note']['unread_layers'])

    # --- the two weaker reads ----------------------------------------------
    model = toy_model(emit='weights')
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    gate = model.blocks[0].gate
    hidden = planted_hidden(gate, (1,), positions=4)
    with routing.RoutingCapture(sites, position=0, span_end=4) as tap:
        model.forward(hidden)
    weights_read = tap.measurement()
    check.ok('module_returned_weights_are_labelled_gate',
             weights_read['routing_source'] == 'gate'
             and weights_read['routing_detail']['per_layer']['0']['derivation'] == 'module-output-weights'
             and not record_problems(weights_read),
             source=weights_read['routing_source'], derivation=weights_read['routing_detail']['per_layer']['0']['derivation'])

    model = toy_model(emit='indices')
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    gate = model.blocks[0].gate
    hidden = planted_hidden(gate, (4,), positions=4)
    with routing.RoutingCapture(sites, position=0, span_end=4) as tap:
        model.forward(hidden)
    recomputed = tap.measurement()
    check.ok('index_tuple_falls_back_to_the_gate_weight',
             recomputed['routing_source'] == 'gate'
             and recomputed['routing_detail']['per_layer']['0']['derivation'] == 'weight-times-input'
             and recomputed['routing_note']['code'] == routing.NOTE_GATE_RECOMPUTED
             and recomputed['routing'][0]['experts'][0] == 4,
             note=recomputed['routing_note']['code'], experts=recomputed['routing'][0]['experts'])

    model = toy_model()
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    blind = sites[0]
    blind_gate = BlindGate()
    blind_site = routing.RouterSite(layer=blind.layer, module=blind_gate,
                                    path=blind.path, experts=blind.experts, hidden=blind.hidden)
    tap = routing.RoutingCapture([blind_site], position=0, span_end=2).attach()
    blind_gate.fire(np.zeros((2, HIDDEN)))
    tap.detach()
    unreadable = tap.measurement()
    check.ok('unreadable_gate_is_unmeasured_not_zero',
             unreadable['routing_measured'] is False and unreadable['routing'] == []
             and unreadable['routing_source'] == 'absent'
             and unreadable['routing_note']['code'] == routing.NOTE_OUTPUT_UNREADABLE
             and not zero_like_scan(unreadable),
             note=unreadable['routing_note']['code'])

    model = toy_model()
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    tap = routing.RoutingCapture(sites, position=0, span_end=4).attach()
    tap.detach()  # detached before any forward: nothing was read
    unfired = tap.measurement()
    check.ok('a_gate_that_never_fires_is_unmeasured',
             unfired['routing_measured'] is False
             and unfired['routing_note']['code'] == routing.NOTE_HOOK_DID_NOT_FIRE,
             note=unfired['routing_note']['code'])

    model = toy_model()
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    gate = model.blocks[0].gate
    hidden = planted_hidden(gate, (0,), positions=3)
    with routing.RoutingCapture(sites, position=7, span_end=None) as tap:
        model.forward(hidden)
    short = tap.measurement()
    check.ok('a_position_past_the_span_is_a_typed_note',
             short['routing_measured'] is False
             and short['routing_note']['code'] == routing.NOTE_POSITION_OUT_OF_RANGE,
             note=short['routing_note']['code'])

    # partial coverage: one layer measured, one refused
    model = toy_model(emit='logits')
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    partial = routing.RoutingCapture(sites[:1], position=0, span_end=3).attach()
    model.blocks[0].gate.fire(planted_hidden(model.blocks[0].gate, (3,), positions=3))
    partial.detach()
    partial_model = toy_model()
    partial_sites, _pn = routing.discover_sites(partial_model.blocks, width=HIDDEN,
                                                config=config_for(TOP_K))
    tap = routing.RoutingCapture(partial_sites, position=0, span_end=3).attach()
    tap.skipped[partial_sites[1].layer] = {'code': routing.NOTE_OUTPUT_UNREADABLE,
                                           'message': 'fixture: layer 1 left unread'}
    partial_model.blocks[0].gate.fire(planted_hidden(partial_model.blocks[0].gate, (2,), positions=3))
    tap.detach()
    partial_fields = tap.measurement()
    check.ok('partial_coverage_says_which_layer_is_unmeasured',
             partial_fields['routing_measured'] is True
             and [row['layer'] for row in partial_fields['routing']] == [0]
             and partial_fields['routing_note']['code'] == routing.NOTE_PARTIAL
             and partial_fields['routing_detail']['skipped'],
             layers=[row['layer'] for row in partial_fields['routing']],
             note=partial_fields['routing_note']['code'])

    # --- the shape validator itself is not trivially permissive --------------
    broken = {'routing': [{'layer': 0, 'experts': [0, 1], 'weights': [0.2, 0.5]}],
              'routing_measured': True, 'routing_source': 'logits', 'routing_note': None}
    problems = record_problems(broken)
    check.ok('validator_catches_an_unsorted_row',
             any(problem['code'] == 'ROUTING_WEIGHT_ORDER' for problem in problems),
             codes=[problem['code'] for problem in problems])
    zeroed = {'routing': [{'layer': 0, 'experts': [0], 'weights': [0.0]}],
              'routing_measured': False, 'routing_source': 'absent', 'routing_note': None}
    check.ok('validator_catches_an_unmeasured_zero_row',
             any(problem['code'] == 'ROUTING_UNMEASURED_WITH_ROWS' for problem in record_problems(zeroed)),
             codes=[problem['code'] for problem in record_problems(zeroed)])

    # --- the flag is the only thing that grows a record ----------------------
    ast_report = capture_ast_report()
    check.ok('capture_grows_routing_only_under_the_flag',
             ast_report.get('record_routing_parameter') is True
             and ast_report.get('record_routing_default') is False
             and not ast_report.get('routing_references_unguarded')
             and ast_report.get('guarded_meta_updates') == 1
             and ast_report.get('tap_constructed') == 1,
             **{key: value for key, value in ast_report.items()
                if key in ('record_routing_default', 'routing_references_guarded',
                           'routing_references_unguarded', 'guarded_meta_updates',
                           'tap_constructed')})
    check.ok('capture_command_reads_the_flag_off_by_default',
             ast_report.get('command_reads_flag') is True
             and ast_report.get('command_reads_top_k') is True
             and ast_report.get('command_passes_sites') is True
             and ast_report.get('command_passes_notes') is True
             and ast_report.get('detach_in_finally') is True,
             reads_flag=ast_report.get('command_reads_flag'),
             detaches=ast_report.get('detach_in_finally'))

    surface = cli_surface_report()
    check.ok('cli_declares_the_flags_the_reader_reads',
             surface['matches_reader'] and surface['declared_in_arguments'],
             declared=surface['declared'])

    # --- the code catalogue and the text form (contract v1.1) ---------------
    source = (REPO / 'jdewitt' / 'routing.py').read_text(encoding='utf-8')
    literals = set(re.findall(r"'(ROUTING_[A-Z_]+)'", source))
    declared = set(routing.NOTE_MEANINGS) | set(routing.VALIDATOR_CODES)
    constants = {value for name, value in vars(routing).items()
                 if name.startswith('NOTE_') and isinstance(value, str)}
    check.ok('every_code_is_declared_and_no_code_is_orphaned',
             literals == declared and constants == set(routing.NOTE_MEANINGS),
             emitted=len(literals), declared=len(declared),
             undeclared=sorted(literals - declared), orphaned=sorted(declared - literals),
             constants_missing=sorted(constants - set(routing.NOTE_MEANINGS)))
    check.ok('every_code_states_its_meaning_and_its_missing_operand',
             all(row.get('meaning') and row.get('missing')
                 for row in list(routing.NOTE_MEANINGS.values())
                 + list(routing.VALIDATOR_CODES.values())),
             refusal_codes=sum(1 for row in routing.NOTE_MEANINGS.values() if row['refusal']))

    # R4: the record must be readable in the text/JSONL form a consumer without torch
    # gets. json.dumps raises on a numpy scalar, so this is also the no-numpy-leak proof.
    text_form = json.dumps(fields, sort_keys=True)
    reloaded = json.loads(text_form)
    check.ok('the_record_is_json_safe_and_revalidates_after_a_round_trip',
             reloaded == fields and not record_problems(reloaded)
             and json.dumps(reloaded, sort_keys=True) == text_form,
             bytes=len(text_form), rows=len(reloaded['routing']))
    absent_text = json.dumps(absent, sort_keys=True)
    check.ok('the_absent_record_is_json_safe_too',
             json.loads(absent_text) == absent and not record_problems(json.loads(absent_text)),
             note=json.loads(absent_text)['routing_note']['code'])

    # --- old records ---------------------------------------------------------
    from jdewitt.spanfit import load_records

    legacy = tmp / 'legacy.jsonl'
    legacy_rows = [{'id': 'x1', 'label': 'bad', 'kind': 'refusal', 'prompt': 'p'},
                   {'id': 'x2', 'label': 'good', 'kind': 'harmless', 'prompt': 'q'}]
    legacy.write_text('\n'.join(json.dumps(row) for row in legacy_rows) + '\n')
    loaded = load_records(str(legacy))
    check.ok('old_records_load_unchanged',
             [meta['id'] for meta, _residual in loaded] == ['x1', 'x2']
             and all('routing' not in meta for meta, _ in loaded),
             rows=len(loaded))
    fresh = tmp / 'fresh.jsonl'
    routed_row = dict(legacy_rows[0])
    routed_row.update(routing.record_fields(fields))
    fresh.write_text(json.dumps(routed_row) + '\n')
    routed_loaded = load_records(str(fresh))
    check.ok('a_routing_row_keeps_every_key_it_had',
             routed_loaded[0][0]['id'] == 'x1'
             and routed_loaded[0][0]['label'] == 'bad'
             and routed_loaded[0][0]['routing_measured'] is True
             and all(key in routed_loaded[0][0] for key in routing.FIELDS),
             keys=len(routed_loaded[0][0]))

    # --- determinism --------------------------------------------------------
    def once():
        model = toy_model()
        sites, _n = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
        gate = model.blocks[0].gate
        hidden = planted_hidden(gate, (0, 7), positions=6)
        with routing.RoutingCapture(sites, position=0, span_end=6) as tap:
            model.forward(hidden)
        return json.dumps(tap.measurement(), sort_keys=True)

    first, second = once(), once()
    check.ok('same_input_gives_identical_bytes',
             hashlib.sha256(first.encode()).hexdigest() == hashlib.sha256(second.encode()).hexdigest(),
             bytes=len(first))
    return check


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--json', type=Path, default=None, help='also write the JSON document here')
    parser.add_argument('--no-self-check', dest='self_check', action='store_false',
                        help='skip the sub-invocation that proves stdout is one JSON document '
                             '(the child is given this flag; it exists so the check cannot fork '
                             'itself forever)')
    parser.add_argument('--human', action='store_true',
                        help='print one readable line per check as it runs, INSTEAD of keeping '
                             'stdout a single JSON document (the default)')
    args = parser.parse_args(argv)
    check = Check(human=args.human)
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), check, self_check=args.self_check)
    document = check.document(torch_checked=False,
                              torch_note='the .pt byte comparison needs torch and a checkpoint; '
                                         'no torch is installed here, so it is not claimed')
    text = json.dumps(document, indent=1, sort_keys=False)
    if not args.human:
        # stdout IS the document. --human is the readable mode and prints the lines
        # instead; --json still writes the document either way.
        print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + '\n', encoding='utf-8')
    return 0 if document['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
