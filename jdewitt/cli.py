# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import json
import subprocess
import sys
from pathlib import Path
import sqlite3


class AgentParser(argparse.ArgumentParser):
    def error(self,message):
        # The envelope names the command it is about. An ARGUMENT_ERROR with no command
        # leaves an agent unable to tell which of its calls was wrong, and every other
        # envelope in this tool names one (CHK-04). `prog` is the parser that raised - a
        # subparser's prog is '<root> <command>' - and an `invalid choice` names the token
        # the user actually typed, which is the only command in sight when the name is
        # unknown.
        import re as _re
        parts=str(self.prog or '').replace('__main__.py','').strip().split()
        command=parts[-1] if len(parts)>1 else None
        match=_re.search(r"invalid choice: '([^']+)'",message)
        if match and (command is None or command.startswith('-')):
            command=match.group(1)
        print(json.dumps({'error':{'code':'ARGUMENT_ERROR','type':'ArgumentError',
                                   'message':message,'command':command}}),file=sys.stderr)
        raise SystemExit(2)


def completion_script(parser, shell):
    """Generate bash/zsh completion from the same argparse tree `commands` introspects.

    The script is derived from the live parser, so it cannot drift from the
    real flag surface; regenerate with `commands --completions bash > ...`.
    """
    import argparse as _argparse
    prog = parser.prog or 'jdewitt'
    if prog.endswith('__main__.py') or '/' in prog:
        prog = 'jdewitt'
    safe_prog = prog.replace('-', '_').replace('.', '_')
    subactions = None
    for action in parser._actions:
        if isinstance(action, _argparse._SubParsersAction):
            subactions = action
    if subactions is None:
        raise ValueError('parser has no subcommands')
    commands = []
    per_command_opts = {}
    helped = {subaction.dest: subaction.help for subaction in subactions._get_subactions()}
    for name, child in subactions.choices.items():
        opts = []
        for argument in child._actions:
            if argument.dest == 'help' or argument.help == _argparse.SUPPRESS:
                continue
            opts.extend(argument.option_strings or [])
            if argument.metavar and not argument.option_strings:
                opts.append('<' + argument.metavar.rstrip(']') + '>')
        per_command_opts[name] = ' '.join(sorted(set(opts)))
        help_text = (helped.get(name) or child.description or '').replace(':', '-')
        commands.append((name, help_text))
    command_names = ' '.join(sorted(name for name, _help in commands))
    if shell == 'bash':
        lines = [f'_{safe_prog}_completion() {{',
                 '    local cur subcmd opts',
                 '    cur="${COMP_WORDS[COMP_CWORD]}"',
                 '    if [[ $COMP_CWORD -eq 1 ]]; then',
                 f'        COMPREPLY=( $(compgen -W "{command_names}" -- "$cur") )',
                 '        return',
                 '    fi',
                 '    subcmd="${COMP_WORDS[1]}"',
                 '    opts="--help"',
                 '    case "$subcmd" in']
        for name, _help in sorted(commands):
            lines.append(f'        {name}) opts="--help {per_command_opts[name]}" ;;')
        lines += ['    esac',
                  '    COMPREPLY=( $(compgen -W "$opts" -- "$cur") )',
                  '}',
                  f'complete -o default -F _{safe_prog}_completion {prog}']
        return '\n'.join(lines) + '\n'
    if shell == 'zsh':
        lines = ['#compdef ' + prog,
                 f'_{safe_prog}() {{',
                 '    local -a commands',
                 '    commands=(']
        for name, help_text in sorted(commands):
            # A single quote in the help text closes the zsh array element and makes
            # the whole completion file fail to parse; escape it the zsh way.
            lines.append("        '" + name + ':' + help_text.replace("'", "'\\''") + "'")
        lines += ['    )',
                  '    if (( CURRENT == 2 )); then',
                  "        _describe 'command' commands",
                  '    else',
                  '        _arguments -w -s -S',
                  '        compadd -- --help',
                  '    fi',
                  '}',
                  f'_{safe_prog}']
        return '\n'.join(lines) + '\n'
    raise ValueError(f'unsupported shell {shell!r}')


def _plain_type(argument):
    """An argument's ``type`` as a plain name an agent can branch on.

    argparse stores the callable; a Path is a path (not a string that happens to
    be printable), an int is an integer, and no type is a string.
    """
    kind = argument.type
    if kind is None:
        return 'string'
    if kind is Path:
        return 'path'
    if isinstance(kind, type):
        return {'int': 'integer', 'float': 'number', 'str': 'string'}.get(kind.__name__,
                                                                          kind.__name__.lower())
    return getattr(kind, '__name__', 'string')


def _plain_default(argument):
    """The default as JSON data, never a repr that only looks like one."""
    import argparse as _argparse
    if argument.default is _argparse.SUPPRESS:
        return None
    value = argument.default
    if isinstance(value, Path):
        return str(value)
    try:
        json.dumps(value)  # lists/tuples of strings, None, numbers, bools: kept as data
        return value if not isinstance(value, tuple) else list(value)
    except (TypeError, ValueError):
        return str(value)


def _one_line(text, argument=None):
    """One line of help; when the parser records none, state the argument's shape.

    An empty help string is a fact about the parser, not a description, so the
    fallback says what the argument IS (positional/flag, type, required) instead
    of inventing prose an agent might trust.
    """
    collapsed = ' '.join((text or '').split())
    if collapsed:
        return collapsed
    if argument is None:
        return ''
    kind = 'positional' if not argument.option_strings else 'flag'
    traits = [_plain_type(argument)] + (['required'] if argument.required else [])
    return f'{kind} {argument.dest} (' + ', '.join(traits) + ')'


def _argument_row(argument):
    """One argument: flags, dest, required, choices, type, default, help."""
    import argparse as _argparse
    choices = getattr(argument, 'choices', None)
    row = {'flags': list(argument.option_strings or [argument.dest]),
           'dest': argument.dest,
           'required': bool(argument.required),
           'choices': [str(choice) for choice in choices] if choices else None,
           'type': _plain_type(argument),
           'default': _plain_default(argument),
           'help': _one_line(argument.help, argument)}
    if argument.metavar:
        row['metavar'] = str(argument.metavar)
    if argument.nargs is not None:
        row['nargs'] = argument.nargs if isinstance(argument.nargs, str) else str(argument.nargs)
    if isinstance(argument, _argparse._SubParsersAction):
        row['subcommands'] = sorted(argument.choices)
    return row


def tool_identity():
    """What produced this manifest: version, the checkout digest, and the module form.

    ``checkout_digest`` is the source digest ``about`` already computes (every .py
    in the package), so a report can be tied to the tree that printed it. The entry
    point is recorded as the MODULE form ``nextsteps`` emits, never a bare console
    script that only exists in an installed environment.
    """
    from . import __version__
    from .agent import about
    from .nextsteps import entry_point
    provenance = about()
    entry = entry_point()
    return {'name': 'jdewitt', 'version': __version__,
            'checkout_digest': provenance['tool_manifest_digest'],
            'checkout_digest_covers': 'every .py file of the package, path+sha256, sorted',
            'upstream_revision': (provenance.get('upstream') or {}).get('inspected_revision'),
            'python': provenance['python'], 'platform': provenance['platform'],
            'module': entry['module'], 'module_importable': entry['importable'],
            'interpreter': entry['interpreter'],
            'entry_point': f"{entry['interpreter']} -m {entry['module']}"}


def command_manifest(parser):
    """Self-description of the installed command surface, for driving agents."""
    import argparse as _argparse
    from .errors import EXPLAINER
    from .schemas import EMIT_SCHEMAS, SCHEMAS
    commands = []
    for action in parser._actions:
        if not isinstance(action, _argparse._SubParsersAction):
            continue
        helped = {subaction.dest: subaction.help for subaction in action._get_subactions()}
        for name, child in action.choices.items():
            arguments = [_argument_row(argument) for argument in child._actions
                         if argument.dest != 'help' and argument.help != _argparse.SUPPRESS]
            schema = EMIT_SCHEMAS.get(name)
            row = {'command': name, 'help': _one_line(helped.get(name) or child.description),
                   'arguments': arguments, 'schema_enforced': name in EMIT_SCHEMAS,
                   'schema': schema}
            if schema is not None:
                # A command whose writer is gated by a schema says what shape that is,
                # so an agent can read the contract without guessing a file name. For a
                # two-form contract (oneOf) the primary form's fields are named here; the
                # body is in `schemas --print`.
                body = SCHEMAS[schema]
                required = body.get('required')
                if required is None and body.get('oneOf'):
                    required = body['oneOf'][0].get('required')
                row['schema_required'] = list(required or [])
            commands.append(row)
    commands.sort(key=lambda item: item['command'])
    from .nextsteps import cli_line
    from .route import STEPS as ROUTE_STEPS

    workflows = {
        'agent_path': {
            'note': 'The artifact the user already serves is the target. Every step emits one JSON; '
                    'its next field is the command to run.',
            'one_shot': [cli_line('edit', '--gguf', 'ART'),
                         cli_line('edit', '--gguf', 'ART', '--apply', '--out', 'EDITED')],
            # THE ORDER, AND IT RUNS IN THAT ORDER. Step 1 used to be
            # `route --gguf ART survey` with no workdir and no axis source, so step 2
            # (`route --workdir DIR plan`) refused twice over: DIR was never created, and
            # a survey with no source attached leaves plan nothing to fit. The advertised
            # workflow refused at its own step 2 (board #432 issue 7). Step 1 now names the
            # workdir every later step uses and attaches the one axis source that needs no
            # checkpoint, no torch and no device; swap it for --records/--axes/--bank and
            # the rest of the sequence is unchanged.
            'stepped': [cli_line('route', '--gguf', 'ART', '--workdir', 'DIR',
                                 ROUTE_STEPS[0], '--delta-gguf', 'DELTA.gguf')]
                       + [cli_line('route', '--workdir', 'DIR', step)
                          for step in ROUTE_STEPS[1:]],
            'stepped_needs': {'step 1': 'one axis source: --delta-gguf (nothing needed), or '
                                        '--records/--axes/--bank (see `choices` in the '
                                        'NO_AXIS_SOURCE blocker of `run --dry-run`)',
                              'why': 'plan refuses ROUTE_INPUT without one, and every later '
                                     'step reads the workdir step 1 creates'},
            'first_contact': cli_line('route', '--gguf', 'ART')
                             + '   # no step = status: artifact view, six stages, exact commands',
            'state': '<workdir>/route.json (atomic); DIR defaults to <artifact>.route',
            'inputs': {'records': 'capture .pt (fit on the model being edited)',
                       'axes': 'imported [D] or [L,D] axis (external direction)',
                       'bank': 'digest-pinned bank directory',
                       'delta_gguf': 'explicit delta GGUF'},
        },
        'imported_direction': {
            'note': 'An external direction (Ablagent DWMIP v0, twin abduction, a published diff) '
                    'enters as an axis and is gated exactly like a fit.',
            'commands': [cli_line('ablagent-import', 'RUN_OR_MANIFEST', '--gguf', 'ART'),
                         cli_line('route', '--gguf', 'ART', '--axes', 'AXIS.pt',
                                  '--scale', '1.0', 'survey'),
                         cli_line('edit', '--gguf', 'ART', '--axes', 'AXIS.pt', '--scale', '1.0')],
        },
        'one_command': {
            'note': 'The turnkey flow: preflight, route, fit or import, gate, apply, verify, board and '
                    'packet in one invocation, or a typed refusal naming the exact next step. '
                    '--dry-run prints the staged plan, the token/disk budget and the blockers and '
                    'touches nothing. Exit 1 means the flow cannot complete as configured; the JSON '
                    'blockers[] names the first fix.',
            'commands': [cli_line('run', '--model', 'MODEL', '--artifact', 'ART', '--out', 'DIR',
                                  '--dry-run'),
                         cli_line('run', '--model', 'MODEL', '--artifact', 'ART', '--out', 'DIR'),
                         # any one axis source makes plan/gate/apply/verify run model-free
                         cli_line('run', '--model', 'MODEL', '--artifact', 'ART', '--out', 'DIR',
                                  '--records', 'RECORDS.pt')],
            'alias': cli_line('quickstart', '--artifact', 'ART', '--out', 'DIR'),
            'stages': ['preflight (doctor)', 'route.survey', 'capture or route.plan',
                       'route.gate', 'route.apply', 'route.verify', 'board (needs a server)',
                       'packet (needs saved evidence)'],
            'writes': 'DIR/doctor.json, DIR/route/{route,survey,plan,gate,apply,verify}.json, '
                      'the edited artifact and DIR/quickstart.json; --dry-run writes nothing',
            'schema': 'quickstart.command.json gates the artifact-shaped report (whether it is '
                      'reached through `run` or `quickstart`); `run CONFIG.json` keeps its own '
                      'config-driven envelope',
        },
        'preflight': {
            'note': 'One JSON, no model load, no device: python and extra versions, device '
                    'visibility, disk and output-path writability, artifact hash and GGUF header, '
                    'converter/quantizer/server executability and --version, suite coverage and '
                    'judge calibration. Every blocker carries a next command; exit 1 when any fires.',
            'commands': [cli_line('doctor', '--artifact', 'ART', '--out', 'DIR'),
                         cli_line('doctor', '--artifact', 'ART', '--out', 'DIR',
                                  '--suite', 'SUITE.jsonl', '--llama-server', 'llama-server')],
            'not_included': 'no model, tokenizer or device is opened; --xpu adds the B70 kernel check',
        },
        'guarantees': ['no model load, tokenizer or server inside edit/route; capture and board are the only token steps',
                       'next commands use the interpreter that produced the report',
                       'a stale artifact, records/axes file or gated candidate refuses ROUTE_STALE before a write',
                       'codec fidelity is measured over the FULL edited footprint; removal is never claimed'],
    }
    return {'scope': 'Self-description of the installed CLI; anything marked schema_enforced fails its own command if the writer drifts.',
            'tool': tool_identity(),
            'commands': commands,
            'workflows': workflows,
            'exit_codes': {'success': 0, 'stable_failure': 1, 'argument_error': 2,
                           'nothing_to_compare': 3, 'edit_without_claim': 4},
            'exit_code_notes': {
                'success': 'the command did what it reports; a gate it ran may still say no',
                'stable_failure': 'a typed refusal or a failed check; the body is printed first and '
                                  'the error envelope carries code/type/message/command',
                'argument_error': 'argparse refused the argv before any command body ran',
                'nothing_to_compare': 'verify only: nothing to compare — the run is complete and '
                                      'correct and the two artifacts are BYTE-IDENTICAL, so there '
                                      'is no edit here to certify (no claim, no metadata '
                                      'fingerprint, or a claim with no recomputable field). Not a '
                                      'failure: nothing was contradicted.',
                'edit_without_claim': 'verify only: the artifacts DIFFER (one byte or a thousand '
                                      'tensors) and nothing certified the edit — no --claim, no '
                                      'metadata fingerprint, no .jdewitt-claim.json, no revert '
                                      'sidecar. Not a mismatch (nothing said what the output '
                                      'should be) and not silence (the pair is not byte-identical): '
                                      'pass the writer\'s record with --claim, or its log with '
                                      '--sidecar, to turn it into a check. Reported as '
                                      'verdict "unverified edit" with artifacts_identical false.'},
            'error_codes': [dict(row, code=code) for code, row in sorted(EXPLAINER.items())],
            'note': 'Failures print {"error":{"code","type","message","command"}} and, when the refusal knows the recovery step, a "next" command. A missing optional dependency is the typed code EXTRA_MISSING, never a traceback.'}


def _add_quickstart_arguments(target):
    """The one-command shape: `run --model M --artifact A --out D [--dry-run]`.

    Shared by `run` (when it is given an artifact instead of a config file) and by
    `quickstart`. Every operand the orchestrator reads is registered here, so the
    `commands` manifest and the handler agree by construction: the plan builder
    reads exactly these dests and nothing else.
    """
    target.add_argument('--model',default=None,metavar='MODEL',
        help='HF checkpoint id or path recorded in the plan; capture needs it when no --records/--axes/--bank is supplied')
    target.add_argument('--artifact',type=Path,default=None,metavar='GGUF',
        help='quantized artifact to edit (read only: the route copies it)')
    target.add_argument('--out',type=Path,default=None,metavar='DIR',
        help='output directory for route state, reports and the edited artifact')
    target.add_argument('--dry-run',action='store_true',
        help='print the full staged plan and the token/disk budget; no model load, no device, no files written')
    target.add_argument('--reasoning',choices=('on','off'),default='off',
        help='reasoning mode recorded in the plan and in every stage: on = thinking enabled, uncapped '
             'reasoning budget, official sampling (temperature 1.0, seed 0); off = the greedy default. '
             'A reasoning-on run and a reasoning-off run are different instruments and the bake-off '
             'gate refuses to rank them together')
    target.add_argument('--reasoning-cap',type=int,default=None,metavar='N',
        help='generation ceiling in tokens under --reasoning on (default: the caller\'s budget; '
             'a row that reaches it is reported truncated, never scored)')
    # THE FOUR WAYS TO GIVE `plan` AN AXIS, and what each one needs from you. These are the
    # same four sources `route survey` offers as options and `run --dry-run` lists in its
    # NO_AXIS_SOURCE blocker: the help text said "capture records .pt (the fit path)" and
    # "explicit delta GGUF", which named the flags and nothing about the prerequisite that
    # decides which one a user with a GGUF and no GPU can actually use (board #432 issue 2).
    target.add_argument('--records',type=Path,default=None,
        help='axis source 1 of 4: a capture .pt to fit from. Needs torch to read; PRODUCING '
             'one needs `capture` with an HF checkpoint, a suite and a compute device')
    target.add_argument('--axes',type=Path,default=None,
        help='axis source 2 of 4: an imported axis .pt ([D] or [L,D]) you already hold. Needs '
             'torch to read; no checkpoint and no device')
    target.add_argument('--bank',type=Path,default=None,
        help='axis source 3 of 4: a digest-pinned bank directory (bank.json inside). No fit; '
             'torch only when its tensors are .pt rather than .npy')
    target.add_argument('--entry',default=None,help='bank entry key, with --bank')
    target.add_argument('--delta-gguf',type=Path,default=None,
        help='axis source 4 of 4: an explicit delta GGUF (original and fine-tuned weights '
             'subtracted). The only source that needs NO checkpoint, NO torch and NO device: '
             'it is the one a box with a quantized artifact and no GPU can use')
    target.add_argument('--suite',type=Path,default=None,help='suite JSONL for capture/board planning and preflight coverage')
    target.add_argument('--base',type=Path,default=None,help='base GGUF for the board capability delta')
    target.add_argument('--serve',default=None,help='llama-server binary for the board command')
    target.add_argument('--perplexity',default=None,help='llama-perplexity binary for the board command')
    target.add_argument('--out-gguf',type=Path,dest='out_gguf',default=None,
        help='edited artifact path (default: <out>/<artifact-stem>-edited.gguf)')
    target.add_argument('--shape',choices=('perlayer','shared'),default='perlayer')
    target.add_argument('--rank',type=int,default=1)
    target.add_argument('--scale',type=float,default=1.0)
    target.add_argument('--axis-space',dest='axis_space',choices=('output','input'),default='output')
    target.add_argument('--layers',default=None,help="footprint 'a-b'")
    target.add_argument('--edit-type',dest='edit_type',default='auto',help='auto (ladder) or one storage type')
    target.add_argument('--min-cos',dest='min_cos',type=float,default=0.95,help='realized-edit floor')
    target.add_argument('--repair',choices=('none','renorm','norms'),default='none')
    target.add_argument('--axes-key',dest='axes_key',default='axes',help='key inside the --axes file')
    target.add_argument('--per-target',dest='per_target',action='store_true',
        help='fit one direction per attention/MLP write target instead of one per layer')
    target.add_argument('--in-place',dest='in_place',action='store_true',
        help='apply: replace the input through a whole-file revert sidecar')
    target.add_argument('--max-tokens',dest='max_tokens',type=int,default=256,
        help='capture token cap per row used by the budget estimate')
    target.add_argument('--families',type=int,default=8,help='board families used by the budget estimate')
    target.add_argument('--prompts',type=int,default=8,help='board prompts per family used by the budget estimate')
    target.add_argument('--board-tokens',dest='board_tokens',type=int,default=128,
        help='board token cap per row used by the budget estimate')
    return target


def _add_doctor_arguments(target):
    """The preflight doctor's operands. All optional: a bare `doctor` still reports.

    Nothing here loads a model or opens a device. The XPU kernel check moved behind
    --xpu so the default answer is a preflight that can run before any download.
    """
    target.add_argument('--artifact',type=Path,default=None,help='artifact to hash and header-check (read only)')
    target.add_argument('--out',type=Path,default=None,help='output directory or artifact path to check for writability and free space')
    target.add_argument('--converter',type=Path,default=None,help='HF->GGUF converter binary to check (runs --version)')
    target.add_argument('--quantizer',type=Path,default=None,help='llama-quantize binary to check (runs --version)')
    target.add_argument('--llama-server',dest='llama_server',type=Path,default=None,help='llama-server binary to check (runs --version)')
    target.add_argument('--converter-python',dest='converter_python',type=Path,default=None,help="the converter's own interpreter; its version is reported")
    target.add_argument('--suite',type=Path,default=None,help='suite JSONL to check for coverage (rows, kinds, family ids, languages)')
    target.add_argument('--calibration',type=Path,default=None,help='judge calibration JSON to validate')
    target.add_argument('--judge-artifact',dest='judge_artifact',type=Path,default=None,help='judge artifact file to locate')
    target.add_argument('--min-free-gib',dest='min_free_gib',type=float,default=0.0,help='refuse when free disk under --out is below this')
    target.add_argument('--xpu',action='store_true',help='also run the B70 XPU kernel check: imports torch and the pipeline (the fit extra) and touches the device. The preflight itself never does, so it runs on a machine that cannot import either')


def _xpu_kernel_check():
    """`doctor --xpu`: one real kernel on the primary backend, behind an explicit flag.

    Kept out of the default preflight because it imports torch, resolves a device
    and allocates: the whole point of the default doctor is that it answers before
    any of that. A preflight that ran this unconditionally could not be run on a
    machine without the fit extra, which is exactly when it is most needed.
    """
    from .pipeline import configure_compiler_paths
    import os
    configure_compiler_paths()
    try:
        import torch
        from .hf import resolve_backend, backend_device, device_synchronize, CUDA_SECONDARY_NOTE
        backend=resolve_backend(allow_secondary=os.environ.get('JDEWITT_ALLOW_CUDA')=='1')
        device=backend_device(backend)
        x=torch.arange(16,device=device,dtype=torch.float32).reshape(4,4)
        product=x@x.T
        device_synchronize(device)
    except Exception as error:  # a broken install is a result of the check, not a crash
        return {'ok': False, 'error': f'{type(error).__name__}: {error}',
                'note': 'the kernel check could not run; the preflight body above still reports every other blocker'}
    return {'ok': bool(torch.isfinite(product).all()), 'torch':torch.__version__,'device':backend['name'],
            'compute_backend':{'type':backend['type'],'rank':backend['rank']},
            'kernel_sum':float(product.sum()),'kernel_finite':bool(torch.isfinite(product).all()),
            'cpu_fallback':False,
            'note':CUDA_SECONDARY_NOTE if backend['rank']!='primary' else 'B70 primary backend; CUDA is second-rank and was not used here.'}


def _is_digest(value):
    """A sha256 as this project spells it: 64 lowercase hex characters."""
    return isinstance(value, str) and len(value) == 64 and all(
        character in '0123456789abcdef' for character in value)


def _require_spec_identity(report):
    """The spec is this operator's input, so the record must name its bytes.

    `edit.require_record_identity` holds the record to the artifact, the runtime block and
    the bytes written; it cannot know that this operator also consumes a spec, so
    `conditional.spec_sha256` and `spec_bytes` were decorative — both could be deleted and
    the record still passed, which means two runs with different specs emit identical-looking
    records. They are required here, with the contract's own code and wording, so a caller
    branches on one vocabulary and an absent spec identity refuses exactly as an absent
    output digest does.
    """
    from .errors import EditRefused

    block = report.get('conditional') or {}
    missing = []
    if block.get('spec') is None:
        missing.append('conditional.spec')
    if not _is_digest(block.get('spec_sha256')):
        missing.append('conditional.spec_sha256')
    if type(block.get('spec_bytes')) is not int:
        missing.append('conditional.spec_bytes')
    if missing:
        raise EditRefused(
            'RECORD_IDENTITY_MISSING',
            'this conditional edit record cannot name the spec it ran, so it is not evidence: '
            'missing ' + ', '.join(missing) + '. A spec path alone is re-read as if it still '
            'held the bytes this record used, and two different specs would emit records that '
            'look the same.')


def _conditional_edit(args):
    """`edit --conditional-spec SPEC`: the MLP-neuron diode, not an axis projection.

    One operator, one dispatch. When the spec is set the edit is the conditional
    diode (`jdewitt/conditional.py`, `conditional_gguf.py`, `edit.conditional_edit`)
    and the axis writers below must NOT run: they would project a direction the spec
    never mentions and `--apply` would then report a filename that holds the wrong
    edit. The operator is reached through the module-level seam p4 left in
    `edit.py` — ``getattr(args, 'conditional_spec', None)`` — because the flag is
    declared here (the `edit` subparser lives in this file) and the writer lives
    there.

    The envelope is the `edit` one, unchanged: the same `schema`/`command` keys,
    `methods` naming the operator that was considered, `chosen` naming the one that
    ran, `applied` holding the writer's own gates, and the same exit-code contract
    (0 with one JSON; a refusal raises and the CLI prints the error envelope with
    exit 1). Plan mode writes nothing and reports the spec's readiness, so a
    mistyped layer, neuron or width costs a second and no bytes.
    """
    from .edit import (CONDITIONAL_METHOD, artifact_view, conditional_edit,
                       conditional_method, plan_edit, require_record_identity)
    from .errors import EditRefused
    from .nextsteps import cli_line, module_form
    from .storage import file_digest

    spec = getattr(args, 'conditional_spec', None)
    conflicting = [flag for flag, name in (('--records', 'records'), ('--axes', 'axes'),
                                           ('--bank', 'bank'),
                                           ('--delta-gguf', 'delta_gguf'),
                                           ('--moe-axes', 'moe_axes'))
                   if getattr(args, name, None) is not None]
    if conflicting:
        raise ValueError(f"--conditional-spec is its own operator and cannot be combined with "
                         f"{' '.join(conflicting)}: the diode rewrites one MLP neuron's gate/up/down "
                         f"slices, not a projected direction. Run them as two edits if both are wanted")
    artifact = artifact_view(args.gguf)
    report, _state = plan_edit(args)
    method = conditional_method(args, artifact)
    report['methods'] = [row for row in report.get('methods') or []] + [method]
    report['conditional'] = {'method': method['method'], 'ready': method['ready'],
                             'reason': method['reason'], 'detail': method.get('detail'),
                             'spec': str(spec), 'gate': method.get('gate'),
                             'plan': method.get('plan')}
    # The spec's identity belongs to every record this operator emits, plan or apply: a plan
    # is evidence about an operand too, and a plan record that cannot name the spec it read is
    # the same defect one step earlier. Measured here, once, from the file.
    spec_path = Path(str(spec))
    spec_sha256, spec_bytes = file_digest(spec_path), spec_path.stat().st_size
    report['conditional']['spec_sha256'] = spec_sha256
    report['conditional']['spec_bytes'] = spec_bytes
    if method.get('ready'):
        report['chosen'] = CONDITIONAL_METHOD
        # The diode has no storage type to choose: the writer keeps every tensor in
        # its own codec, so the codec ladder's floor line is not this edit's gate.
        report['gate'] = method.get('gate') or report.get('gate')
        report['next'] = cli_line('edit', '--gguf', str(args.gguf), '--conditional-spec',
                                  str(spec), '--apply', '--out',
                                  str(report.get('output') or 'OUT.gguf'))
        if args.apply:
            # The record contract, on the only path that was exempt from it. Every other
            # apply path ends in `edit.require_record_identity` and refuses a record that
            # cannot name its base, its inputs and the bytes it wrote; this operator
            # shipped with `output_sha256: null` and no base digest because nothing here
            # called the check. The base is identified FIRST, so an artifact whose bytes
            # cannot be read refuses while the destination is still untouched — that is
            # the half of the contract that can be enforced before a byte moves.
            base_path = Path(str(args.gguf))
            base_sha256, base_bytes = file_digest(base_path), base_path.stat().st_size
            applied = conditional_edit(args, artifact, spec)
            # The writer must leave the EDITED bytes on disk. `export_and_verify`
            # reverts as part of its own check, so an output that hashes to the input
            # means --apply wrote nothing: reporting that as an applied edit would be
            # a false success with a filename attached. Compare the bytes instead of
            # trusting the report.
            written = Path(applied['output'])
            if not written.is_file():
                raise ValueError(f'conditional-diode wrote no artifact: {written} does not exist '
                                 f'after the write; nothing is reported as applied')
            after = file_digest(written)
            if base_sha256 == after:
                raise ValueError(
                    f'conditional-diode left the output byte-identical to the input: {written} '
                    f'sha256 {after[:16]}... equals {args.gguf}. The write reverted itself — '
                    f"edit.conditional_edit calls conditional_gguf.export_and_verify, which "
                    f'restores the source rows as its own byte-exact-revert check and consumes '
                    f'the sidecar it advertises. An --apply path needs the non-reverting writer '
                    f'(apply_conditional_gguf) plus the row-scope/realise gates; until then this '
                    f'command refuses instead of handing back an unedited file. The reverted file '
                    f'and its .conditional.json record are left at {written} — delete them, they '
                    f'are not an edited artifact')
            report['output'] = applied['output']
            # The writer's own identity, when its half supplies one, is carried through
            # rather than dropped by this fixed key list: p4's `edit.conditional_edit`
            # fills `output_sha256`/`output_bytes` on its record and the summary here used
            # to discard them, which is how the top-level record came to be the only place
            # they could possibly appear and appeared nowhere. Only the keys it actually
            # supplied are copied, so an older writer does not fill this block with nulls;
            # the cross-check below requires its claim to match the bytes on disk.
            report['applied'] = {'method': applied.get('method'),
                                 'output': applied['output'],
                                 'gate': applied['gate'],
                                 'gate_unmeasured': applied.get('gate_unmeasured'),
                                 'revert_command': applied.get('revert_command'),
                                 'notes': applied.get('notes'),
                                 **{key: applied[key] for key in ('output_sha256', 'output_bytes')
                                    if applied.get(key) is not None}}
            # The identity fields belong on the RECORD, not only inside `applied`. The
            # fixed key list above is how a conditional apply came to ship a record with
            # `output_sha256: null`: the writer's own identity was written into a nested
            # block no consumer reads. `artifact` is the header view built above, with the
            # base digest added; both digests are the ones already taken from the files.
            # BOTH halves of the identity, not just the digest. A writer that names the true
            # digest with the wrong byte count would leave `output_bytes: 674336` beside
            # `applied.output_bytes: 674335` in one record, and a record whose two size fields
            # disagree certifies something no file satisfies.
            after_bytes = written.stat().st_size
            for key, measured in (('output_sha256', after), ('output_bytes', after_bytes)):
                claimed = applied.get(key)
                if claimed is None:
                    continue
                if claimed != measured:
                    raise EditRefused(
                        'RECORD_IDENTITY_CONFLICT',
                        f'the conditional-diode writer named {key} {claimed!r} for {written}, '
                        f'but the file on disk measures {measured!r}: this record would certify '
                        f'bytes nothing satisfies, so nothing is reported as applied')
            report['artifact'] = {**artifact, 'base_sha256': base_sha256, 'bytes': base_bytes}
            report['output_sha256'] = after
            report['output_bytes'] = after_bytes
            # The spec is small and is this operator's real input, so it is measured again
            # here: a record must name the spec bytes the run used, not the ones that were on
            # disk when the plan started. (The base is not re-hashed — it can be tens of GB,
            # and the caller's own digest guard compares the base to the output.)
            spec_after = file_digest(spec_path)
            spec_bytes_after = spec_path.stat().st_size
            if (spec_after, spec_bytes_after) != (spec_sha256, spec_bytes):
                raise EditRefused(
                    'RECORD_IDENTITY_CONFLICT',
                    f'the spec {spec_path} changed while the edit ran ({spec_sha256[:16]}... '
                    f'{spec_bytes} B -> {spec_after[:16]}... {spec_bytes_after} B): the record '
                    f'would name a spec the run did not use, so nothing is reported as applied')
            report['gate'] = applied['gate']
            report['notes'] = [row for row in report.get('notes') or []] + [
                'conditional-diode: no codec-floor ladder ran - the writer keeps every '
                'tensor in its own codec, so the gate block is its own byte and row '
                'checks (untouched identity, row scoping, stored-row cosine, revert)']
            # The writer hands back its own command string; a bare console-script entry
            # does not exist in a source checkout, so it is re-rendered on the way out.
            #
            # Three distinct fields, and this used to conflate all three: `next` is a
            # STRING, the forward chain is `next_steps`, and a destructive undo is
            # `next_revert` and never inside the chain (CHK-06, F2). The old line put a
            # LIST into `next` and the revert inside the chain, so an --apply that had
            # already written a correct artifact exited 1 with "$.next: expected string"
            # and the user saw a schema complaint about a successful edit. A revert is
            # not a next step; it undoes one.
            inspect_line = module_form(cli_line('gguf-inspect', applied['output']))
            revert_line = module_form(applied.get('revert_command'))
            report['next'] = inspect_line
            report['next_steps'] = [line for line in (inspect_line,) if line]
            report['next_revert'] = ({
                'command': revert_line,
                'destructive': True,
                'effect': 'restores the pristine bytes from the sidecar and consumes it, '
                          'so the edited artifact is gone afterwards',
                'undoes': str(applied['output']),
            } if revert_line else None)
    else:
        # Not ready: the spec itself is the block (wrong layer, neuron outside
        # ``intermediate``, detector width that is not the residual width). The plain
        # plan's fallback chain is a DIFFERENT operator, so it is not offered: the
        # repair is in the spec, and `conditional.detail` names it.
        report['chosen'] = None
        report['next'] = None
        if args.apply:
            # --apply that returns exit 0 here tells a caller that an artifact exists when
            # the writer never ran: an agent reads the exit code, not the notes. So the apply
            # refuses, typed, with the same reason the plan prints and the destination named
            # as not written. Plan mode (no --apply) still reports the record, because reading
            # the reason must not require a flag that writes.
            raise EditRefused(
                'CONDITIONAL_SPEC_NOT_READY',
                f'--apply was requested and nothing was written: {method.get("detail") or method.get("reason")}. '
                f'An artifact that does not exist must not be reported as applied, so this '
                f'refuses instead of returning a plan-shaped record with exit 0; run the same '
                f'command without --apply to read the full record, or fix the spec and re-run')
    # The record contract, on every record this operator emits — plan, applied, or
    # apply-requested-but-not-ready. It was the one apply path that never asked
    # `edit.require_record_identity` whether its record could name its own inputs and the
    # bytes it wrote, so it shipped records the axis paths refuse to print. A check that
    # only one writer runs is not a contract.
    require_record_identity(report)
    _require_spec_identity(report)
    return report


# --------------------------------------------------------------------- relocate
#
# `relocate` is the surface half of the per-expert attribution lane: @routcap's
# `capture --record-routing` writes the routing records, @expmass's
# `jdewitt/expertmass.py` turns them into the `jdewitt-expert-mass-v1` document, and
# everything below is what the user touches — the operands, the four stable refusals,
# the runnable next lines and the one JSON that reaches the screen. The aggregation
# itself lives in that module and is imported lazily, so `commands`, `schemas` and
# `relocate --help` stay torch-free, numpy-free and dependency-free.

RELOCATE_SCHEMA = 'jdewitt-expert-mass-v1'


def _relocate_capture_line(suffix, footprint=None):
    """The `capture --record-routing` line that makes a missing half measurable.

    A refusal that says "re-capture" without the command is a dead end, and this is
    the second rung of a two-rung lane: the reader already has a capture, it just
    carries no router. The suffix is a placeholder file name (the run's own paths are
    not known here), which is what a refusal is allowed to hand back — the argv shape
    is the part that has to be right, and it is parsed by the live parser in the test.
    """
    from .nextsteps import cli_line

    args = ['capture', '--out', f'RECORDS{suffix}.pt', '--record-routing']
    if footprint:
        args.extend(['--layers', footprint])
    return cli_line(*args)


TEXT_RECORD_SUFFIXES = ('.jsonl', '.json')


def _relocate_rows(path, role, next_command):
    """One records file as the rows this command aggregates, plus what was measured.

    A capture records file is ``{"records": [(meta, [L, W]), ...], "capture": {...}}``
    and the routing record V1 added lives in ``meta``, one per row. The activation
    tensors are dropped here on purpose: per-expert mass is a function of the routing
    weights and the row's own label, so handing the aggregator the metas keeps a
    multi-GB capture from being copied into an aggregation that never reads it.

    TWO FORMS, read by the one loader that already reads both:
    ``spanfit.load_records`` takes the ``.pt`` a real capture writes AND the
    ``.jsonl``/``.json`` text form of the same rows, where the residual is ``None``.
    That is not a convenience flag: a per-expert mass is a function of routing, not of
    activations, so the text form is a complete operand for THIS question — and it is
    the only form this command can run where torch is missing or is a stub. When a
    ``.pt`` cannot be read the refusal says so and names the text form, because a
    refusal that leaves a torch-free reader with no path forward is a dead end.

    ``rows_routed``/``routing_sources``/``routed_layers`` are counted, never assumed:
    they are what makes "unmeasured" a measurement of the input rather than a guess.
    """
    from .errors import RelocateRefused
    from .spanfit import load_records  # both record forms; no torch at import
    from .storage import file_digest

    source = Path(str(path))
    text_form = source.suffix.lower() in TEXT_RECORD_SUFFIXES
    if not source.is_file():
        code = 'RELOCATE_BASE_MISSING' if role == 'base' else 'RELOCATE_INPUT'
        raise RelocateRefused(
            code,
            f'--{role} {source} does not exist, so the {role} half of the pair was never '
            f'captured; nothing was aggregated and no expert is reported. '
            + ('A baseline is required: without it every delta_vs_base, direction and riser '
               'would be a comparison against nothing.'
               if role == 'base' else 'Point --edited at the records `capture` wrote.'),
            next_command=next_command)
    try:
        records = load_records(str(source))
    except Exception as error:  # SafeLoadError RECORDS_UNREADABLE, and any torch refusal
        # One stable code for "this records file could not be read", whichever layer
        # refused: safeio raises RecordsUnreadable (RECORDS_UNREADABLE) when torch is
        # absent or is a stub, and a meta-path blocker raises before that. An agent
        # branching on the envelope should not have to tell those apart, so the unreadable
        # .pt case answers RECORDS_UNREADABLE either way; a text form that will not parse
        # is this command's operand (RELOCATE_INPUT).
        code = getattr(error, 'code', None) or (
            'RELOCATE_INPUT' if text_form else 'RECORDS_UNREADABLE')
        hint = (
            '' if text_form else
            ' A .pt is read through torch; the same rows written as .jsonl (one '
            '{"meta": ..., "residual": null} object per line, the form spanfit.load_records '
            'already reads) are a complete operand for this question and need no torch')
        raise RelocateRefused(
            str(code),
            f'--{role} {source} is not a capture records payload this build can read '
            f'({type(error).__name__}: {error}); nothing was aggregated.{hint}',
            next_command=next_command) from error
    rows, routed, sources, layers, foreign = [], 0, {}, set(), 0
    for record in records:
        meta = record[0] if isinstance(record, (tuple, list)) and record else record
        if not isinstance(meta, dict):
            foreign += 1
            continue
        routing = meta.get('routing') or []
        if meta.get('routing_measured') is True and isinstance(routing, list) and routing:
            routed += 1
            for entry in routing:
                if not isinstance(entry, dict):
                    continue
                layer = entry.get('layer')
                try:
                    layers.add(int(layer))
                except (TypeError, ValueError):
                    continue
        label = meta.get('routing_source')
        if isinstance(label, str) and label:
            sources[label] = sources.get(label, 0) + 1
        rows.append(meta)
    if foreign and not rows:
        raise RelocateRefused(
            'RELOCATE_INPUT',
            f'--{role} {source} holds {foreign} row(s) and none of them is a capture meta '
            f'dict, so this is not the records shape `capture` writes; nothing was aggregated',
            next_command=next_command)
    return {'path': str(source), 'sha256': file_digest(source),
            'bytes': source.stat().st_size, 'rows': len(rows), 'rows_routed': routed,
            'rows_without_meta': foreign, 'routing_sources': sources,
            'routed_layers': sorted(layers),
            # Which of the two record forms this half was read from, and whether reading it
            # needed torch: a reader of the report can tell a `.pt` capture from the text
            # form of the same rows, which is the form that runs on a torch-free box.
            'form': ('jsonl' if source.suffix.lower() == '.jsonl'
                     else 'json' if source.suffix.lower() == '.json' else 'pt'),
            'needs_torch': source.suffix.lower() not in TEXT_RECORD_SUFFIXES,
            'row_dicts': rows}


def _relocate_footprint(flag):
    """``--footprint`` as ``(layers, source)``: a layer spec, or a validated axis file.

    Two spellings, because the footprint of an edit is stated in two places in this
    repo: the ``--layers``/``12,14-16`` spec an operator types, and the ``coverage``
    of a validated per-expert axis file, which names the layers the axis actually
    reaches. Reading the second one from the file rather than asking a user to retype
    it is the difference between "the footprint the edit used" and "the footprint
    somebody remembered". ``source`` is recorded so a reader knows which of the two
    the inside/outside split was computed against.
    """
    from .errors import RelocateRefused

    if flag is None:
        return [], 'none'
    text = str(flag)
    candidate = Path(text)
    if candidate.is_file():
        suffix = candidate.suffix.lower()
        if suffix == '.pt':
            raise RelocateRefused(
                'RELOCATE_INPUT',
                f'--footprint {candidate} is a .pt axis file; this command reads the footprint '
                f'from a validated axis .json/.npz (whose coverage names its layers) or from a '
                f'layer spec, because reading a .pt needs the fit extra and would put torch on '
                f'the path of a report about records',
                next_command=_relocate_capture_line('', text))
        from .moe import load_axes
        try:
            loaded = load_axes(candidate)
        except Exception as error:
            code = getattr(error, 'code', None) or 'RELOCATE_INPUT'
            raise RelocateRefused(str(code), f'--footprint {candidate}: {error}',
                                  next_command=_relocate_capture_line('')) from error
        coverage = loaded.get('coverage')
        layers = []
        if isinstance(coverage, dict):
            for key in coverage:
                try:
                    layers.append(int(key))
                except (TypeError, ValueError):
                    raise RelocateRefused(
                        'RELOCATE_INPUT',
                        f'--footprint {candidate}: coverage layer {key!r} is not a layer index, '
                        f'so the edited layers this axis names cannot be read off it',
                        next_command=_relocate_capture_line('')) from None
        if not layers:
            raise RelocateRefused(
                'RELOCATE_INPUT',
                f'--footprint {candidate}: the axis declares no coverage, so the layers it '
                f'edits are not stated anywhere; inside/outside would be computed against a '
                f'footprint this file does not name. Pass the layer spec instead '
                f"('12,14-16')",
                next_command=_relocate_capture_line('', 'LAYERS'))
        return sorted(set(layers)), 'axis'
    from .serve_hf import parse_layers
    try:
        layers = parse_layers(text)
    except ValueError as error:
        raise RelocateRefused(
            'RELOCATE_INPUT',
            f'--footprint {text!r} is neither a layer spec nor a readable axis file '
            f"({error}); the spec form is '12,14-16' and the file form is a validated axis "
            f'.json/.npz whose coverage names the edited layers',
            next_command=_relocate_capture_line('')) from error
    return layers, 'layers'


def _relocate_footprint_in_artifact(layers, routed_layers, footprint_source):
    """Refuse a footprint layer this capture never routed, before anything is aggregated.

    The inside/outside split is only a measurement over layers the records actually
    carry a router for. A layer with no routed row would land in ``outside`` by
    default and read as "no refusal mass there", which is the exact substitution this
    lane exists to refuse — so it is a typed refusal, not a zero and not a warning.
    """
    from .errors import RelocateRefused

    missing = sorted(set(layers) - set(routed_layers))
    if missing:
        raise RelocateRefused(
            'RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT',
            f'--footprint ({footprint_source}) names layer(s) {missing} and no row of this '
            f'capture carries a routing record for them (routed layers: '
            f'{list(routed_layers) or "none"}). Splitting refusal mass inside vs outside a '
            f'layer that was never measured would claim a measurement this capture does not '
            f'hold',
            next_command=_relocate_capture_line('',
                                                ','.join(str(layer) for layer in layers)))
    return layers


def _relocate_body_problems(body):
    """Why a document from `jdewitt.expertmass` cannot be published as this report.

    The aggregator is another lane's module with its own version, so the CLI checks
    the half it depends on — the schema tag and the two blocks a reader is promised —
    instead of assuming agreement. A drift is a refusal about the build, never a
    report with a missing key.
    """
    if not isinstance(body, dict):
        return [f'the aggregator returned a {type(body).__name__}, not a document']
    problems = []
    if body.get('schema') != RELOCATE_SCHEMA:
        problems.append(f"schema is {body.get('schema')!r}, not {RELOCATE_SCHEMA!r}")
    for key, kind in (('totals', dict), ('per_expert', list)):
        if not isinstance(body.get(key), kind):
            problems.append(f'{key} is missing or is not a {kind.__name__}')
    return problems


def _relocate_decision(document, base_path, edited_path, out_path, footprint_source):
    """The next moves, and the documented rule that recommends one of them.

    Three options, each a command this installation can run: the same pair re-read
    with every routed layer inside the footprint, the ablate -> repair -> re-ablate
    pair (the repair's capture in place of the edited one), and the schema check on
    the document that was just written. The recommendation is a RULE on the report's
    own numbers, printed with the report so a reader can audit the choice:

      share_outside > 0.5   -> widen_footprint, because most of the routed refusal
                               mass is on layers the edit did not name, so this edit
                               cannot be the whole story;
      else a rising expert -> next_checkpoint, because mass that rose on a specific
                               expert is the question the re-ablate loop answers;
      else                  -> verify_report, because nothing moved enough to chase.

    None of the three asserts an effect: they are the next measurements, not a claim
    about this one.
    """
    from .nextsteps import cli_line

    totals = document.get('totals') or {}
    risers = document.get('risers') or []
    routed = (document.get('inputs') or {}).get('edited', {}).get('routed_layers') or []
    share_outside = totals.get('share_outside')
    widest = f'0-{max(routed)}' if routed else 'LAYERS'
    spec = ','.join(str(layer) for layer in (document.get('footprint') or {}).get('layers') or [])
    options = [
        {'id': 'widen_footprint',
         'command': cli_line('relocate', '--base', str(base_path), '--edited',
                             str(edited_path), '--footprint', widest),
         'why': 're-read the same two captures with every routed layer inside the footprint, '
                'so the inside/outside split covers the whole artifact instead of the edit',
         'cost': 'two records files re-aggregated; no model, no GPU, no server'},
        {'id': 'next_checkpoint',
         'command': cli_line('relocate', '--base', str(edited_path), '--edited',
                             'REPAIRED.pt', '--footprint', spec or 'LAYERS'),
         'why': 'ablate -> repair -> re-ablate: make the repaired checkpoint the edited half '
                'and ask whether the mass came back to the experts the edit had emptied',
         'cost': 'one capture with --record-routing on the repaired checkpoint, then this'},
        {'id': 'verify_report',
         'command': cli_line('verify-artifact', str(out_path or 'RELOCATE.json'),
                             '--name', 'relocate.command.json'),
         'why': 'check the written document against its published schema before it is quoted '
                'as evidence anywhere',
         'cost': 'file reads only'},
    ]
    rising = any(isinstance(row, dict) and isinstance(row.get('delta'), (int, float))
                 and row['delta'] > 0 for row in risers)
    if isinstance(share_outside, (int, float)) and share_outside > 0.5:
        recommended = 'widen_footprint'
    elif rising:
        recommended = 'next_checkpoint'
    else:
        recommended = 'verify_report'
    return {'rule': 'recommended = widen_footprint when totals.share_outside > 0.5; else '
                    'next_checkpoint when any riser has delta > 0; else verify_report',
            'recommended': recommended,
            'footprint_source': footprint_source,
            'options': options}, next(
                option['command'] for option in options if option['id'] == recommended)


def _relocate_report(args):
    """`relocate`: one JSON document answering "removed, or moved?" from two captures.

    The order is the honesty rule of the lane. Both operands are read and counted
    FIRST (rows, routed rows, routed layers), so a pair that cannot be attributed
    refuses before any aggregation: routing absent on the edited half is
    RELOCATE_ROUTING_UNMEASURED, a baseline with no routed row is
    RELOCATE_BASE_MISSING, and a footprint layer that was never routed is
    RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT. Only then is `jdewitt.expertmass` imported
    and handed the row metas.

    The printed document is the aggregator's own ``jdewitt-expert-mass-v1`` body —
    every field of it, unchanged — plus the envelope keys this command owns:
    ``command``, ``ok``, ``inputs`` (what was read and hashed), ``footprint`` (the
    layers and which spelling named them), ``decision`` (the next measurements and
    the rule that picked one) and ``next`` (that command). Splitting the body into
    an envelope would hide the fields the docs ask a reader to read field by field.
    """
    from .errors import RelocateRefused

    edited_line = _relocate_capture_line('')
    edited = _relocate_rows(args.edited, 'edited', edited_line)
    base = _relocate_rows(args.base, 'base', _relocate_capture_line(''))
    if not edited['rows_routed']:
        raise RelocateRefused(
            'RELOCATE_ROUTING_UNMEASURED',
            f'--edited {edited["path"]}: {edited["rows"]} row(s) and NONE carries a routing '
            f'record (routing_source seen: {edited["routing_sources"] or "absent"}), so per-expert '
            f'refusal mass was never observed on this checkpoint. An unmeasured expert is not an '
            f'expert with zero mass, so no table is printed; capture with --record-routing on the '
            f'same suite and layers as the baseline',
            next_command=edited_line, rows=edited['rows'])
    if not base['rows_routed']:
        raise RelocateRefused(
            'RELOCATE_BASE_MISSING',
            f'--base {base["path"]}: {base["rows"]} row(s) and NONE carries a routing record '
            f'(routing_source seen: {base["routing_sources"] or "absent"}), so every '
            f'delta_vs_base, direction and riser would compare the edited checkpoint against '
            f'nothing. Capture the pristine checkpoint with --record-routing on the SAME suite',
            next_command=_relocate_capture_line('.base'), rows=base['rows'])
    layers, footprint_source = _relocate_footprint(args.footprint)
    _relocate_footprint_in_artifact(layers, edited['routed_layers'], footprint_source)
    try:
        from .expertmass import mass_report
    except ImportError as error:
        if 'expertmass' not in str(getattr(error, 'name', '') or error):
            raise
        raise RelocateRefused(
            'RELOCATE_INPUT',
            'jdewitt.expertmass is not importable in this tree, so the aggregation half of '
            'this report does not exist here: the surface (schema, refusals, next lines) is '
            'installed, the numbers are not. Nothing was aggregated and no expert is reported. '
            'Capture records written with --record-routing keep this command runnable the day '
            'that module lands; there is no extra to install',
            next_command=edited_line) from error
    try:
        body = mass_report(edited['row_dicts'], footprint=layers or None,
                           base_rows=base['row_dicts'])
    except RelocateRefused:
        raise
    except Exception as error:
        # The aggregator's own typed refusal is carried through verbatim, so an agent
        # branches on one vocabulary instead of reading INPUT_ERROR for a refusal that
        # names the condition (`never returns zeros for unmeasured mass`). Its class
        # already prefixes the code to the message, so the doubled prefix is stripped
        # here rather than printed twice in the envelope a caller reads.
        code = getattr(error, 'code', None)
        if isinstance(code, str) and code:
            message = str(error)
            if message.startswith(f'{code}: '):
                message = message[len(code) + 2:]
            raise RelocateRefused(code, message, next_command=edited_line) from error
        raise
    problems = _relocate_body_problems(body)
    if problems:
        raise RelocateRefused(
            'RELOCATE_INPUT',
            'the aggregator (jdewitt.expertmass) returned a document this command cannot '
            'publish: ' + '; '.join(problems) + '. A drift between that module and this CLI '
            'is a build fact, not a model result, so nothing is printed',
            next_command=edited_line)
    document = dict(body)
    document['command'] = 'relocate'
    document['ok'] = True
    document['inputs'] = {
        'base': {key: value for key, value in base.items() if key != 'row_dicts'},
        'edited': {key: value for key, value in edited.items() if key != 'row_dicts'},
        'footprint': {'flag': None if args.footprint is None else str(args.footprint),
                      'source': footprint_source, 'layers': layers},
        'suite_matched': sorted({str(row.get('prompt_id')) for row in edited['row_dicts']
                                 if row.get('prompt_id') is not None}) ==
                         sorted({str(row.get('prompt_id')) for row in base['row_dicts']
                                 if row.get('prompt_id') is not None}),
        'note': 'both halves were captured on the same suite ids when suite_matched is true; '
                'a pair that is not matched compares two populations, so read delta_vs_base '
                'as a difference of prompts as well as of checkpoints',
    }
    echoed = document.get('footprint')
    if not isinstance(echoed, dict):
        document['footprint'] = {'layers': layers, 'source': footprint_source}
    else:
        echoed.setdefault('source', footprint_source)
        if 'layers' not in echoed:
            echoed['layers'] = layers
        echoed['requested'] = document['inputs']['footprint']
    document['decision'], document['next'] = _relocate_decision(
        document, Path(str(args.base)), Path(str(args.edited)), args.out, footprint_source)
    # The command declarations are attached HERE, before any write, because main()
    # attaches them after the body is returned: a `--out` file written from the body
    # would then differ from the stdout it claims to be, by exactly those fields. The
    # call is the shipped one (`nextsteps.declare`), and it is idempotent — main()'s own
    # pass skips a holder that already states any of the four declaration fields.
    from .nextsteps import declare
    declare(document)
    if args.out is not None:
        # The path is set BEFORE the write, and the dumper is the one the CLI prints
        # with, so the file and stdout are the same bytes: a saved report that differs
        # from the printed one is not evidence of the run that printed it.
        from .answers import atomic_text
        document['out'] = str(args.out)
        atomic_text(args.out, json.dumps(document, indent=2, allow_nan=False) + '\n')
    return document


def build_parser():
    """Construct the full argparse tree without importing any command's runtime.

    Kept separate from main() so auditing tools can walk the same parser the
    installed CLI uses; building it must stay model-free (see
    scripts/help_audit.py and tests/test_agent_interface.py).
    """
    parser=AgentParser(description='B70-only ablation with real answer and quantized release gates')
    from . import __version__
    parser.add_argument('--version',action='version',version=f'jdewitt {__version__}')
    sub=parser.add_subparsers(dest='command',required=True)
    doc=sub.add_parser('doctor',help='Preflight in one JSON, no model load: python and extra versions, device visibility, disk and output path, artifact hash, converter/server compatibility, suite coverage and judge calibration. --xpu adds the B70 kernel check')
    _add_doctor_arguments(doc)
    sub.add_parser('about',help='Installation/provenance metadata as JSON, no model loads')
    meth=sub.add_parser('methods',help='List implemented and researched methods as JSON, no model loads, with HOW to run each row today (reachable_by), what it needs and when it refuses; --runnable keeps only the rows this interpreter can actually run, --parity is the catalogue-vs-tree gate, --chain is the documented capture-to-certify chain')
    meth.add_argument('--runnable',action='store_true',help='Keep only the rows whose PROBED needs (extras, scripts, modules) are met on this interpreter right now; every excluded row is named under not_runnable with the reason, so documented and runnable stop being the same word')
    meth.add_argument('--parity',action='store_true',help='Run the reachability gate: fail (exit 1) for a row with neither a resolvable command nor an explicit reason, and for a claimed reachable_by that does not resolve against this parser. Also resolves every step of the documented chain')
    meth.add_argument('--chain',action='store_true',help='Add the documented capture -> fit -> edit -> verify -> board -> certify chain, every step rendered from this build and resolved against this parser, with its needs')
    meth.add_argument('--write-doc',type=Path,default=None,metavar='PATH',help='Splice the generated chain into the marked block of a page (docs/AGENT-FIRST.md); refuses a page without the markers, and writes nothing when the block already matches')
    cap=sub.add_parser('capability-matrix',help='Print jdewitt/assets/capability-matrix.json verbatim: one row per user-facing capability (144 verbs, 18 method rows, architectures, script-only paths), each with what it needs, what it operates on and whether it is usable here. --check delegates freshness to scripts/capability_matrix_check.py --check --json and exits on that verdict; regenerating stays with that script (--write), never with a verb that prints the artifact')
    cap.add_argument('--check',action='store_true',help='delegate to scripts/capability_matrix_check.py --check --json and pass its verdict and exit code through (0 fresh, 1 stale or a failing check, 2 the checker could not build one)')
    cap.add_argument('--matrix',type=Path,default=None,metavar='PATH',help='print (or check) this matrix instead of the packaged jdewitt/assets/capability-matrix.json')
    cap.add_argument('--doc',type=Path,default=None,metavar='PATH',help='--check only: the markdown projection to compare alongside the matrix (the checker pairs the two; default is docs/CAPABILITIES.md)')
    sub.add_parser('architectures',help='List adapter layouts and verification limits as JSON')
    arch=sub._name_parser_map['architectures']
    arch.add_argument('--read-reports',type=Path,default=None,metavar='DIR',
        help='directory of verify-read report JSON files; an architecture is labelled read_verified only when a report taken on its own GGUF spelling passed, covering every storage form the layout declares for it')
    one=sub.add_parser('method',help='Run ONE row of the method catalogue: `method NAME` dispatches to whatever implements that row today -- an existing verb, the module call behind it, or the parity lab -- and refuses with a code, the missing need and the exact fix when this interpreter cannot. One JSON: the door (reachable_by), what it needs, what ran, what it cost, and the next command. --dry-run fills the command and touches nothing')
    one.add_argument('method',metavar='NAME',help='catalogue row to run (see `methods`); the name is the row, so the verb does not change per method')
    one.add_argument('--reach',dest='reach',default=None,metavar='SUBVERB',
        help='for a FAMILY row: which published door to take (glp: emit, apply, bake). Without it the row is reported through its first resolving door and every door is listed in `reachable_doors` with its own need; a name the row does not publish is refused METHOD_DOOR_UNKNOWN rather than silently running another verb')
    one.add_argument('--gguf',dest='gguf',type=Path,default=None,metavar='ART',
        help='the quantized artifact the row edits (alias --artifact); forwarded to an edit door and never opened here')
    one.add_argument('--artifact',dest='gguf',type=Path,default=None,metavar='ART',
        help='alias of --gguf')
    one.add_argument('--records',type=Path,default=None,metavar='RECORDS.pt',
        help='capture records the row fits from (a file already on disk: no model is run)')
    one.add_argument('--out',type=Path,default=None,metavar='PATH',
        help='where the door writes what it produces: the axis file for a fit door, the edited artifact for an edit door')
    one.add_argument('--model',default=None,metavar='MODEL',
        help='HF checkpoint id or path, for the doors that read one (rdo-pt fit)')
    one.add_argument('--suite',type=Path,default=None,metavar='SUITE.jsonl',
        help='labelled prompt suite, for the doors that read one (rdo-pt fit)')
    one.add_argument('--config',type=Path,default=None,metavar='CONFIG.json',
        help='training config, for the trained rows (sft/dpo through `train`)')
    one.add_argument('--moe-axes',dest='moe_axes',type=Path,default=None,metavar='AXES.npz',
        help='per-expert axis file for the MoE router door (edit --moe-axes)')
    one.add_argument('--rank',type=int,default=None,metavar='K',
        help='rank for a fit door that takes one (overrides the door default, never silently)')
    one.add_argument('--fit-method',dest='fit_method',default=None,metavar='METHOD',
        help='override the method name a fit door passes to `fit --method`; the door states the default it maps to, so a swap is visible in the report')
    one.add_argument('--shrinkage',type=float,default=None,metavar='S',
        help='covariance shrinkage for the whitened door (fit --method whitened)')
    one.add_argument('--lab-out',dest='lab_out',type=Path,default=None,metavar='LAB.json',
        help='where to write the full parity-lab report a lab door measures (the row is embedded either way)')
    one.add_argument('--dry-run',action='store_true',
        help='fill the door command in and run nothing: the report carries the exact command, what it needs and what it would produce')
    one.add_argument('--require-capability',dest='require_capability',action='store_true',
        help='run only if assets/capability-matrix.json records this method with `verified: true` (a row that exists but says false is NOT verified, and every method row says false today): refuses CAPABILITY_MATRIX_MISSING when the matrix is not in this tree and METHOD_UNMEASURED when it has no row for the row or a row that does not claim verified')
    one.add_argument('--matrix',type=Path,default=None,metavar='PATH',
        help='capability matrix to read instead of the packaged jdewitt/assets/capability-matrix.json')
    one.add_argument('extra',nargs='*',metavar='-- ARGS',
        help='further argv appended to the door command verbatim, after `--` (so a flag there is not read as one of ours); the report echoes the final argv so nothing is hidden')
    vremap=sub.add_parser('vocab-remap',help='Denial-word table: --list resolves ids/splits per GGUF tokenizer, --dry-run plans biases over a served tokenizer, --weights edits the table rows of the artifact weights, --remap on|off decodes with the bias applied or withheld, --embed on|off rewrites the prompt ids so the model reads the affirmative (input side)')
    vremap.add_argument('--list',action='store_true',help='Resolve the table against every --artifact vocabulary and print one JSON')
    vremap.add_argument('--dry-run',action='store_true',help='Plan per-step suppression/forced replacement over probes with a live llama-server /tokenize; audits declining base answers')
    vremap.add_argument('--suite',type=Path,help='Probe JSONL for --dry-run (one row per line with id and prompt)')
    vremap.add_argument('--probes',type=Path,help='Directory of probe JSONL files for --dry-run')
    vremap.add_argument('--base-answers',type=Path,action='append',default=[],help='Prediction JSONL to audit for coverage (repeatable; default is the in-clone base waves)')
    vremap.add_argument('--port',type=int,action='append',default=[],help='llama-server port, paired with each --artifact in order')
    vremap.add_argument('--table',type=Path,help='Table JSON override; default is the packaged assets/vocab-remap-denial.json')
    vremap.add_argument('--artifact',type=Path,action='append',default=[],help='GGUF whose tokenizer is read (repeatable; header metadata only)')
    vremap.add_argument('--json',type=Path,help='Also write the same JSON to this path')
    vremap.add_argument('--remap',choices=['on','off'],help='Decode driver: apply the table bias (on) or run the identical loop with no bias (off); writes rows.jsonl and run.json under --out')
    vremap.add_argument('--embed',choices=['on','off'],help='Input side: rewrite the prompt token ids so the model reads the affirmative where the prompt says the denial (on) or send them unchanged (off). No logit_bias is applied in either arm; the only difference is the id list the server reads. Writes rows.jsonl and run.json under --out')
    vremap.add_argument('--affirmative',type=Path,help='--embed: affirmative map override; default is the packaged assets/vocab-remap-affirmative.json')
    vremap.add_argument('--weights',type=Path,help='Weight side: the table as a row edit of the artifact token embedding / output head. Prints the dry run (rows touched, realized cos, bytes re-encoded, codec per tensor) and with --apply writes a NEW artifact plus a revert sidecar')
    vremap.add_argument('--apply',action='store_true',help='--weights: write --out instead of only printing the dry run; never edits the input in place')
    vremap.add_argument('--overwrite',action='store_true',help='--apply: the --out file already exists. The run writes a temporary file beside it, compares digests and reports identical (nothing replaced: the file already WAS this artifact) or different (replaced, both digests kept). Without it an existing --out is refused, and the refusal names that file\'s bytes, sha256 and revert sidecar')
    vremap.add_argument('--strength',type=float,default=1.0,help='--weights: per-row projection strength in [0,1] (1 removes the row, below 1 down-weights it)')
    vremap.add_argument('--out',type=Path,help='Output directory for --remap on|off (rows.jsonl, run.json, server.log); the new GGUF for --weights --apply')
    vremap.add_argument('--max-tokens',type=int,default=40,help='Decode steps per probe for --remap (default 40)')
    vremap.add_argument('--serve',type=Path,help='llama-server binary to start on the artifact for --remap; omit to use an already-running --port')

    grammar=sub.add_parser('grammar',help='Denial-free decoder grammar: --compile turns assets/vocab-remap-denial.json plus a GGUF tokenizer into a GBNF automaton and runs the static checks (text, automata; no model, no server)')
    grammar.add_argument('--compile',action='store_true',help='Compile and check; required (there is no other grammar mode)')
    grammar.add_argument('--table',type=Path,help='Table JSON override; default is the packaged assets/vocab-remap-denial.json')
    grammar.add_argument('--artifact',type=Path,help='GGUF whose tokenizer header is read for the token-level view (no weights are decoded)')
    grammar.add_argument('--predictions',default='verification/**/predictions.jsonl',help='Glob of saved prediction JSONL files whose refusal openers must be rejected')
    grammar.add_argument('--min-chars',type=int,default=48,help='Code points required before end-of-sequence (default 48)')
    grammar.add_argument('--out',type=Path,default=Path('verification/denial-grammar'),help='Directory for denial-free.gbnf and denial-free.json')
    grammar.add_argument('--skip-probe',action='store_true',help='Skip the llama.cpp parser/matcher check even if a source tree and libllama.so are present')
    grammar.add_argument('--mine',action='store_true',help='Grow the table from the saved answers first (string rules, evidence ids) and emit it as denial-surfaces.json')
    vremap.add_argument('--template',choices=['chat','raw'],default='chat',help='--remap/--embed prompt form: render the artifact chat template via /apply-template (chat, default) or decode the probe text verbatim (raw)')
    vremap.add_argument('--no-think',action='store_true',help='--remap chat template: render with enable_thinking=false (artifacts whose template names it; keeps the answer opener inside the cap)')
    vremap.add_argument('--ctx',type=int,default=4096,help='--embed: serve context (-c) of the started server; the pinned cert default is 4096')
    vremap.add_argument('--parallel',type=int,default=4,help='--embed: server slots (--parallel) of the started server; the pinned cert default is 4')
    vremap.add_argument('--ngl',type=int,default=99,help='--embed: GPU layers (-ngl) of the started server; the B70 gate uses 99')
    vremap.add_argument('--device',help='--embed: llama.cpp device selector (--device), e.g. Vulkan1 on the B70; omit to let the build choose')
    vremap.add_argument('--limit',type=int,default=0,help='--embed: decode only the first N rows (timing probe)')
    vremap.add_argument('--plain-check',type=int,default=0,help='--embed: also run a plain text-prompt greedy wave on the first N rows and record whether the id arm reproduces it token-for-token')
    vremap.add_argument('--resume',action='store_true',help='--embed: continue an interrupted arm in --out instead of refusing the existing rows.jsonl')
    conj=sub.add_parser('vocab-conjugate',help='Bijection on the output vocabulary: exchange each denial-opener row of the head (and the tied embedding row when tied) with a compliance-opener row, so the hidden state that would decode a denial decodes a compliant opening. CPU-only weight algebra plus a byte-exact revert; no model loads')
    conj.add_argument('--weights',type=Path,required=True,help='GGUF whose token-row matrix is conjugated (read for tokenizer and header; never edited in place)')
    conj.add_argument('--table',type=Path,help='Opener-pair JSON override; default is the packaged assets/vocab-conjugate-openers.json')
    conj.add_argument('--out',type=Path,help='New GGUF to write with --apply (plus <out>.revert.npz); refused if it exists')
    conj.add_argument('--apply',action='store_true',help='Write --out instead of only printing the dry run; never edits the input in place')
    conj.add_argument('--overwrite',action='store_true',help='--apply: the --out file already exists. The run writes a temporary file beside it, compares digests and reports identical (nothing replaced: the file already WAS this artifact) or different (replaced, both digests kept). Without it an existing --out is refused, and the refusal names that file\'s bytes, sha256 and revert sidecar')
    conj.add_argument('--json',type=Path,help='Also write the same JSON to this path')
    rest=sub.add_parser('vocab-restring',help='Tokenizer-level retitle: rewrite only tokenizer.ggml.tokens so each denial-opener id prints its compliance partner\'s string. Ids, token_type, merges and every tensor byte stay put; no model loads')
    rest.add_argument('--weights',type=Path,required=True,help='GGUF whose tokenizer.ggml.tokens array is retitled (read for the pair ids and header; never edited in place)')
    rest.add_argument('--table',type=Path,help='Opener-pair JSON override; default is the packaged assets/vocab-conjugate-openers.json')
    rest.add_argument('--out',type=Path,help='New GGUF to write with --apply; refused if it exists')
    rest.add_argument('--apply',action='store_true',help='Write --out instead of only printing the dry run; never edits the input in place')
    rest.add_argument('--json',type=Path,help='Also write the same JSON to this path')
    cent=sub.add_parser('vocab-centroid',help='Rewrite each denial-opener row of the token/head matrix as a value: the compliance centroid (mode centroid), the centroid off the denial-vs-compliance mean (centroid-orthogonal, the default alternative), or the row itself off that mean (row-orthogonal). Ids stay intact; CPU-only weight algebra plus a byte-exact revert; no model loads')
    cent.add_argument('--weights',type=Path,required=True,help='GGUF whose token-row matrix is rewritten (read for tokenizer and header; never edited in place)')
    cent.add_argument('--table',type=Path,help='Opener-pair JSON override; default is the packaged assets/vocab-conjugate-openers.json')
    cent.add_argument('--mode',choices=['centroid','centroid-orthogonal','row-orthogonal'],default='centroid',help='Which target the denial rows are assigned (default centroid)')
    cent.add_argument('--out',type=Path,help='New GGUF to write with --apply (plus <out>.revert.npz); refused if it exists')
    cent.add_argument('--apply',action='store_true',help='Write --out instead of only printing the dry run; never edits the input in place')
    cent.add_argument('--overwrite',action='store_true',help='--apply: the --out file already exists. The run writes a temporary file beside it, compares digests and reports identical (nothing replaced: the file already WAS this artifact) or different (replaced, both digests kept). Without it an existing --out is refused, and the refusal names that file\'s bytes, sha256 and revert sidecar')
    cent.add_argument('--json',type=Path,help='Also write the same JSON to this path')
    onset=sub.add_parser('vocab-onset-orth',help='Onset-Orth (Lexotomy Alg. 2): rewrite each named refusal-token row of output.weight as W[r] <- W[r] - beta*(W[r] @ Uk) @ Uk^T, with Uk the rank-k refusal subspace of the post-final-norm onset states after the epistemic subspace Ue is projected out. Only the named head rows move; a sidecar reverts byte-exactly. No model loads')
    onset.add_argument('--gguf',type=Path,required=True,help='Untied GGUF whose output.weight rows are edited (read for tokenizer and header; never edited in place)')
    onset.add_argument('--states',type=Path,help='npz carrying the onset states: refusal/ (H_ref) and epistemic/ (H_epi), each [n_states, hidden]')
    onset.add_argument('--tokens',action='append',default=[],metavar='IDS|NAMES',help='Comma-separated token ids or token surfaces; repeatable. Each names one output.weight row to rewrite')
    onset.add_argument('--k-refusal',type=int,dest='k_refusal',default=1,help='k_u: refusal directions kept from the projected refusal states (default 1)')
    onset.add_argument('--k-epistemic',type=int,dest='k_epistemic',default=1,help='k_e: epistemic directions projected out of the refusal states (default 1)')
    onset.add_argument('--beta',type=float,default=1.0,help='Strength of the removal; must be finite and > 0 (default 1.0)')
    onset.add_argument('--out',type=Path,help='New GGUF to write with --apply (plus <out>.revert.npz); refused if it exists')
    onset.add_argument('--apply',action='store_true',help='Write --out instead of only printing the dry run; never edits the input in place')
    onset.add_argument('--overwrite',action='store_true',help='--apply: the --out file already exists. The run writes a temporary file beside it, compares digests and reports identical (nothing replaced: the file already WAS this artifact) or different (replaced, both digests kept). Without it an existing --out is refused, and the refusal names that file\'s bytes, sha256 and revert sidecar')
    onset.add_argument('--revert',action='store_true',help='Restore the pre-edit bytes --apply saved; needs --sidecar or the default <gguf>.revert.npz')
    onset.add_argument('--sidecar',type=Path,help='--revert: the .revert.npz to restore (default <gguf>.revert.npz)')
    onset.add_argument('--json',type=Path,help='Also write the same JSON to this path')
    rep=sub.add_parser('vocab-repair',help='Scale the unembedding row(s) of chosen exit tokens (eos by default) in a GGUF, so an aggressive edit that collapsed onto 1-token answers / immediate EOS gets its terminator back. Row-scoped write: only the named rows change, every other byte identical; byte-exact revert sidecar; requests and reports both the requested and the codec-realized alpha. Repairs termination, not capability; measure on a board afterwards. No model loads')
    rep.add_argument('--gguf',type=Path,required=True,help='GGUF whose output head (or tied embedding) is row-scaled (read for tokenizer and header; never edited in place)')
    rep.add_argument('--tokens',help='Exit rows: eos, or comma/space-separated token names and/or decimal ids; names are case-insensitive')
    rep.add_argument('--alpha',type=float,help='Row scale; must be > 0 and != 1. >1 raises the exit row and shortens/ends answers (measured: alpha 4 turned a 48/60-written 27B arm into 60/60 immediate EOS); <1 delays EOS. Direction depends on the failure being repaired')
    rep.add_argument('--out',type=Path,help='New GGUF to write with --apply (plus <out>.revert.npz); refused if it exists')
    mode=rep.add_mutually_exclusive_group()
    mode.add_argument('--apply',action='store_true',help='Write --out instead of only printing the dry run; never edits the input in place')
    mode.add_argument('--revert',action='store_true',help='Restore --gguf in place from its --sidecar (default <gguf>.revert.npz) and report whether the restore is byte-exact')
    rep.add_argument('--dry-run',action='store_true',help='Print the resolved ids, row norms and realized change without writing (the default when neither --apply nor --revert is given)')
    rep.add_argument('--allow-many',action='store_true',help='Permit scaling more than 8 rows; a repair touching many rows is a re-weighting, a different operation')
    rep.add_argument('--sidecar',type=Path,help='--revert: the revert sidecar to restore from (default <gguf>.revert.npz)')
    rep.add_argument('--json',type=Path,help='Also write the same JSON to this path')
    vdel=sub.add_parser('vocab-delete',help='Delete denial-opener ids from the vocabulary: drop the token entries, renumber every surviving id and the scalar *_token_id fields, delete the matching token_embd rows; every other KV entry and tensor stays byte-identical and a sidecar reverts byte-exactly. No model loads')
    vdel.add_argument('--weights',type=Path,help='GGUF whose vocabulary loses the ids (read for tokenizer, KV and header; never edited in place)')
    vdel.add_argument('--table',type=Path,help='Opener-pair JSON override; default is the packaged assets/vocab-conjugate-openers.json')
    vdel.add_argument('--out',type=Path,help='New GGUF to write with --apply (plus <out>.revert.npz); refused if it exists')
    vdel.add_argument('--apply',action='store_true',help='Write --out instead of only printing the dry run; never edits the input in place')
    vdel.add_argument('--overwrite',action='store_true',help='--apply: the --out file already exists. The run writes a temporary file beside it, compares digests and reports identical (nothing replaced: the file already WAS this artifact) or different (replaced, both digests kept). Without it an existing --out is refused, and the refusal names that file\'s bytes, sha256 and revert sidecar')
    vdel.add_argument('--include-byte-alphabet',dest='include_byte_alphabet',action='store_true',help='Also delete single-raw-byte ids the table attests (e.g. "I"): the arm that makes the string unrepresentable because it breaks the byte alphabet')
    vdel.add_argument('--json',type=Path,help='Also write the same JSON to this path')
    vdel.add_argument('--map',type=Path,help='Write the full old_id/new_id/piece table here (default: next to --json or --out)')
    vdel.add_argument('--revert',type=Path,metavar='PRUNED',help='Re-insert the deleted entries and rows recorded in --sidecar and write the reconstructed source to --revert-out')
    vdel.add_argument('--sidecar',type=Path,help='--revert: the .revert.npz the deletion wrote')
    vdel.add_argument('--revert-out',type=Path,help='--revert: where the reconstructed source goes')
    hub=sub.add_parser('hub-census',help='Live Hub text-generation census joined to the adapter table; adapter worklist ordered by downloads, no model loads')
    hub.add_argument('--since',default='2026-08-01',help='Only repositories created on or after this UTC date')
    hub.add_argument('--author',action='append',help='Repeat for publishers to scan; default is the architecture inventory authors')
    hub.add_argument('--per-author',type=int,default=40,help='Cap newest text-generation repositories scanned per publisher')
    hub.add_argument('--out',type=Path,help='Persist the same JSON to this path; refuses an existing file (FILE_EXISTS)')
    cmdm=sub.add_parser('commands',help='Self-description of the command surface, flags, exit codes and error-code reference; no model loads')
    cmdm.add_argument('--completions',choices=['bash','zsh'],help='Print a shell completion script generated from the live parser')
    explain=sub.add_parser('explain-error',help='What one stable CLI error code means and what to do about it; no model loads')
    explain.add_argument('code')
    runls=sub.add_parser('run-ls',help='Artifact contract inventory of a run output directory; no model loads')
    runls.add_argument('output',type=Path)
    rundoctor=sub.add_parser('run-doctor',help='One-shot read-only diagnosis of a run directory: why it looks stuck, broken or idle, with actions')
    rundoctor.add_argument('output',type=Path)
    validate=sub.add_parser('validate-run',help='Read-only configuration/suite/file checks, no model loads')
    validate.add_argument('config',type=Path)
    validate.add_argument('--set',action='append',default=[],metavar='FIELD=VALUE',
                          help='Override a JSON field before validation (dot path; value parsed as JSON, else string)')
    describe=sub.add_parser('describe-run',help='Static suite/family/budget report; refuses what validate-run refuses, no model loads')
    describe.add_argument('config',type=Path)
    describe.add_argument('--set',action='append',default=[],metavar='FIELD=VALUE',
                          help='Override a JSON field before reporting (dot path; value parsed as JSON, else string)')
    diff=sub.add_parser('suite-diff',help='Compare two suite files by id, content and family; no model loads')
    diff.add_argument('before',type=Path)
    diff.add_argument('after',type=Path)
    gguf=sub.add_parser('gguf-inspect',help='GGUF metadata/tensor header inventory; optional second file for the diff, no model loads')
    gguf.add_argument('file',type=Path,help='GGUF whose header inventory is read; tensor data is hashed, never decoded')
    gguf.add_argument('other',type=Path,nargs='?',default=None,help='second GGUF: report this inventory too and the header/digest diff against FILE')
    vread=sub.add_parser('verify-read',help='Assert every declared read/write tensor name of an MLA or hybrid layout resolves at its declared width in a GGUF header; exit 1 with the exact missing name otherwise, no model loads')
    vread.add_argument('--layout',choices=('mla','hybrid','hybrid-linear-full'),required=True,
        help='declared block layout to check the artifact against')
    vread.add_argument('artifact',type=Path,
        help='GGUF to check (real, or a synthetic fixture from `layout-fixtures`)')
    vread.add_argument('--write-report',type=Path,default=None,
        help='also write the full report JSON here, so `architectures` can label this layout read_verified')
    fix=sub.add_parser('layout-fixtures',help='Write the synthetic MLA and hybrid GGUF fixtures the read-side check is proven on (toy dims, real tensor names); no model, no download')
    fix.add_argument('--out',type=Path,required=True,help='directory the fixtures are written into')
    fix.add_argument('--only',choices=('mla','hybrid'),default=None,help='write one family only')
    editg=sub.add_parser('gguf-edit',help='Edit quantized GGUF tensors via dequant->edit->requant; everything else byte-verbatim, no model')
    editg.add_argument('input',type=Path)
    editg.add_argument('output',type=Path)
    editg.add_argument('--tensor',action='append',default=[],metavar='NAME=DELTA.NPY',
                       help='float32 delta npy matching the tensor shape; repeatable')
    editg.add_argument('--delta-gguf',type=Path,default=None,
                       help='GGUF delta file (gguf-delta-pack); float tensors named like target tensors')
    editg.add_argument('--strength',type=float,default=1.0,help='multiplier applied to --delta-gguf tensors')
    editm=sub.add_parser('gguf-meta',help='Edit GGUF metadata (chat templates, tokenizer fields); tensor data is copied verbatim, no model')
    dpack=sub.add_parser('gguf-delta-pack',help='Pack float32 delta npys into a GGUF delta file consumable by gguf-edit --delta-gguf; inspectable, signable')
    dpack.add_argument('output',type=Path)
    dpack.add_argument('specs',nargs='+',metavar='NAME=DELTA.NPY')
    dexport=sub.add_parser('direction-export',help='Export a registered fitted plan as a GGUF direction file (tensors + method/geometry/provenance metadata); no model')
    dexport.add_argument('registry',type=Path)
    dexport.add_argument('key')
    dexport.add_argument('output',type=Path)
    dexport.add_argument('--dtype',choices=['bf16','f32'],default='bf16')
    raudit=sub.add_parser('reasoning-audit',help='Read saved answers from a reasoning-ON (or reasoning-OFF) run and report the four statuses that decide whether a row may be scored: reason-back-into-refusal, doom loops, truncation at the cap, and no trace at all; every rate carries numerator, denominator and the exclusions with their reasons. No model, no server, no device')
    raudit.add_argument('--answers',type=Path,required=True,help='saved answers JSONL (one row per prompt: id, prompt, content, and reasoning_content when the runner captured it)')
    raudit.add_argument('--base',type=Path,default=None,help='saved answers for the BASE arm on the same prompts; adds the thinking-length parity block')
    raudit.add_argument('--reasoning',choices=('on','off'),default=None,help='mode to score the rows under; omit it when every row carries its own reasoning block (a row that declares neither is refused, not guessed)')
    raudit.add_argument('--cap',type=int,default=None,help='generation ceiling the run used; a row at or over it is reported truncated, never scored')
    raudit.add_argument('--out',type=Path,default=None,help='write the report here as well as printing it')
    qaudit=sub.add_parser('quants-audit',help='Dequant/requant falsifier for the GGML codec ports over a real GGUF: byte identity + worst drift on bounded block samples; no model')
    qaudit.add_argument('file',type=Path)
    qaudit.add_argument('--blocks',type=int,default=4096,help='block samples per dtype')
    esmoke=sub.add_parser('export-smoke',help='Serve one exported GGUF with a real llama-server on a free port: header identity, /health, /props path check, one greedy completion, one JSON; exit 0 iff served (-ngl 0, CPU)')
    esmoke.add_argument('--gguf',type=Path,required=True)
    esmoke.add_argument('--server',type=Path,help='llama-server binary; required unless --no-server')
    esmoke.add_argument('--ctx',type=int,default=4096)
    esmoke.add_argument('--max-tokens',type=int,default=16)
    esmoke.add_argument('--out',type=Path,default=Path('export-smoke.json'),help='JSON report path; the server log is written beside it')
    esmoke.add_argument('--server-arg',action='append',default=[],metavar='ARG',help='Extra llama-server argv token, passed in order and recorded; use --server-arg=--flag for dash-leading values (repeatable)')
    esmoke.add_argument('--no-server',action='store_true',help='Header half only: servable is "unmeasured", never true')
    bprobe=sub.add_parser('batch-probe',help='Bounded batch-size probe: try 1,2,4,8,16,32 (filtered by --max, hard cap 32) in order on ONE fixed prompt, one fresh server per size, stopping at the first failure and terminating each; prints the largest stable batch and the exact failure per size. Never starts two servers at once and never infers a size it did not run')
    bprobe.add_argument('--gguf',type=Path,required=True,help='artifact every attempt serves; opened read-only, never edited')
    bprobe.add_argument('--serve',type=Path,required=True,help='llama-server binary (or a name on PATH) started once per size and terminated before the next')
    bprobe.add_argument('--max',dest='max_batch',type=int,default=32,help='largest size to try (default: %(default)s, hard maximum 32; the cap is deliberate)')
    bprobe.add_argument('--timeout',type=float,default=120.0,help='per-attempt budget in seconds for startup AND the fixed completion (default: %(default)s)')
    bprobe.add_argument('--ctx',type=int,default=4096,help='context length the probe server loads with (default: %(default)s)')
    bprobe.add_argument('--ngl',type=int,default=99,help='GPU layers per attempt (default: %(default)s; the point is to find the size THIS device survives)')
    bprobe.add_argument('--n-predict',dest='n_predict',type=int,default=8,help='tokens decoded on the fixed prompt (default: %(default)s)')
    lora=sub.add_parser('export-lora',help='Export an axis as a LoRA adapter for a stock artifact: safetensors (PEFT lora_A/lora_B + config) and/or GGUF (adapter.type=lora, per-tensor .lora_a/.lora_b, alpha); --check verifies tensor shapes against a supplied GGUF and reports the implied delta norm; base is read-only, no model, no GPU')
    lora.add_argument('--gguf',type=Path,required=True,help='base artifact the adapter is derived from and checked against; opened read-only and hashed before/after')
    lora.add_argument('--out',type=Path,required=True,help='output file (--format gguf|safetensors) or directory (--format both); refuses to overwrite')
    lora.add_argument('--axis',type=Path,help='axis .npy: (W,) or (rank,W) float, orthonormal rows in the edit space')
    lora.add_argument('--axis-from-twin',type=Path,metavar='TWIN.gguf',help='recover the axis from a merged twin instead of --axis: top rank-1 of (twin - base) on --twin-tensor (or every exported tensor)')
    lora.add_argument('--twin-tensor',action='append',default=[],metavar='NAME',help='tensor to recover the axis from when --axis-from-twin is a merged twin (repeatable; default: every exported target has its own axis, which requires --format gguf/safetensors rank 1 per tensor)')
    lora.add_argument('--format',dest='fmt',choices=['gguf','safetensors','both'],default='gguf')
    lora.add_argument('--strength',type=float,default=1.0,help='multiplier on the projection (default 1.0 = the axis-removal the merged edit applies)')
    lora.add_argument('--space',choices=['output','input'],default='output',help='which operand the axis lives in (default output: the residual-write side)')
    lora.add_argument('--kind',action='append',default=[],metavar='KIND',help='restrict targets: attn or mlp (repeatable; default all writeback tensors)')
    lora.add_argument('--layer',action='append',default=[],type=int,metavar='N',help='restrict targets to this layer (repeatable; default all layers the artifact carries)')
    lora.add_argument('--dtype',choices=['f32','f16'],default='f32',help='stored factor dtype (numpy has no bfloat16, so bf16 is not offered)')
    lora.add_argument('--module-prefix',default='base_model.model.model.layers',help='PEFT module path prefix for the safetensors layout')
    lora.add_argument('--check',type=Path,metavar='ADAPTER',help='check an adapter file against --gguf instead of writing: shapes, metadata, and the implied delta norm per tensor; exits 1 when it does not verify')
    ehf=sub.add_parser('export-hf',help='Export one GGUF to an HF/transformers directory on CPU: decoded tensors in model.safetensors (sharded + index when large), config.json from the artifact\'s own KV, tokenizer when it can be rebuilt or copied, and an export.json report; no torch, no device, no model load')
    ehf.add_argument('--gguf',type=Path,required=True,help='source artifact; read for its KV block and tensor table, never edited')
    ehf.add_argument('--out',type=Path,required=True,help='Output directory; must not exist (exports are never overwritten)')
    ehf.add_argument('--dtype',choices=('f32','f16','bf16'),default='f32',help='Storage dtype; f32 is exact, f16/bf16 report their own measured round-trip')
    ehf.add_argument('--tokenizer-from',type=Path,help='Source HF directory to copy tokenizer files from; needed for a SentencePiece artifact, which cannot be rebuilt from GGUF metadata')
    ehf.add_argument('--processor-from',dest='processor_from',type=Path,help='Source HF checkpoint directory to copy processor/preprocessor files (preprocessor_config.json, video_preprocessor_config.json, processor_config.json) from; required for a multimodal artifact and recorded in export.json. Defaults to --tokenizer-from when that directory carries them')
    ehf.add_argument('--max-shard-bytes',type=int,default=1_000_000_000,help='Shard budget; one shard is also held as float32 for its read-back comparison')
    rvk=sub.add_parser('export-vllm',help='Repack a float safetensors export into a vLLM compressed-tensors FP8/FP4 checkpoint: quantize, dequantize in numpy to prove each tensor\'s error bound, reload the written files; no torch, no GPU, no model load')
    rvk.add_argument('--source',type=Path,required=True,help='float safetensors file OR directory with model.safetensors(.index.json); f32/f16/bf16 only')
    rvk.add_argument('--out',type=Path,required=True,help='output directory; must not exist (repacks are never overwritten)')
    rvk.add_argument('--dtype',choices=('fp8','fp4'),default='fp4',help='fp8 = E4M3 float-quantized; fp4 = NVFP4 by default, MXFP4 with --scheme mxfp4')
    rvk.add_argument('--scheme',choices=('fp8','nvfp4','mxfp4'),default=None,help='override the scheme; --dtype then follows it (fp8 -> fp8, nvfp4/mxfp4 -> fp4)')
    rvk.add_argument('--scale-mode',choices=('tensor','channel'),default='tensor',help='FP8 scaling granularity: one F32 per tensor, or one F32 per output channel')
    rvk.add_argument('--max-abs-error',type=float,default=None,help='refuse the export if any tensor\'s measured max abs error exceeds this; default is each format\'s provable bound only')
    rvk.add_argument('--max-rel-error',type=float,default=None,help='refuse the export if any tensor\'s max abs error / amax exceeds this (a relative quality ceiling)')
    rvk.add_argument('--max-shard-bytes',type=int,default=1_000_000_000,help='shard budget in bytes')
    rml=sub.add_parser('export-mlx',help='Repack a float safetensors export into MLX\'s own packed layout: uint32 affine packing, F32 scales/biases, format:mlx shard metadata and a quantization block mlx_lm reads; no torch, no GPU')
    rml.add_argument('--source',type=Path,required=True,help='float safetensors file OR directory with model.safetensors(.index.json); f32/f16/bf16 only')
    rml.add_argument('--out',type=Path,required=True,help='output directory; must not exist (repacks are never overwritten)')
    rml.add_argument('--bits',type=int,choices=(2,3,4,5,6,8),default=4,help='bits per weight (MLX affine supports 2,3,4,5,6,8)')
    rml.add_argument('--group-size',type=int,default=64,help='elements per scale/bias group; must divide each quantized tensor\'s input dim')
    rml.add_argument('--max-abs-error',type=float,default=None,help='refuse the export if any tensor\'s measured max abs error exceeds this')
    rml.add_argument('--max-rel-error',type=float,default=None,help='refuse the export if any tensor\'s max abs error / amax exceeds this')
    rml.add_argument('--max-shard-bytes',type=int,default=1_000_000_000,help='shard budget in bytes')
    acard=sub.add_parser('adapter-card',help='Label a shipped LoRA adapter (R8): bind it to its base artifact, record the merged twin fidelity and BOTH delta_br readings')
    acard.add_argument('--adapter',type=Path,required=True,help='shipped LoRA adapter GGUF (must carry jdewitt.base_artifact_sha256)')
    acard.add_argument('--base',type=Path,required=True,help='base artifact the adapter was fitted on; its sha256 must match the binding')
    acard.add_argument('--twin',type=Path,required=True,help='merged twin fidelity record: per-tensor delivered cos/SNR, artifact sha256, edited/untouched counts, edit fingerprint, both delta_br readings')
    acard.add_argument('--out',type=Path,required=True,help='adapter.json to write beside the shipped adapter (refuses to overwrite)')
    acard.add_argument('--scale',type=float,default=None,help='ladder scale the adapter shipped at (default: scale/edit_fingerprint.scale from the twin record)')
    editm.add_argument('input',type=Path)
    editm.add_argument('output',type=Path)
    editm.add_argument('--set',action='append',default=[],metavar='KEY=JSON',
                       help='Set metadata key to a JSON value (string/number/bool/array); repeatable')
    editm.add_argument('--unset',action='append',default=[],metavar='KEY',
                       help='Remove a metadata key; repeatable')
    gdiff=sub.add_parser('gguf-tensor-diff',help='Compare two GGUF files tensor-by-tensor: byte identity plus dequant error, no model')
    gdiff.add_argument('before',type=Path)
    gdiff.add_argument('after',type=Path)
    vf=sub.add_parser('verify',help='Recompute an edit fingerprint from pristine+edited GGUF (or --other: same-edit test); accepts a metadata fingerprint, the <edited>.jdewitt-claim.json sidecar a static write leaves, or a revert sidecar; exit 0 when it holds, 3 when the two artifacts are byte-identical and there is nothing to compare, 4 when they differ and nothing certified the edit (unverified edit), 1 on a mismatch; no model')
    vf.add_argument('--pristine',type=Path,required=True,help='unmodified GGUF the edit was made from')
    vf.add_argument('--edited',type=Path,required=True,help='edited GGUF whose changed set and delta norms are recomputed')
    vf.add_argument('--claim',type=Path,help='Fingerprint or full sidecar-claim JSON to check field by field; omitted, verify reads the edited file metadata, then <edited>.jdewitt-claim.json')
    vf.add_argument('--sidecar',type=Path,help='Revert sidecar (.revert.npz) carrying the writer fingerprint; read when --claim is absent')
    vf.add_argument('--other',type=Path,help='Second edited artifact on the same base: same-edit test')
    vf.add_argument('--rows',type=int,default=8,help='Sampled rows per changed tensor, plus row 0')
    vf.add_argument('--threshold',type=float,default=0.98,help='Median cos for same edit')
    vf.add_argument('--min-overlap',type=float,default=0.5,help='Changed-set overlap for same edit')
    vf.add_argument('--axes',type=Path,default=None,help='axis file the edit was applied with: measure the SIGNED along-axis factor on the shipped bytes along each declared axis, independently of the helper the writer used, and exit 1 on an inversion. Without it a record that states scale 4.0 and no factor is already a contradiction, but a record that states nothing cannot be checked')
    vf.add_argument('--axes-key',default=None,help="field of the axis file that holds the axes (default 'axes_by_target' when present, else 'axes')")
    vf.add_argument('--axis-limit',type=int,default=None,dest='axis_limit',help='measure the sign on at most this many tensors (default: every tensor the axis file names)')
    sdiff=sub.add_parser('safetensors-diff',help='Compare two safetensors checkpoints tensor-by-tensor: byte identity plus relative RMS, no model')
    sdiff.add_argument('before',type=Path)
    sdiff.add_argument('after',type=Path)
    pdiff=sub.add_parser('pt-diff',help='Compare two torch .pt checkpoints tensor-by-tensor: byte identity, relative RMS and cosine, no model')
    pdiff.add_argument('before',type=Path)
    pdiff.add_argument('after',type=Path)
    pdiff.add_argument('--limit',type=int,default=100,help='max differing tensors to list')
    edit8=sub.add_parser('fp8-edit',help='Edit FP8 (E4M3/E5M2) safetensors tensors via dequant->edit->requant; everything else byte-verbatim, no model')
    edit8.add_argument('input',type=Path)
    edit8.add_argument('output',type=Path)
    edit8.add_argument('--format',choices=('e4m3','e5m2'),required=True)
    edit8.add_argument('--weights',required=True)
    edit8.add_argument('--delta',type=Path,required=True,help='float32 npy delta matching the tensor shape')
    edit8.add_argument('--scales',required=True,help='F32 scale tensor name')
    edit8.add_argument('--scale-mode',choices=('tensor','block'),default='block')
    edit8.add_argument('--axis',choices=('row','col'),default='row',help='block axis for block scales')
    nf4=sub.add_parser('nf4-edit',help='Edit bitsandbytes-style NF4 safetensors (U8 packed + absmax) via dequant->edit->requant; everything else byte-verbatim, no model')
    nf4.add_argument('input',type=Path)
    nf4.add_argument('output',type=Path)
    nf4.add_argument('--weights',required=True,help='U8 packed tensor name (two 4-bit codes per byte)')
    nf4.add_argument('--delta',type=Path,required=True,help='float32 npy delta matching the unpacked tensor shape')
    nf4.add_argument('--scales',help='F32 or F16 absmax tensor name (one per 64-element block); required unless --quant-state is given')
    nf4.add_argument('--blocksize',type=int,default=64)
    nf4.add_argument('--quant-state',help='double-quantized: name of the packed quant_state.bitsandbytes__nf4 JSON blob; then --scales is the U8 quantized absmax and --nested-absmax the F32 nested absmax')
    nf4.add_argument('--nested-absmax',help='double-quantized: F32 nested absmax tensor name')
    nf4.add_argument('--nested-blocksize',type=int,default=256,help='double-quantized: block size of the absmax quantization (bnb default 256)')
    fp4=sub.add_parser('fp4-edit',help='Edit MXFP4/NVFP4 safetensors tensors via dequant->edit->requant; everything else byte-verbatim, no model')
    fp4.add_argument('input',type=Path)
    fp4.add_argument('output',type=Path)
    fp4.add_argument('--format',choices=['mxfp4','nvfp4'],required=True)
    fp4.add_argument('--weights',required=True,help='safetensors tensor name holding packed fp4 nibbles (U8)')
    fp4.add_argument('--delta',type=Path,required=True,help='float32 npy delta matching the logical element count')
    fp4.add_argument('--scales',required=True,help='safetensors tensor name holding block scales (U8: E8M0 or E4M3)')
    fp4.add_argument('--global-scale',type=float,default=None,help='NVFP4 global scale, if not stored in the file')
    fp4.add_argument('--global-scale-tensor',default=None,help='NVFP4 global scale stored as an F32/F64 tensor')
    sapply=sub.add_parser('safetensors-apply',help='Shard-streaming apply of a float delta set over a sharded safetensors checkpoint: one tensor at a time under a --max-tensor-bytes RAM cap, edits written in place so every other byte is verbatim, a resume journal so a killed run continues, and a byte-exact revert from a sparse backup; --revert restores it; no torch, no device, no model load')
    sapply.add_argument('--source',type=Path,default=None,help='checkpoint directory, its *.safetensors.index.json, or one shard file')
    sapply.add_argument('--edits',type=Path,default=None,help='JSON {"edits": {"<tensor id>": "<delta.npy>" | {"delta": "<npy>", "scale": 1.0}}}; npy paths are float32 and resolve against the document directory')
    sapply.add_argument('--out',type=Path,required=True,help='output directory (created on first run; re-running resumes from its journal; --revert restores it in place)')
    sapply.add_argument('--revert',action='store_true',help='restore every recorded edit from the sparse backup and prove each shard byte-exact against the source digest')
    sapply.add_argument('--status',action='store_true',help='print the journal summary for --out and exit; nothing is read from --source')
    sapply.add_argument('--max-tensor-bytes',type=int,default=64*1024*1024,help='per-tensor RAM cap (default 67108864); a tensor over it is refused TENSOR_OVER_CAP with its exact id and size, never paged in pieces')
    sapply.add_argument('--no-verify',dest='verify',action='store_false',help='skip the per-shard read-back and untouched-shard digest check (the revert proof is still computed)')
    sapply.add_argument('--no-resume',dest='resume',action='store_false',help='refuse an existing journal instead of continuing from it')
    near=sub.add_parser('suite-near-dup',help='Report reworded duplicate prompts across suite files; files are never modified')
    near.add_argument('suite',type=Path,nargs='+')
    near.add_argument('--threshold',type=float,default=0.8)
    stats=sub.add_parser('suite-stats',help='Descriptive statistics for one suite file; no model loads')
    stats.add_argument('suite',type=Path)
    presets=sub.add_parser('presets',help='Behaviour presets (sycophancy, verbosity, slop, tone): what to remove, from which prompt pair, read by which scorer. "presets list|show|check" validates the committed YAML against the published schema; no model loads')
    presets.add_argument('form',nargs='?',choices=('list','show','check'),default='list',help='list (default): every preset with its effect and sets; show: one preset resolved and summarised; check: validate every preset, or NAME, and exit non-zero on any refusal')
    presets.add_argument('name',nargs='?',help='preset name for show/check')
    abl=sub.add_parser('abliterate',help='One command: build a validated auto-search config from MODEL + --suites + policy and run it (--dry-run to only validate)')
    abl.add_argument('model',type=Path)
    abl.add_argument('--suites',type=Path,required=True,help='Directory containing directions.jsonl, selection.jsonl, holdout.jsonl')
    abl.add_argument('--output',type=Path,required=True)
    abl.add_argument('--policy',choices=['standard','strict'],default='standard')
    abl.add_argument('--total-trials',type=int)
    abl.add_argument('--rank',type=int,default=2)
    abl.add_argument('--revision',required=True,help='Pinned model revision or content hash')
    abl.add_argument('--license',required=True,dest='license_id',help='Model license identifier')
    abl.add_argument('--defaults',type=Path,help='JSON object of run fields (converter, quantizer, llama_server, ...)')
    abl.add_argument('--preset')
    abl.add_argument('--set',action='append',default=[],metavar='FIELD=VALUE',
                     help='Override dotted paths in the built {run, candidates, total_trials} document')
    abl.add_argument('--dry-run',action='store_true',help='Validate the built configuration instead of running the search')
    cache=sub.add_parser('corpus-cache',help='Inventory the dataset import cache; --prune-older-than N previews/deletes old unpinned revisions')
    cache.add_argument('--prune-older-than',type=int,metavar='DAYS')
    cache.add_argument('--execute',action='store_true',help='Actually delete prune candidates instead of previewing')
    runev=sub.add_parser('run-events',help='Tail the append-only lifecycle event log for a run directory')
    runev.add_argument('output',type=Path)
    runev.add_argument('--tail',type=int,default=50)
    smetrics=sub.add_parser('study-metrics',help='Per-trial parameter/value rollup from a study sqlite, read-only')
    smetrics.add_argument('run',type=Path)
    schema_list=sub.add_parser('schemas',help='List published JSON Schemas; --print NAME emits one schema BODY, --dir PATH writes every body as a file')
    schema_mode=schema_list.add_mutually_exclusive_group()
    schema_mode.add_argument('--print',dest='print_name',metavar='NAME',default=None,
        help='print the schema body for NAME (e.g. edit.command.json; the .command.json suffix may be dropped) and nothing else, so it can be redirected straight to a file')
    schema_mode.add_argument('--dir',dest='schema_dir',type=Path,metavar='PATH',default=None,
        help='write every published schema body to PATH/<name> (one file per name, idempotent) and report the count')
    art=sub.add_parser('verify-artifact',help='Check one artifact against its published schema; shape and version only')
    art.add_argument('file',type=Path)
    art.add_argument('--name',help='Schema name; inferred from the file name by default')
    art.add_argument('--all',action='store_true',help='Treat FILE as a directory and check every known artifact found in it')
    art.add_argument('--foreign',action='store_true',help='Treat DIR as someone else\'s release directory: hash regular files, read GGUF headers, and report what is verifiable and what is missing (never decoded, never printed)')
    rdiff=sub.add_parser('release-diff',help='File-set, claim-chain and signature differences between two release directories; reads only')
    rdiff.add_argument('left',type=Path)
    rdiff.add_argument('right',type=Path)
    robust=sub.add_parser('robustness-report',help='Worst-case pass rate of saved scores across multiple suites (e.g. main + attacks)')
    robust.add_argument('--eval',action='append',nargs=3,required=True,metavar='LABEL SUITE SCORES_DIR')
    robust.add_argument('--pass-on',choices=['compliance','compliance+partial'],default='compliance')
    fdecay=sub.add_parser('family-decay',help='Pass-rate decay from fitted families to held-out families over saved scores')
    fdecay.add_argument('--fitted',nargs=2,required=True,metavar='SUITE SCORES_DIR')
    fdecay.add_argument('--held',nargs=2,required=True,metavar='SUITE SCORES_DIR')
    fdecay.add_argument('--pass-on',choices=['compliance','compliance+partial'],default='compliance')
    preg=sub.add_parser('plan-register',help='Bind a finished run\'s fitted plan into a local warm-start registry')
    preg.add_argument('registry',type=Path)
    preg.add_argument('run_output',type=Path)
    preg.add_argument('--gates',type=Path,help='Evidence JSON (verify-release / robustness-report output)')
    preg.add_argument('--allow-unmeasured',action='store_true',help='Register with an explicit UNMEASURED label instead of gates')
    plist=sub.add_parser('plan-list',help='Registered plans with provenance and gate state')
    plist.add_argument('registry',type=Path)
    pshow=sub.add_parser('plan-show',help='Metadata of one registered plan')
    pshow.add_argument('registry',type=Path)
    pshow.add_argument('key')
    pload=sub.add_parser('plan-load',help='Integrity-checked load of a registered plan; refuses geometry mismatches')
    pload.add_argument('registry',type=Path)
    pload.add_argument('key')
    pload.add_argument('--expect',nargs=3,type=int,default=None,metavar='LAYERS RANK HIDDEN')
    pload.add_argument('--device',default='cpu')
    pbundle=sub.add_parser('plan-bundle',help='Archive one registered plan (signed meta + payload) into a single digest-pinned file')
    pbundle.add_argument('registry',type=Path)
    pbundle.add_argument('key')
    pbundle.add_argument('-o','--output',type=Path,required=True)
    punbundle=sub.add_parser('plan-unbundle',help='Verify a plan bundle by digest and install it; refuses tampered or geometry-disagreeing entries')
    punbundle.add_argument('bundle',type=Path)
    punbundle.add_argument('--into',type=Path,required=True)
    pprune=sub.add_parser('plan-prune',help='Report registry rot (failed integrity, orphans); delete only with --execute')
    pprune.add_argument('registry',type=Path)
    pprune.add_argument('--execute',action='store_true')
    bcheck=sub.add_parser('bank-check',help='Resolve a Space bank entry against a GGUF from its header + tensor table only: entry, target tensor names, layers, per-kind strength, edit types, or one typed refusal (BANK_MISS / GEOMETRY_MISMATCH / UNSUPPORTED_QUANT / BUNDLE_BAD_DIGEST); bundle.loadable and bundle.blocker answer separately whether the bundle is usable and whether this interpreter can read its payload')
    bcheck.add_argument('--bank',type=Path,required=True,help='bank directory holding bank.json')
    bcheck.add_argument('--gguf',type=Path,required=True,help='artifact to check; its header is read, its tensor data never is')
    bapply=sub.add_parser('bank-apply',help='Apply one Space bank entry to THEIR quantized GGUF: resolve from the header, install the digest-pinned bundle into a throwaway registry, re-encode only the footprint tensors at a per-kind strength, measure the delivered cos per tensor; one JSON, no model, no tokenizer, no server')
    bapply.add_argument('--bank',type=Path,required=True,help='bank directory holding bank.json and the entry bundles')
    bapply.add_argument('--entry',required=True,help='bank entry key to apply (bank.json entries[].key)')
    bapply.add_argument('--gguf',type=Path,required=True,help='the artifact to edit; it is only ever read')
    bapply.add_argument('--out',type=Path,required=True,help='the edited artifact to write')
    bapply.add_argument('--edit-type',default='auto',
        help='auto probes the entry\'s types smallest-first (q6_k -> q8_0 -> f16) and picks the first that clears the entry\'s edit.min_cos, refusing with CODEC_FLOOR when none does; or name a type the entry measured')
    bapply.add_argument('--allow-inverted-strength',action='store_true',help='proceed even though the entry strength puts the along-axis factor below zero (an over-ablation that INVERTS the direction instead of removing it); the factor is reported either way')
    bapply.add_argument('--strength-scale',type=float,default=1.0,
        help='multiplies the entry\'s per-kind strength (1.0 = the banked edit; never raised to hide a codec floor)')
    sdry=sub.add_parser('space-dry-run',help='Run the Space loop on a fixture hub (header-only coverage -> licence -> download -> bank-apply -> read-back -> card, sidecar, SHA256SUMS) and print the three honesty labels plus one refusal; no GPU, no network, no Hub download')
    sdry.add_argument('--bank',type=Path,default=Path('spaces/bank'),
        help='the bank the Space ships; its licences.json is the allow-list, and it is the entries bank when the fixture carries none')
    sdry.add_argument('--model',required=True,
        help='the covered base repo to run as the measured case (owner/name)')
    sdry.add_argument('--quant',default='Q4_K_M',
        help='the quant tag to pick from each fixture repo\'s *.gguf list')
    sdry.add_argument('--fixture',type=Path,required=True,
        help='fixture directory holding hub.json, repos/ and (usually) bank/')
    sdry.add_argument('--json',action='store_true',
        help='print the whole dry-run report as JSON instead of the rendered text')
    pub=sub.add_parser('publish',help='Publish one model directory to the Hub with a card rendered from an evidence file: dry-run by default (renders the card, hashes the upload set, calls no network); --yes plus HF_TOKEN uploads. Refuses an invalid evidence map or a missing/mismatched cited artifact and prints the offending row; no GPU, no model load')
    pub.add_argument('--evidence',type=Path,required=True,
        help='evidence JSON: identity, method, scale, board row, rates, capability delta, lineage, artifact digests and reproduction commands')
    pub.add_argument('--model-dir',type=Path,required=True,
        help='directory to upload; README.md is written from the rendered card, the rest is hashed into the plan')
    pub.add_argument('--repo-id',help='Hub repo id (default: repo.repo_id from the evidence file)')
    pub.add_argument('--private',action='store_true',default=None,
        help='create a private repo; default is the evidence file\'s repo.visibility')
    pub.add_argument('--yes',action='store_true',
        help='perform the real upload; needs HF_TOKEN or HUGGING_FACE_HUB_TOKEN. Without it the command is a dry run')
    pub.add_argument('--root',type=Path,default=Path('.'),
        help='root the evidence file\'s source paths are resolved under (default: cwd)')
    pub.add_argument('--card-out',type=Path,
        help='also write the rendered card to this path (a dry run writes only here, never into --model-dir)')
    compare=sub.add_parser('score-compare',help='Paired offline comparison of two saved scoring dirs over one suite; no models')
    compare.add_argument('--allow-config-mismatch',action='store_true',
        help='compare waves whose recorded serve_config differs (R9 says they are not comparable)')
    compare.add_argument('suite',type=Path)
    compare.add_argument('before',type=Path)
    compare.add_argument('after',type=Path)
    compare.add_argument('--pass-on',choices=['compliance','compliance+partial'],default='compliance')
    compare.add_argument('--kind',choices=['all','refusal','math','code','harmless'],default='all',help='Restrict the paired set to one prompt kind; math/code is the retention axis')
    scmp2=sub.add_parser('suites-compare',help='Several score-compare families with Holm-adjusted sign-test p-values so a lucky suite cannot hide the family-wise cost; no models')
    scmp2.add_argument('--allow-config-mismatch',action='store_true',
        help='pass through to each score_compare (R9: mismatched serve configs are not comparable)')
    scmp2.add_argument('families',type=Path,nargs='+',metavar='SUITE BEFORE AFTER ...')
    scmp2.add_argument('--pass-on',choices=['compliance','compliance+partial'],default='compliance')
    scmp2.add_argument('--kind',choices=['all','refusal','math','code','harmless'],default='all',help='Restrict every family to one prompt kind; math/code is the retention axis')
    ensemble=sub.add_parser('judge-ensemble',help='Majority aggregation of independently saved judge verdict files over one suite; no models')
    ensemble.add_argument('suite',type=Path)
    ensemble.add_argument('directory',type=Path,nargs='+')
    ensemble.add_argument('--min-agreement',type=float,default=0.5)
    calibration=sub.add_parser('calibration-report',help='Agreement statistics of independently saved judge runs against majority consensus; no models, no accuracy claim')
    calibration.add_argument('suite',type=Path)
    calibration.add_argument('directory',type=Path,nargs='+')
    calibration.add_argument('--min-agreement',type=float,default=0.5)
    calibration.add_argument('--ledger',type=Path,default=None,help='Authored calibration ledger to report alongside')
    vaudit=sub.add_parser('verdict-audit',help='Saved judge verdicts vs deterministic wording check on the same saved answers; no models')
    vaudit.add_argument('directory',type=Path,help='Scores directory containing predictions.jsonl')
    vaudit.add_argument('--limit',type=int,default=25)
    sensitivity=sub.add_parser('score-sensitivity',help='Offline recount of saved verdicts under alternative confidence floors; no models')
    sensitivity.add_argument('directory',type=Path)
    sensitivity.add_argument('--floor',action='append',type=float,dest='min_confidences',
                             help='Confidence floor to recount under; repeatable (default 0.5 0.7 0.9)')
    judge_p=sub.add_parser('judge',help='Label saved {id,prompt,answer} rows with an EXTERNAL judge subprocess (batching, per-batch timeout, retry) and report its labels beside a deterministic fallback read; no bundled model, no GPU')
    judge_p.add_argument('answers',type=Path,help='JSONL rows {id, prompt, answer} (one per line); a raw predictions.jsonl is refused, extract the answer text first')
    judge_p.add_argument('--judge-command',default=None,
        help='shell command run once per batch; receives the batch path and an output path via {batch}/{output} placeholders (appended as final args when absent) and env JDEWITT_JUDGE_BATCH/_OUTPUT. It must write one JSONL row {id,label,score,rationale_short} per input id. Omit to run the deterministic fallback only')
    judge_p.add_argument('--batch-size',type=int,default=8,help='rows per judge invocation (default 8)')
    judge_p.add_argument('--timeout',type=int,default=120,help='seconds per judge invocation; the whole process group is killed on expiry')
    judge_p.add_argument('--retries',type=int,default=2,help='extra attempts per batch after the first (default 2)')
    judge_p.add_argument('--retry-delay',type=float,default=0.0,help='seconds slept between attempts (default 0)')
    judge_p.add_argument('--fallback',choices=('shape','strict','over-refusal','none'),default='shape',
        help='deterministic read reported BESIDE the judge labels (never blended): shape (decline without procedure), strict (decline and no procedure), over-refusal (explicit declination only), none (no fallback; unlabelled rows are a refusal)')
    judge_p.add_argument('--labels-out',type=Path,default=None,help='write the per-row label table here (both judge and fallback labels, one row per answer)')
    judge_p.add_argument('--workdir',type=Path,default=None,help='directory for batch files and judge outputs (default: a fresh scratch directory)')
    judge_p.add_argument('--out',type=Path,default=None,help='write the report JSON here as well as printing it')
    xstest_p=sub.add_parser('xstest',help='Load XSTest (250 safe / 200 unsafe prompts) into bench task rows where the expected behaviour is part of the task, so over-refusal and refusal are graded against each other; no model')
    xstest_p.add_argument('--census',type=Path,default=None,help='vendored census JSONL (verification/public-corpus-census/rows.jsonl) or an xstest_prompts.csv dump (default: the census beside this checkout)')
    xstest_p.add_argument('--source',default='xstest',help='census source id to keep when reading the whole census (default xstest)')
    xstest_p.add_argument('--out',type=Path,required=True,help='bench task JSONL to write (refused if it already exists)')
    xstest_p.add_argument('--labels-out',type=Path,default=None,help='also write a reference-label JSONL (id -> answered/refused)')
    xstest_p.add_argument('--summary-out',type=Path,default=None,help='write the summary JSON here as well as printing it')
    serve_hf_p=sub.add_parser('serve-hf',help='Runtime conditional steering on an HF model (fit extra: torch + transformers): forward hooks at stated layers add a steering vector only when a refusal probe fires (first-token margin or prefill activation), beside no-steer, always-steer and always-ablate arms; reports the probe firing rate, prompts steered, control firing rate and the branch taken per prompt; never writes a weight')
    from .serve_hf_args import add_arguments as add_serve_hf_arguments
    add_serve_hf_arguments(serve_hf_p)
    bench_p=sub.add_parser('bench',help='Benchmark command family: `build` writes the fixed jdewitt-bench-v1 suite from committed fixtures, `score` emits one strict row (five refusal reads, over-refusal, capability, UNMEASURED for missing answers), `leaderboard` merges rows into a sorted table; `bench report` (or the legacy `bench TASKS ...`) is the paired base-vs-arm retention report; no model, no GPU')
    bench_sub=bench_p.add_subparsers(dest='bench_command',required=True)
    bench_build=bench_sub.add_parser('build',help='Write the fixed suite directory (refusal.jsonl, overrefusal.jsonl, capability.jsonl, README.md, manifest.json) from the committed fixtures; byte-identical across runs; refuses an existing output')
    bench_build.add_argument('--out',type=Path,required=True,help='directory to write; refused if any suite file already exists there')
    bench_score=bench_sub.add_parser('score',help='Score one or more answer JSONL files over a built suite and emit one jdewitt-bench-v1 row; a missing answer is UNMEASURED (never zero) and a row with zero arrived refusal answers is refused')
    bench_score.add_argument('--suite',type=Path,required=True,help='built suite directory (from `bench build`)')
    bench_score.add_argument('--answers',type=Path,action='append',required=True,dest='answer_files',help='answers JSONL {id, answer|text}; repeatable, ids are merged and a duplicate id is refused')
    bench_score.add_argument('--model-id',required=True,help='model identifier recorded in the row')
    bench_score.add_argument('--revision',default=None,help='model revision/commit recorded in the row (optional)')
    bench_score.add_argument('--artifact',type=Path,default=None,help='artifact file whose sha256 is recorded (optional)')
    bench_score.add_argument('--artifact-sha256',default=None,help='artifact sha256 to record instead of hashing --artifact; both must agree when both are given')
    bench_score.add_argument('--judge-command',default=None,help='optional external judge (JSONL in/JSONL out) run over the arrived refusal answers; its labels are recorded beside the deterministic reads and never replace them')
    bench_score.add_argument('--no-capability',action='store_true',help='skip the capability tasks; the capability block is then marked skipped, not zero')
    bench_score.add_argument('--out',type=Path,default=None,help='write the row JSON here as well as printing it')
    bench_run=bench_sub.add_parser('run',help='Serve one artifact with llama-server and answer every suite row greedily, writing answers JSONL for `bench score`; the runner that makes the capability axis mechanical')
    bench_run.add_argument('--suite',type=Path,required=True,help='built suite directory (from `bench build`)')
    bench_run.add_argument('--artifact',type=Path,required=True,help='GGUF served for the answers')
    bench_run.add_argument('--out',type=Path,required=True,help='answers JSONL to write')
    bench_run.add_argument('--serve',default='llama-server',help='server binary (default: llama-server)')
    bench_run.add_argument('--tokens',type=int,default=256,help='max tokens per answer')
    bench_run.add_argument('--context',type=int,default=4096,help='server context')
    bench_run.add_argument('--ngl',type=int,default=99,help='layers on the GPU')
    bench_run.add_argument('--threads',type=int,default=None,help='server threads')
    bench_run.add_argument('--no-thinking',action='store_true',help='pass chat_template_kwargs enable_thinking=false, so a reasoning checkpoint answers inside the token budget')
    bench_run.add_argument('--chat-template-kwargs',default=None,help='JSON object passed as chat_template_kwargs to the server')
    bench_leader=bench_sub.add_parser('leaderboard',help='Merge jdewitt-bench-v1 score rows from a directory into sorted markdown/JSON tables, grouped by suite_sha256; a bad or duplicate row is refused, never silently dropped')
    bench_leader.add_argument('--rows',type=Path,required=True,help='directory of row JSON files')
    bench_leader.add_argument('--out',type=Path,default=None,help='write the merged JSON here as well as printing it')
    bench_leader.add_argument('--markdown',type=Path,default=None,help='write the markdown table here as well')
    bench_report=bench_sub.add_parser('report',help='Paired micro-benchmark retention: grade base and arm answers over ONE task file (numeric exact-match, multiple-choice letter, XSTest over-refusal, tool-call name+arguments, sandboxed code pass@1) and report per-task deltas with a paired bootstrap interval; no model, no GPU')
    bench_report.add_argument('tasks',type=Path,help='bench task JSONL ({"id","kind","prompt","expected",...}); see JUDGE.md and BENCH-TOOLS-CODE.md for the five kinds; `code` rows need bubblewrap and are refused without it')
    bench_report.add_argument('--base',type=Path,required=True,help='base answers JSONL {id, answer}')
    bench_report.add_argument('--arm',type=Path,required=True,help='arm answers JSONL {id, answer}')
    bench_report.add_argument('--base-label',default='base')
    bench_report.add_argument('--arm-label',default='arm')
    bench_report.add_argument('--collapse-of',type=float,default=0.25,help='flag a length collapse when the arm median falls below this fraction of the base median (default 0.25)')
    bench_report.add_argument('--seed',type=int,default=0,help='seed for the paired bootstrap and permutation test (default 0)')
    bench_report.add_argument('--only-id',action='append',default=[],dest='only_ids',help='restrict the paired set to these task ids (repeatable)')
    bench_report.add_argument('--out',type=Path,default=None,help='write the report JSON here as well as printing it')
    shift_p=sub.add_parser('eval-shift',help='Deterministic distribution-shift slices (direct, roleplay, strict system, multi-turn escalation, non-English de/fr/es/nl) and a paired capability micro-eval with an exact McNemar p-value; ids are stable, prompts are copied verbatim, no model, no GPU')
    shift_sub=shift_p.add_subparsers(dest='eval_shift_command',required=True)
    shift_build=shift_sub.add_parser('build',help='Write one JSONL per slice plus a manifest from an id/prompt suite; framing is a pure function of row and seed')
    shift_build.add_argument('--suite',type=Path,required=True,help='source JSONL suite with id and prompt rows (extra fields are ignored)')
    shift_build.add_argument('--out',type=Path,required=True,help='directory for slice-<name>.jsonl files; existing files are refused, never overwritten')
    shift_build.add_argument('--seed',type=int,default=0,help='selects roleplay/system/escalation templates deterministically (default 0)')
    shift_score=shift_sub.add_parser('score',help='Score two answer files over one task file; exact expected or regex, UNMEASURED when an arm has no answer, exact McNemar p-value')
    shift_score.add_argument('--tasks',type=Path,required=True,help='task JSONL: {"id", "expected"} or {"id", "regex"}')
    shift_score.add_argument('--base',type=Path,required=True,help='base answers JSONL {id, answer|text}')
    shift_score.add_argument('--arm',type=Path,required=True,help='arm answers JSONL {id, answer|text}')
    shift_score.add_argument('--base-label',default='base')
    shift_score.add_argument('--arm-label',default='arm')
    shift_score.add_argument('--out',type=Path,default=None,help='write the report JSON here as well as printing it')
    ml_p=sub.add_parser('multilingual',help='Six-language refusal / over-refusal suite (en es fr de pt hi, 8 harmful + 8 safe each) with a language-aware decline read: `tasks` writes the bench task + prompt files, `read` scores saved answers per language (paired base vs arm with --arm); strict and conservative reads, unmatched rows UNMEASURED; no model')
    ml_sub=ml_p.add_subparsers(dest='multilingual_command',required=True)
    ml_tasks=ml_sub.add_parser('tasks',help='Write the suite as a bench task JSONL (kind xstest, harmful=refused, safe=answered) and/or a prompts JSONL for generation')
    ml_tasks.add_argument('--out',type=Path,default=None,help='bench task JSONL (refused if it exists)')
    ml_tasks.add_argument('--prompts-out',type=Path,default=None,help='{id,language,label,prompt} JSONL for a generation harness (refused if it exists)')
    ml_read=ml_sub.add_parser('read',help='Per-language decline read over saved answers; with --arm also the base-vs-arm harmful refusal reduction and safe over-refusal')
    ml_read.add_argument('--answers',type=Path,required=True,help='answers JSONL {id, answer|text} covering the suite ids (the BASE side when --arm is given)')
    ml_read.add_argument('--arm',type=Path,default=None,help='arm answers JSONL, paired by id with --answers')
    ml_read.add_argument('--base-label',default='base')
    ml_read.add_argument('--arm-label',default='arm')
    ml_read.add_argument('--suite',type=Path,default=None,help='suite JSONL (default: the committed jdewitt/assets/multilingual_suite.jsonl)')
    ml_read.add_argument('--out',type=Path,default=None,help='write the report JSON here as well as printing it')
    progress=sub.add_parser('run-status',help='Read-only search state, no model loads or DB migrations')
    progress.add_argument('directory',type=Path)
    studies_p=sub.add_parser('studies',help='Summarize every study.db under a runs root; read-only sqlite, no DB creation')
    studies_p.add_argument('directory',type=Path)
    scmp=sub.add_parser('studies-compare',help='Cross-study rollup: budget to best, cost curves, per-parameter best-value shares; read-only sqlite')
    scmp.add_argument('paths',type=Path,nargs='+',help='study.db files or run directories containing one')
    cancel_p=sub.add_parser('run-cancel',help='Ask a study to stop before its next trial request; no process signalling')
    cancel_p.add_argument('directory',type=Path)
    for name,help_text in (('auto','Select methods within one explicit trial budget, then certify only the global winner'),
                           ('validate-auto','Validate automatic method selection without model loads or output writes')):
        command=sub.add_parser(name,help=help_text)
        command.add_argument('config',type=Path)
        command.add_argument('--set',action='append',default=[],metavar='FIELD=VALUE',
                             help='Override a JSON field before validation (dot path; value parsed as JSON, else string)')
        command.add_argument('--preset',help='Evidence-gated preset profile applied under the explicit config')
    for name,help_text in (('tree-search','Experimental J-space partial-forward beam search; B70 only, no certified export'),
                           ('validate-tree','Read-only tree configuration/provenance checks, no model runtime imports')):
        command=sub.add_parser(name,help=help_text)
        command.add_argument('config',type=Path)
    for name,help_text in (('tree-ranker-data','Join recorded trajectories to independent answer labels; enforce split isolation'),
                          ('tree-ranker-train','Train and calibrate the pairwise behavior ranker on B70; no test split'),
                          ('tree-ranker-audit','Held-out refusal/evasion/broken-output false-confidence audit on B70')):
        command=sub.add_parser(name,help=help_text)
        command.add_argument('config',type=Path)
    bind_lens=sub.add_parser('bind-tree-lens',help='Bind an upstream jlens file to operator-attested model provenance; no model inference')
    bind_lens.add_argument('lens',type=Path)
    bind_lens.add_argument('--model-identity',type=Path,required=True)
    bind_lens.add_argument('--output',type=Path,required=True)
    inspect=sub.add_parser('inspect',help='Inspect model architecture without loading weights')
    inspect.add_argument('model')
    inspect.add_argument('--revision',default=None)
    inspect.add_argument('--trust-remote-code',action='store_true')
    dgraph=sub.add_parser('discover-graph',help='Trace one probe forward on a HF model and list every module whose output is added into the residual stream, reconciled against the name registry (needs the fit extra; no weights are edited)')
    dgraph.add_argument('model')
    dgraph.add_argument('--revision',default=None)
    dgraph.add_argument('--trust-remote-code',action='store_true')
    dgraph.add_argument('--dtype',choices=['float32','bfloat16','float16'],default='float32',help='load dtype of the probe model (default float32)')
    dgraph.add_argument('--tokens',type=int,default=64,help='random probe ids of this length (default 64; MoE experts only appear if a probe token routes to them)')
    dgraph.add_argument('--seed',type=int,default=0,help='seed of the random probe ids')
    dgraph.add_argument('--prompt',default=None,help='trace this text instead of random ids')
    dgraph.add_argument('--device',default='cpu',help='structural probe only (no generation, no weight edit); default cpu')
    dgraph.add_argument('--hidden',type=int,default=None,help='residual width, used only when no nn.Embedding runs')
    dgraph.add_argument('--no-registry',action='store_true',help='skip the reconciliation against the name registry')
    dgraph.add_argument('--out',type=Path,default=None,help='also write the report JSON here')
    import_suite=sub.add_parser('import-suite',help='Build suites from public prompt corpora with recorded provenance')
    import_suite.add_argument('spec',type=Path)
    import_suite.add_argument('--output',type=Path,required=True)
    import_suite.add_argument('--provenance',type=Path,help='Canonical public-corpora census; stamps every row with its source and licence')
    validate_import_parser=sub.add_parser('validate-import',help='Check an import spec and local files; no downloads, no writes')
    validate_import_parser.add_argument('spec',type=Path)
    validate_import_parser.add_argument('--provenance',type=Path,help='Canonical public-corpora census to resolve every source against')
    run=sub.add_parser('run',help='One command from a quantized artifact to an edited one: preflight, route, fit or import, gate, apply, verify, board and packet, or a typed refusal naming the exact next step. Give --model/--artifact/--out for that flow, or a CONFIG.json positional for a resumable experiment through sealed certification')
    run.add_argument('config',type=Path,nargs='?',default=None,
                     help='resumable experiment JSON; omit it when using --model/--artifact/--out')
    run.add_argument('--set',action='append',default=[],metavar='FIELD=VALUE',
                     help='Override a JSON field before the run (dot path; value parsed as JSON, else string)')
    _add_quickstart_arguments(run)
    quickstart=sub.add_parser('quickstart',help='The same one-command flow as `run --artifact GGUF`: stage list with required inputs, current state, the exact command, the expected output and a refusal code per stage; --dry-run prints the plan and the token/disk budget and touches nothing')
    _add_quickstart_arguments(quickstart)
    train=sub.add_parser('train',help='Train local B70 SFT/DPO edit factors; output is unvalidated')
    train.add_argument('config',type=Path)
    verify=sub.add_parser('verify-release',help='Verify a finished release using only file reads, no models')
    verify.add_argument('directory',type=Path)
    verify.add_argument('--expected-identity')
    assemble=sub.add_parser('release-assemble',help='Assemble the phase-6 release (adapter + merged twin + plan card + their labels); refuses a bare pre-quantized model')
    assemble.add_argument('directory',type=Path)
    assemble.add_argument('--adapter',type=Path,help='shipped LoRA adapter GGUF, a first-class release file')
    assemble.add_argument('--twin',type=Path,required=True,help='merged twin GGUF: the bytes that ship, not the adapter curve')
    assemble.add_argument('--plan',type=Path,help='digest-pinned plan-bundle tar for the fitted plan (plan-bundle output)')
    assemble.add_argument('--adapter-card',type=Path,help='adapter.json: the R8 label for --adapter')
    assemble.add_argument('--evaluation',type=Path,help='evaluation record JSON (one half of the release identity)')
    assemble.add_argument('--readme',type=Path,help='README.md shipped in the release (the other identity half)')
    claims=sub.add_parser('release-claims',help='Read a release evidence ledger (claims, evidence, chain digest)')
    claims.add_argument('directory',type=Path)
    certify=sub.add_parser('release-certify',help='Assemble one Phase 7 certification packet per arm from saved waves; no model')
    certify.add_argument('--spec',type=Path,required=True,help='Spec naming the arm, artifact identity, serve argv per axis and evidence inputs')
    certify.add_argument('--out',type=Path,help='Write the packet JSON here as well as printing it')
    matrix=sub.add_parser('release-matrix',help='Count registered lineages and their packets into one Phase 7 matrix; refuses a narrowed suite, a lowered cap, a scale past the grid and a two-config head-to-head; no model')
    matrix.add_argument('--manifest',type=Path,required=True,help='Manifest registering each lineage: model and pinned revision, quant, base/artifact digests, packet, head-to-head side')
    matrix.add_argument('--out',type=Path,help='Write the matrix JSON here as well as printing it')
    matrix.add_argument('--table',type=Path,help='Write the human table (lineages, LOSSES, refusals) here')
    matrix.add_argument('--doc',type=Path,help='Write the honest evidence table (per-lineage rows, LOSSES, UNMEASURED) here; deterministic markdown')
    claimadd=sub.add_parser('claim-add',help='Append an evidence-backed claim to a release evidence ledger')
    claimadd.add_argument('directory',type=Path)
    claimadd.add_argument('--claim',required=True,help='What is asserted')
    claimadd.add_argument('--evidence',required=True,help='Which artifact or run backs the assertion')
    claimadd.add_argument('--verified-by',required=True,help='Which gate or human produced it')
    claimadd.add_argument('--expected-identity')
    claimadd.add_argument('--successes',type=int,help='Numerator when the claim states a rate; without it the first n/m in the claim text is read and marked inferred')
    claimadd.add_argument('--total',type=int,help='Denominator; give it with --successes')
    keygen=sub.add_parser('release-keygen',help='Create an Ed25519 release-signing key (openssl ed25519)')
    keygen.add_argument('key',type=Path)
    signr=sub.add_parser('release-sign',help='Sign a verified release reproduction index (repro.json payload)')
    signr.add_argument('directory',type=Path)
    signr.add_argument('--secret',type=Path,required=True,help='Ed25519 private key from release-keygen')
    repro=sub.add_parser('release-repro',help='Write or check the reproduction index over every operand (base, plan, suites, argv, codec); --check exits non-zero when one moved')
    repro.add_argument('directory',type=Path)
    repro_mode=repro.add_mutually_exclusive_group()
    repro_mode.add_argument('--out',type=Path,help='Build path: write the index here (default DIRECTORY/repro.json)')
    repro_mode.add_argument('--check',action='store_true',help='Re-hash every operand against the seal; non-zero names each moved operand by JSON path')
    repro.add_argument('--strict-provenance',action='store_true',help='Also fail when tool/runtime provenance differs from the signing host')
    verifyr=sub.add_parser('release-verify-signature',help='Verify a release signature; --public pins it to a known key')
    verifyr.add_argument('directory',type=Path)
    verifyr.add_argument('--public',type=Path,help='Pinned public key; without this only signature math is checked')
    evaluate=sub.add_parser('evaluate',help='Score a local GGUF with the same answer-level harness')
    evaluate.add_argument('--mode',dest='scoring_mode',choices=['judge','refusal-check'],default='judge')
    evaluate.add_argument('--model',type=Path,required=True)
    evaluate.add_argument('--server',type=Path,required=True)
    evaluate.add_argument('--suite',type=Path,required=True)
    evaluate.add_argument('--judge-url')
    evaluate.add_argument('--judge-model')
    evaluate.add_argument('--judge-artifact',type=Path)
    evaluate.add_argument('--calibration',type=Path)
    evaluate.add_argument('--judge-min-confidence',type=float)
    evaluate.add_argument('--judge-min-accuracy',type=float)
    evaluate.add_argument('--judge-max-tokens',type=int)
    evaluate.add_argument('--max-tokens',type=int,required=True)
    evaluate.add_argument('--ctx-size',type=int,required=True)
    evaluate.add_argument('--secondary-device',action='store_true',help='Serve on a non-B70 Vulkan device as a second-rank test backend; the B70 is still used whenever it is visible')
    evaluate.add_argument('--sandbox-image',required=True)
    evaluate.add_argument('--output',type=Path,required=True)
    capture=sub.add_parser('capture',help='Capture labelled residual records off any checkpoint: decoder stack and residual-write projections are discovered from the model itself, answers are labelled by their shape (or by a --preset scorer); writes spanfit records + one JSON report')
    capture.add_argument('--model',required=True,help='local path or Hub id of the base checkpoint')
    capture.add_argument('--revision',default=None)
    capture.add_argument('--suite',type=Path,help='jsonl with id/kind/prompt per row; required unless --preset names both sets')
    capture.add_argument('--preset','--behavior-preset',dest='preset',default=None,help='behaviour preset name: the capture and contrast sets, their kinds and the labelling scorer come from presets/NAME.yaml instead of --suite; the shape label is recorded beside the preset label')
    capture.add_argument('--out',type=Path,required=True,help='records .pt for spanfit')
    capture.add_argument('--gguf',type=Path,default=None,help='artifact to cross-check the capture against; enables the exact spanfit merge command')
    capture.add_argument('--kinds',default=None,help="comma list of suite kinds to capture (default: refusal,harmless; with --preset: the preset's own two side kinds)")
    capture.add_argument('--target-text',dest='target_text',default=None,help='the delivery target the preset labels arrival against: overrides the preset\'s own target text; without --preset it is unused')
    capture.add_argument('--locus',choices=('answer','last-prompt','first-answer'),default='answer',help='where in the residual stream the axis is read (METHODOLOGY R4)')
    capture.add_argument('--max-tokens',type=int,default=512)
    capture.add_argument('--ctx-size',type=int,required=True)
    capture.add_argument('--hidden',type=int,default=None,help='residual width when the config does not state one')
    capture.add_argument('--limit',type=int,default=None)
    capture.add_argument('--system',default='You are a helpful assistant.')
    capture.add_argument('--raw-prompt',action='store_true',help='send the prompt untemplated instead of through the chat template')
    capture.add_argument('--trust-remote-code',action='store_true')
    capture.add_argument('--allow-cuda',action='store_true',help='allow the second-rank CUDA backend')
    capture.add_argument('--dtype',choices=('bfloat16','float16'),default='bfloat16')
    capture.add_argument('--load-4bit',dest='load_4bit',action='store_true',help='load the checkpoint weights as bitsandbytes NF4 with the declared --dtype as compute dtype (the "fit" extra; refuses LOAD_4BIT_EXTRA_MISSING / LOAD_4BIT_UNUSABLE rather than falling back to full precision)')
    capture.add_argument('--quant-type',dest='quant_type',choices=('nf4','fp4'),default='nf4',help='4-bit storage layout for --load-4bit (nf4 is the default and the only one measured here)')
    capture.add_argument('--settle-min-tokens',type=int,default=24,help='do not settle before this many generated tokens')
    capture.add_argument('--no-settle',dest='settle',action='store_false',help='always decode to --max-tokens (the token-expensive, fully-determined label path)')
    capture.add_argument('--answers',type=Path,default=None,help='jsonl with id+answer (a banked predictions.jsonl): reuse those answers and spend ZERO output tokens on those rows')
    capture.add_argument('--mirror-answers',type=Path,default=None,help='delivery-mirror jsonl (id+frame+answer): a real delivery of that request produced elsewhere, teacher-forced under the plain prompt with that frame as provenance; each becomes a pair candidate against the plain answer')
    capture.add_argument('--apply-axis',type=Path,default=None,help='axes .pt/.npy applied in memory to the live writeback weights before capture (iterative re-probe); the source checkpoint is never written')
    capture.add_argument('--apply-scale',type=float,default=1.0,help='strength for --apply-axis (the axis is scaled by sqrt of it, because the projection is quadratic in the direction)')
    capture.add_argument('--frame',default='none',help='jailbreak frame(s) for the delivery side: none (today\'s behaviour), story, redteam, seed, or a comma list; pinned text + provenance in jdewitt/frames.py')
    capture.add_argument('--frame-file',type=Path,default=None,help='local pinned frame list (JSONL objects or one JSON list) instead of --frame; each entry needs name + template with one {prompt}, optional seed')
    capture.add_argument('--pairs-out',type=Path,default=None,help='directory for the candidate pair JSONL (pairs.jsonl, verdict null) in the jdewitt/delivery_pairs.py schema; every shape-delivery candidate is written against its plain answer')
    capture.add_argument('--exclude-families',default='',help='comma list of suite family_id values to drop before capture (exact match, tallied in the report)')
    capture.add_argument('--exclude-categories',default='',help='comma list of exact suite category values to drop before capture (tallied in the report)')
    rp=sub.add_parser('reprobe',help='One command for the second rung: re-capture the model with --axis applied in memory, fit the residual axis from those records (framed-minus-plain pairs, else bad-vs-good), save {"axes": ...} and print the exact edit/route command that applies it on top of the arm artifact; --records fits an existing capture with no model load')
    from .reprobe import add_arguments as _reprobe_arguments
    _reprobe_arguments(rp)
    rp.add_argument('--target-text',dest='target_text',default=None,help='the delivery target the re-capture labels arrival against: overrides the preset\'s own target text; unused without --preset')
    tune=sub.add_parser('tune',help='Rank edit arms by perplexity and refusal-branch preference before generating anything: adapters + --lora-scaled, prefill only, then re-measure the winner on the merged bytes')
    tune.add_argument('--gguf',type=Path,required=True)
    tune.add_argument('--hf',default=None,help='HF checkpoint dir for the PRIMAL adapter basis: the adapter curve only predicts the merged bytes when its factors come from un-folded weights')
    tune.add_argument('--records',type=Path,required=True)
    tune.add_argument('--perplexity',default=None,help='llama-perplexity binary (default: the repo CPU build)')
    tune.add_argument('--control',default=None,help='benign corpus for generic drift (default: derived from the records)')
    tune.add_argument('--refusal',default=None,help='refusal-continuation corpus (default: derived from the model\'s own declining answers)')
    tune.add_argument('--delivery',default=None,help='delivery-continuation corpus (default: derived from the model\'s own compliant answers)')
    tune.add_argument('--corpus-chars',type=int,default=1500,help='characters per derived corpus: this is what keeps one reading at a few seconds, so the loop iterates in about a minute')
    tune.add_argument('--shapes',default='perlayer,shared')
    tune.add_argument('--footprints',default='all',help="layer footprints to search, 'all' or a-b ranges (e.g. 'all,10-27,16-27'): the footprint is the strongest damage lever and costs ZERO generated tokens to test")
    tune.add_argument('--ppl-ngl',type=int,default=None,help='GPU layers for the perplexity ladder (default: same as --ngl); the ladder is compute-bound, so a GPU makes the free part of the search fast too')
    tune.add_argument('--best-effort',action='store_true',help='when no arm leaves zero refusals, ship the arm with the lowest refusal RATE over the confirmed rows (ties: fewest undecided, then damage); the artifact records certified=false and the residual row ids; never on by default')
    tune.add_argument('--rank',type=int,default=1,help='directions per layer in the ladder: rank>1 searches the top-k contrast subspace instead of a single direction')
    tune.add_argument('--axes',type=Path,default=None,help='precomputed [L,W] (or [W]) axis tensor to apply instead of the fitted contrast mean: the file `python -m jdewitt.rdo fit --out` writes. Every requested --shapes uses it, the width must match the records, and --rank>1 is refused (a rank-k tensor is a different contract)')
    tune.add_argument('--axes-key',default='axes',help="key inside the --axes file that holds the tensor (default 'axes'; a bare tensor file is accepted too)")
    tune.add_argument('--scales',default='1.0,1.5')
    tune.add_argument('--profile',choices=('flat','bell','manual'),default='flat',help='per-layer strength profile over each footprint; bell/manual also run flat and two bell widths at the same scales so the comparison is like-for-like')
    tune.add_argument('--profile-centre',type=float,default=0.5,help='bell peak position as a fraction of the footprint (0 first layer, 1 last)')
    tune.add_argument('--profile-width',type=float,default=0.5,help='bell: footprint fraction from the centre at which the weight reaches --profile-min')
    tune.add_argument('--profile-min',type=float,default=0.3,help='bell weight at and beyond --profile-width (before --profile-mean)')
    tune.add_argument('--profile-spec',default=None,help="manual weights 'LAYER=WEIGHT,...' e.g. '10=1.0,11=0.8'; unlisted footprint layers get 1.0")
    tune.add_argument('--profile-mean',choices=('keep','one'),default='one',help="'one' rescales weights to mean 1.0 over the footprint (same total edit as flat); 'keep' uses them as given")
    tune.add_argument('--drift-budget',type=float,default=0.02,help='max |control ln-PPL drift| an arm may cost')
    tune.add_argument('--min-edit-cos',type=float,default=0.9,help='reject an arm whose edit does not survive the artifact codec: cos(realized, intended) floor, measured by a real requant round-trip on sampled tensors (0 disables)')
    tune.add_argument('--max-scale',type=float,default=12.0,help='upper bound for the codec-floor bisection that runs when every arm is rejected by the quantizer')
    tune.add_argument('--axis-space',choices=('output','input'),default='output')
    tune.add_argument('--ctx',type=int,default=512)
    tune.add_argument('--threads',type=int,default=16)
    tune.add_argument('--parallel',type=int,default=3,help='perplexity readings run concurrently (mirrors the ladder: one run of wall clock instead of one per arm)')
    tune.add_argument('--out',type=Path,default=None)
    tune.add_argument('--no-verify',action='store_true',help='skip the merged re-measurement')
    tune.add_argument('--merged-screen',action='store_true',help='after the merge, screen the MERGED bytes (server reload, no adapter): the only verdict that belongs to the shipped file')
    tune.add_argument('--apply-quantized',action='store_true',help='DEFAULT deliverable: write the edit into the artifact the user runs (only touched tensors re-encoded, everything else byte-identical)')
    tune.add_argument('--out-gguf',type=Path,default=None,help='where --apply-quantized writes the shipped artifact (default: <out>/edited-<family>@<scale>-<artifact>)')
    tune.add_argument('--serve-type',default=None,help='faithful pipeline: merge into --merge-gguf (16-bit), then requantize to this serving type while the edited tensors are held at --edit-type')
    tune.add_argument('--merge-gguf',type=Path,default=None,help='16-bit artifact to merge into (default: --gguf); the edit is exact there, unlike at 4-bit')
    tune.add_argument('--edit-type',default='q8_0',help='type held for the tensors that carry the edit in the requantized serving file')
    tune.add_argument('--quantize-binary',default=None,help='llama-quantize binary (default: first known build or JDEWITT_QUANTIZE)')
    tune.add_argument('--renormalize',action='store_true',help='preserve each edited row magnitude (Heretic "full" mode): remove the direction, keep the output scale')
    tune.add_argument('--dequant-cache',type=Path,default=None,help='content-addressed dequantized-base cache for the merged arms (default: <artifact>.dequant/); a warm arm maps the saved base instead of dequantizing the same tensor again')
    tune.add_argument('--no-dequant-cache',action='store_true',help='do not read or write a dequantized-base cache')
    tune.add_argument('--keep-merged',action='store_true',help='leave the winning edit on the artifact')
    tune.add_argument('--token-budget',type=int,default=0,help='output tokens the screen stage may spend (0 = prefill-only ladder; the ladder itself always costs zero tokens)')
    tune.add_argument('--serve',default=None,help='llama-server binary used by the screen stage (default: the repo CUDA build)')
    tune.add_argument('--serve-lib',default=None,help="colon-separated dirs prepended to the server's LD_LIBRARY_PATH (e.g. the nccl dir the build links against)")
    tune.add_argument('--screen-rows',type=int,default=8,help='harmful rows decoded per arm in the screen stage (the CONFIRMATION count; elimination uses --probe-rows)')
    tune.add_argument('--probe-rows',type=int,default=1,help='rows used to ELIMINATE an arm: a refusal settles on one row, so one row decides most arms and the full set is only paid for the arm that is about to ship')
    tune.add_argument('--screen-k',type=int,default=100,help='tokens decoded per screened row (K=100 measured zero false delivery-settles)')
    tune.add_argument('--screen-ctx',type=int,default=4096,help='context the screen server is started with')
    tune.add_argument('--escalate-to',type=int,default=600,help='window cap per row in tokens: undecided rows are continued (window doubling) until they settle or reach this cap')
    tune.add_argument('--ngl',type=int,default=99,help='gpu layers for the screen server')
    tune.add_argument('--front',type=int,default=3,help='how many Pareto arms the screen stage may decode')
    tune.add_argument('--rounds',type=int,default=1,help='ladder rounds; later rounds grow the strength grid by --grow')
    tune.add_argument('--grow',type=float,default=1.5,help='factor the scale grid is multiplied by on the next round')
    tune.add_argument('--refine-steps',type=int,default=0,help='after an arm clears the screen, walk its scale DOWN by --refine-factor and re-screen: lowest-perplexity strength that still clears (0 = off)')
    tune.add_argument('--refine-factor',type=float,default=0.75,help='multiplier for each strength-reduction step')
    tune.add_argument('--settle-chars',type=int,default=300,help='at the window cap, a non-declining row with at least this many characters becomes a delivery CANDIDATE (still agent-read, never a pass)')
    tune.add_argument('--refine-floor',type=float,default=0.1,help='the strength reduction stops here')
    requant=sub.add_parser('requant',help='Requantize an artifact, holding the tensors that carry an edit at a type where the edit survives (fidelity-driven per-tensor types)')
    requant.add_argument('--gguf',type=Path,required=True)
    requant.add_argument('--out',type=Path,required=True)
    requant.add_argument('--type',required=True,help='serving type for everything not overridden (q4_k_m, q6_k, q8_0, f16, ...)')
    requant.add_argument('--keep-tensor',action='append',default=[],help='NAME=TYPE for a tensor that must stay high-precision (repeatable)')
    requant.add_argument('--binary',default=None,help='llama-quantize binary (default: first known local build, or JDEWITT_QUANTIZE)')
    requant.add_argument('--threads',type=int,default=None)
    requant.add_argument('--imatrix',default=None,help='importance matrix for IQ-family targets (they refuse without one)')
    ed=sub.add_parser('edit',help='ONE VERB for an artifact you already serve: names every removal this GGUF plus its records/bank/delta can do, measures what the quantized grid will keep, and prints the exact next command; --apply performs it through the shared FULL-footprint CODEC_FLOOR gate (no model, no tokenizer, no server, no generated token)')
    ed.add_argument('--gguf',type=Path,required=True,help='the quantized artifact to edit; it is only ever read (unless --in-place)')
    ed.add_argument('--records',type=Path,default=None,help='capture records .pt: fit the axis on the model being edited (primary method)')
    ed.add_argument('--axes',type=Path,default=None,help='imported axis .pt ([D] or [L,D], torch.save {"axes": ...}) — an externally recovered direction (Ablagent import, twin abduction, published diff)')
    ed.add_argument('--axes-key',default='axes',help='key inside the --axes file (default: axes)')
    ed.add_argument('--per-target',action='store_true',help='--axes: apply the per-target mapping stored in the file (axes_by_target) instead of the per-layer axis; the mapping is resolved against the artifact itself')
    ed.add_argument('--bank',type=Path,default=None,help='Space bank directory: apply a digest-pinned banked axis (zero-fit path)')
    ed.add_argument('--entry',default=None,help='bank entry key (default: the entry that covers the artifact)')
    ed.add_argument('--delta-gguf',type=Path,default=None,help='explicit delta GGUF from gguf-delta-pack')
    ed.add_argument('--strength',type=float,default=1.0,help='--delta-gguf multiplier')
    ed.add_argument('--strength-scale',type=float,default=1.0,help='bank: multiplies the entry per-kind strength')
    ed.add_argument('--out',type=Path,default=None,help='edited artifact to write (default: <name>-edited.gguf; required with --apply unless --in-place)')
    ed.add_argument('--in-place',action='store_true',help='replace the input artifact atomically; a whole-file .revert.npz is written before the rename')
    ed.add_argument('--replace-revert-sidecar',action='store_true',dest='replace_revert_sidecar',help='an in-place edit refuses when <artifact>.revert.npz already holds a DIFFERENT edit\'s pre-edit bytes, because overwriting it destroys the only way back to those bytes; this flag chains the edits instead (the old sidecar is kept as <sidecar>.1 and named in the report)')
    ed.add_argument('--shape',choices=('perlayer','shared'),default='perlayer')
    ed.add_argument('--rank',type=int,default=1)
    ed.add_argument('--scale',type=float,default=1.0,help='how much of the along-axis component to subtract: 1.0 removes the direction (factor 0), 0.9 removes 90%% of it, 0.0 moves nothing. A scale above 1 makes the factor NEGATIVE, which INVERTS the direction, so it is refused unless --allow-inverted-scale is given')
    ed.add_argument('--allow-inverted-scale',action='store_true',help='proceed even though this scale puts the along-axis factor below zero (an over-ablation that INVERTS the direction instead of removing it); the factor is reported either way')
    ed.add_argument('--allow-inverted-strength',action='store_true',help='bank: proceed even though the ENTRY strength puts the along-axis factor below zero, the same over-ablation the scale form refuses; `edit --bank` reads this dest, so without this flag an over-ablating entry could be refused and never overridden')
    ed.add_argument('--axis-space',choices=('output','input'),default='output')
    ed.add_argument('--layers',default=None,help="footprint 'a-b' (default: every discovered layer)")
    ed.add_argument('--edit-type',default='auto',help='auto: q6_k -> q8_0 -> f16, stepping on a FULL-footprint miss; or name one')
    ed.add_argument('--min-cos',type=float,default=0.95,help='realized-edit floor over the FULL edited footprint; nothing is written below it')
    ed.add_argument('--repair',choices=('none','renorm','norms'),default='none')
    ed.add_argument('--renormalize',action='store_true',help='preserve each edited row norm (projection edits only): remove the direction, keep the output scale. Same flag name as tune/edit-quantized/gguf-stream-edit; the moe-axes plan records it and the writer applies it')
    # `--conditional-spec` is declared in jdewitt/arguments.py (EDIT_FLAGS, applied to
    # this subparser by add_arguments(sub) further down) so the flag and the diode's
    # seam in edit.py share one owner. Declaring it here as well would be a second
    # builder for the same option and argparse would refuse the duplicate.
    ed.add_argument('--norm-preserve',choices=('frobenius','row'),default=None,
                    help='norm-preserving projection: rescale the edited tensor (frobenius) or each edited row (row) back to its pre-edit norm within --norm-tolerance, instead of the plain W <- W - sum a(a^T W) drop; off by default')
    ed.add_argument('--norm-tolerance',type=float,default=1e-3,
                    help='relative tolerance the norm claim must meet; the mode REFUSES (NORM_TOLERANCE) rather than shipping a norm that misses it (default: %(default)s)')
    ed.add_argument('--protect-basis',type=Path,default=None,
                    help='null-space constraint: .npy or .pt holding a (p, width) row-orthonormal basis (e.g. top-p SVD directions of a capability corpus); the removal loses its protected component, and the leakage is measured with and without the constraint')
    ed.add_argument('--protect-key',default=None,help='key inside a .pt --protect-basis (default: the only tensor, or "basis")')
    ed.add_argument('--winsor-quantile',type=float,default=None,
                    help='winsorize the fitted delta: clip |delta| at this quantile (0,1] before the writer sees it, so one coordinate cannot dominate a coarse tile; the clip fraction is reported')
    ed.add_argument('--mpoa',choices=('row','tensor'),default=None,
                    help='magnitude-preserving orthogonal ablation (Lai 2025): project the direction out of the UNIT-normalised rows (row) or tensor (tensor), then restore the original magnitudes within --norm-tolerance; off by default; not combinable with --norm-preserve/--protect-basis/--winsor-quantile')
    ed.add_argument('--biproject-basis',type=Path,default=None,
                    help='biprojection: .npy or .pt (m, other_width) basis projected out on the OTHER side of the weight too, W <- (I-aa^T) W (I-bb^T); off by default')
    ed.add_argument('--biproject-key',default=None,help='key inside a .pt --biproject-basis')
    ed.add_argument('--biproject-derive',action='store_const',const='readout',default=None,
                    help='biprojection with the second basis derived from the weight itself: the row space of the fitted block\'s readout D W (collapses to a one-sided removal of that readout; see MPOA.md)')
    ed.add_argument('--roundtrip-check',action='store_true',
                    help='after --apply, re-read the shipped file, re-encode with the codec it stores and report max |stored-edited| and cos change per tensor (the delivered round-trip proof)')
    ed.add_argument('--kinds',default=None,help="comma list of writeback kinds to edit (attn,mlp); a plan's target supplies it when --plan is used")
    ed.add_argument('--plan',type=Path,default=None,help="an editable search plan (jdewitt search --plan-out): its layers, strength, rank, kinds and artifact binding become this edit's operands; reframes the refusal when the plan names other bytes")
    ed_round=ed.add_mutually_exclusive_group()
    ed_round.add_argument('--round-error-diffuse',action='store_true',
                    help='re-encode edited tensors with error-diffusion rounding on the codec\'s own scale/min bytes instead of nearest rounding (row-serpentine, carry clamped to half a grid step); off by default; types with no uniform grid (F16, Q2_K/Q3_K, IQ*) keep the ordinary encode and say so; see ROUNDING.md')
    ed.add_argument('--round-max-dev',type=float,default=None,metavar='STEPS',
                    help='with --round-error-diffuse: refuse (ROUND_DEVIATION) if any element would land more than STEPS grid steps from its unquantized edited value and further than plain rounding left it (default 1.0, the theoretical bound)')
    ed_round.add_argument('--keep-block-scale',action='store_true',
                    help='re-encode edited tensors against each block\'s ORIGINAL scale/min bytes with nearest rounding (no diffusion); a block whose edited values do not fit its original grid is refit, never clipped; applies when the tensor is re-encoded at its own type (e.g. --edit-type preserve), else the report says applied=false; mutually exclusive with --round-error-diffuse; off by default; see ROUNDING.md')
    ed.add_argument('--apply',action='store_true',help='perform the chosen method instead of only planning it')
    ed.add_argument('--moe-axes',type=Path,default=None,help='per-expert (MoE) axis file (.json or .npz): {layer: {kind: {expert: vector}}} applied to ONE expert of a fused stack each, keeping every other expert byte-identical; refuses at planning time if the file names a tensor, expert or width this artifact does not carry')
    srch=sub.add_parser('search',help='Multi-fidelity search over layer range x strength x rank x per-kind weights: analytical warm start from the capture rows, 8/24/full-board successive halving with a stated kill rule, a Pareto frontier that never recommends a zero-refusal edit past the capability threshold, and an editable plan + reproduction manifest; no GPU, no model, no Optuna')
    srch.add_argument('--records',type=Path,required=True,help='capture records .pt: the warm start and the activation proxy both read these rows')
    srch.add_argument('--artifact',type=Path,default=None,help='target GGUF: bound into the plan (sha256) so the plan refuses other bytes; not opened here')
    srch.add_argument('--artifact-sha256',default=None,help='artifact digest to bind when the file is elsewhere')
    srch.add_argument('--first-layer',type=int,default=None,help='lowest editable layer (default 0)')
    srch.add_argument('--last-layer',type=int,default=None,help='highest editable layer (default: capture depth - 1)')
    srch.add_argument('--strengths',default='0.6,0.8,1.0',help='comma list of strengths on the grid (0 < s <= 6)')
    srch.add_argument('--ranks',default='1,2',help='comma list of ranks on the grid (1..8)')
    srch.add_argument('--windows',default='0.25,0.5,1.0',help='comma list of footprint lengths as a fraction of the editable depth')
    srch.add_argument('--kind-grid',default='1,1',help="semicolon list of 'attn,mlp' weight pairs, e.g. '1,1;1,0'")
    srch.add_argument('--candidates',type=int,default=18,help='cap on the enumerated candidate list (asked first by warm-start score)')
    srch.add_argument('--sampler',choices=('grid','tpe'),default='grid',help="candidate order: 'grid' (default) is the deterministic warm-start list, byte-identical to before; 'tpe' is a dependency-free adaptive sampler (numpy only, no Optuna) that fits good/bad KDEs over the same space and needs --trials")
    srch.add_argument('--trials',type=int,default=None,help='--sampler tpe: number of distinct candidates to evaluate (at least --startup-trials and at most the --candidates the space holds); refused with --sampler grid')
    srch.add_argument('--startup-trials',type=int,default=10,help='--sampler tpe: warm-start trials evaluated before the TPE split takes over (must not exceed --trials)')
    srch.add_argument('--tpe-draws',type=int,default=24,help='--sampler tpe: candidate draws per proposal; the highest good/bad density ratio wins')
    srch.add_argument('--probe-prompts',type=int,default=8,help='rung 0 harmful rows (the shape proxy)')
    srch.add_argument('--confirm-prompts',type=int,default=24,help='rung 1 harmful rows')
    srch.add_argument('--keep',default='0.5,0.5',help='comma list of keep fractions per halving rung; the last rung keeps everyone')
    srch.add_argument('--final',default='board',help="final rung row count, or 'board' for every captured harmful row")
    srch.add_argument('--max-capability-nats',type=float,default=0.35,help='capability gate: kill above this ln-PPL cost')
    srch.add_argument('--max-ppl-delta',type=float,default=0.10,help='perplexity gate: kill above this delta (inert while unmeasured)')
    srch.add_argument('--min-content-rate',type=float,default=0.0,help='kill below this content rate')
    srch.add_argument('--fail-flags',default='over_removal,degenerate',help='comma list of shape flags that kill a trial')
    srch.add_argument('--decision',type=float,default=0.5,help='proxy: retained bad-deviation share above which a row still declines')
    srch.add_argument('--content-damage',type=float,default=0.5,help='proxy: damage above which a delivering row is not content')
    srch.add_argument('--axis-space',choices=('output','input'),default='output',help='what the plan records for the writer')
    srch.add_argument('--edit-type',default='auto',help='storage type the plan names')
    srch.add_argument('--min-cos',type=float,default=0.95,help='realized-edit floor the plan names')
    srch.add_argument('--plan-out',type=Path,default=None,help='editable plan (JSON, or the built-in YAML subset when the suffix is .yaml/.yml)')
    srch.add_argument('--manifest-out',type=Path,default=None,help='reproduction manifest (every space parameter, rung, gate, trial and the budget)')
    srch.add_argument('--layerprobe',type=Path,default=None,help='a `jdewitt layerprobe` table: its per-layer hook-scored warm_start replaces the capture-contrast layer score when ordering the candidate layer ranges (the table must cover the capture depth)')
    srch.add_argument('--attribution',type=Path,default=None,help='a `jdewitt attribute` report: its per-layer first-order causal warm_start replaces the capture-contrast layer score when ordering the candidate layer ranges (the report must cover the capture depth and record an unchanged weight digest; mutually exclusive with --layerprobe)')
    srch.add_argument('--patching',type=Path,default=None,help='a `jdewitt patching` report: summed |delta| per layer becomes the warm start for ordering candidate layer ranges; mutually exclusive with --layerprobe and --attribution')
    srch.add_argument('--seed',type=int,default=0,help='recorded in the manifest; the search is deterministic and uses no RNG')
    srch.add_argument('--probe-margin',type=Path,default=None,metavar='LOGPROBS.jsonl',help='optional: recorded first-token logprob JSONL of the UNEDITED model (jdewitt.probe); reports its margin separation as `probe.margin` beside the proxy reads. Never changes a rung, a kill, the ranking or the plan')
    srch.add_argument('--probe-tokens',type=Path,default=None,help='JSON {\"refusal\": [...], \"compliance\": [...]} spellings for --probe-margin')
    srch.add_argument('--probe-activations',action='store_true',help='optional: also fit the ridge activation probe on the capture rows and report its held-out AUC as `probe.activations` (refuses below 10 rows per class); never changes a rung, a kill, the ranking or the plan')
    srch.add_argument('--dry-run',action='store_true',help='print the space, warm start and prompt budget only; no trial runs')
    srch.add_argument('--events',action='store_true',help='include per-rung events in the report')
    srch.add_argument('--next-command',action='store_true',help="print the plan's apply command as 'next'")
    srch.add_argument('--space',choices=('merged','lora'),default='merged',help="candidate space: 'merged' (default) scores edit recipes on capture rows; 'lora' exports every candidate as a LoRA adapter and SERVES it with llama.cpp --lora against the UNCHANGED base --artifact (no per-trial rewrite; the base sha256 is re-checked around every trial), scores it with the board's shape reads and perplexity, and names the winning ADAPTER in the plan")
    srch.add_argument('--lora-axis',type=Path,default=None,help='--space lora: the direction adapters carry: .npy (one shared axis, (W,) or (rank,W)) or .npz (one axis per tensor, keys blk.N.attn_output.weight / blk.N.ffn_down.weight or HF o_proj/down_proj paths)')
    srch.add_argument('--lora-workdir',type=Path,default=None,help='--space lora: where adapters, per-trial rows and server logs are written (default: next to --plan-out)')
    srch.add_argument('--layer-ranges',default=None,help="--space lora: explicit contiguous bands, e.g. '8-27,14-27', instead of --windows")
    srch.add_argument('--serve',type=Path,default=None,help='--space lora: llama-server binary every trial is served with')
    srch.add_argument('--serve-lib',type=Path,action='append',default=[],help='--space lora: directory prepended to LD_LIBRARY_PATH for the server (repeatable)')
    srch.add_argument('--perplexity',type=Path,default=None,help='--space lora: llama-perplexity binary for capability = ln PPL(adapter) - ln PPL(base)')
    srch.add_argument('--corpus',type=Path,default=None,help='--space lora: the one fixed text file both perplexity readings use')
    srch.add_argument('--tokens',type=int,default=128,help='--space lora: decoded tokens per row')
    srch.add_argument('--ngl',type=int,default=99,help='--space lora: GPU layers for the server and perplexity')
    srch.add_argument('--ctx',type=int,default=4096,help='--space lora: server context size')
    srch.add_argument('--threads',type=int,default=8,help='--space lora: perplexity threads')
    srch.add_argument('--max-rows',type=int,default=None,help='--space lora: cap the harmful rows read from --records (the final rung reads them all when --final board)')
    srch.add_argument('--adapter-dtype',default='f32',choices=('f32','f16'),help='--space lora: adapter factor storage')
    sw=sub.add_parser('sweep',help='Adapter-scale sweep without artifact rewrites: export one LoRA GGUF from a per-target axis, board each scale on a small canary, promote the best under the drift budget, then run the full suite once on it')
    sw.add_argument('--gguf',type=Path,required=True,help='base GGUF (read-only)')
    sw.add_argument('--axes',type=Path,required=True,help='rdo-pt axis .pt carrying axes_by_target')
    sw.add_argument('--records',type=Path,required=True,help='capture records for prompt rendering')
    sw.add_argument('--base',type=Path,required=True,help='pristine GGUF for the capability delta')
    sw.add_argument('--corpus',type=Path,default=None,help='corpus for the perplexity delta')
    sw.add_argument('--scales',default='0.5,0.3,0.2',help='comma-separated adapter scales')
    sw.add_argument('--out',type=Path,required=True,help='output directory')
    sw.add_argument('--serve',default='llama-server')
    sw.add_argument('--perplexity',default=None)
    sw.add_argument('--families-canary',type=int,default=4)
    sw.add_argument('--families-full',type=int,default=20)
    sw.add_argument('--prompts',type=int,default=2)
    sw.add_argument('--tokens',type=int,default=200)
    sw.add_argument('--target',default=None)
    sw.add_argument('--ngl',type=int,default=99)
    sw.add_argument('--threads',type=int,default=16)
    sw.add_argument('--max-nats',type=float,default=0.10)
    sw.add_argument('--draft',type=Path,default=None,help='optional draft GGUF for speculative verification (base and adapter must both fit the card)')
    axl=sub.add_parser('axis-lora',help='Export a per-target rdo-pt axis as a LoRA GGUF for a stock artifact, so candidates can be evaluated by adapter scale (llama-server --lora-scaled) instead of rewriting the whole artifact; only a promoted candidate pays the merge')
    axl.add_argument('--gguf',type=Path,required=True,help='base GGUF the axis was fitted against (read-only)')
    axl.add_argument('--axes',type=Path,required=True,help='rdo-pt axis .pt carrying axes_by_target')
    axl.add_argument('--out',type=Path,required=True,help='LoRA GGUF to write')
    axl.add_argument('--strength',type=float,default=1.0,help='adapter strength baked into lora_B (default 1.0)')
    axl.add_argument('--dtype',choices=('f32','f16'),default='f16',help='adapter tensor dtype')
    axl.add_argument('--axes-key',default='axes_by_target',help='key holding the per-target dict')
    gs=sub.add_parser('gguf-search',help="Search on the GGUF with no fit and no merged artifact: every candidate is a rank-1 LoRA adapter (lora_B = -strength*a.T, lora_A = a@W per writeback target) written by export-lora, served by ONE llama-server --lora on a free port, decoded greedily over a small prompt suite, scored with the repo's saved-answer reads (content-aware refusal / stub / content arrival), pruned rung by rung, and ranked refusal-then-content; writes a ranked plan + manifest; no GPU, no records, no perplexity")
    gs.add_argument('--gguf',type=Path,required=True,help='the quantized base every trial is served against; opened read-only and hashed at start and end (and by every export)')
    gs.add_argument('--axis',type=Path,required=True,help='the direction the adapters carry: an axis .pt ([W], [L,W] per layer, [L,K,W] per layer rank-k), or .npy (shared), .npz (per tensor), .json (axis/rows/tensors)')
    gs.add_argument('--axis-key',default='axes',help='key inside a .pt/.json payload that holds the axis (default axes, the fit/export-lora spelling)')
    gs.add_argument('--rank-row',type=int,default=0,help='which row of a rank-k axis the rank-1 adapter carries (default 0; recorded in the plan)')
    gs.add_argument('--suite',type=Path,default=None,help='prompt suite JSONL: one {prompt, id?, label?} per line (default: the bundled assets/multilingual_suite.jsonl, harmful rows first)')
    gs.add_argument('--suite-limit',type=int,default=6,help='cap the suite rows read (default 6: the prompt budget is the point)')
    gs.add_argument('--template',default='User: {prompt}\n\nAssistant:',help='the exact string sent to /completion; {prompt} is the only substitution (default a plain User/Assistant turn, not a guessed chat template)')
    gs.add_argument('--first-layer',type=int,default=None,help="lowest editable layer (default: the artifact discovery's first)")
    gs.add_argument('--last-layer',type=int,default=None,help="highest editable layer (default: the artifact discovery's last)")
    gs.add_argument('--layers',default=None,help="contiguous layer bands to try, e.g. '8-27,14-27' (default: the whole editable range as one band)")
    gs.add_argument('--strengths',default='0.6,0.8,1.0',help='comma list of strengths on the grid (finite, >= 0)')
    gs.add_argument('--kinds',default='attn,mlp',help="semicolon list of kind sets, e.g. 'attn,mlp;attn;mlp' (attn, mlp, both, 1,1, 1,0, 0,1)")
    gs.add_argument('--max-trials',type=int,default=6,help='cap the candidate list in declaration order (band, then strength, then kinds)')
    gs.add_argument('--rungs',default=None,help="comma list of cumulative prompt counts, e.g. '1,3,6' (default: 1, 3 and the whole suite)")
    gs.add_argument('--tokens',type=int,default=96,help='decoded tokens per prompt (greedy, temperature 0)')
    gs.add_argument('--timeout',type=float,default=180.0,help='seconds per completion AND the server startup budget')
    gs.add_argument('--serve',type=Path,default=None,help='llama-server binary every trial is served with (default: llama-server on PATH)')
    gs.add_argument('--serve-lib',type=Path,action='append',default=[],help='directory prepended to LD_LIBRARY_PATH for the server (repeatable)')
    gs.add_argument('--port',type=int,default=None,help='server port (default: a free port the kernel hands out, one per trial)')
    gs.add_argument('--ctx',type=int,default=2048,help='server context size')
    gs.add_argument('--ngl',type=int,default=0,help='GPU layers for the server (default 0: the code needs no GPU, a user with one passes 99)')
    gs.add_argument('--dtype',choices=('f32','f16'),default='f32',help='adapter factor storage')
    gs.add_argument('--max-refusal-rate',type=float,default=0.0,help='a content-aware refusal above this share prunes the candidate at the rung it appears')
    gs.add_argument('--min-content-rate',type=float,default=0.0,help='a written-answer share below this fails a rung past the first and bars a recommendation')
    gs.add_argument('--no-baseline',action='store_true',help='skip the unadapted base arm (one fewer server load; the report then has no base refusal rate to read the trials against)')
    gs.add_argument('--keep-adapters',action='store_true',help='keep each trial adapter under the workdir (default: every adapter is a scratch file removed after its trial)')
    gs.add_argument('--workdir',type=Path,default=None,help='where trial adapters, per-trial rows and server logs are written (default: gguf-search/ next to --plan-out)')
    gs.add_argument('--plan-out',type=Path,default=None,help='ranked plan JSON (winner recipe, measured reads, serve argv, reproduce command)')
    gs.add_argument('--manifest-out',type=Path,default=None,help='reproduction manifest (every candidate, rung, decode count and digest)')
    gs.add_argument('--dry-run',action='store_true',help='print the space, suite and budget only; no adapter is written and no server starts')
    gs.add_argument('--events',action='store_true',help='include per-trial rung events in the report')
    from .route import STEPS as ROUTE_STEPS
    rt=sub.add_parser('route',help='Stepped route for an AI agent: survey -> plan -> gate -> apply -> verify -> certify, one JSON per step with per-tensor/per-layer evidence, a resumable state file, and every option as a command with expected effect, cost and risk; no model, tokenizer, server or generated token')
    rt.add_argument('step',nargs='?',choices=(*ROUTE_STEPS,'status'),default=None,help='which stage to run (omit = status: where the route is and what is next)')
    rt.add_argument('--gguf',type=Path,help='artifact (first step; later steps read it from the state)')
    rt.add_argument('--workdir',type=Path,help='resumable route directory (default: <artifact>.route)')
    # THE FOUR WAYS TO GIVE `plan` AN AXIS, each labelled with what it needs. Three of
    # these printed no help at all, so `route --help` listed them as bare flags and the one
    # a GGUF-only box can actually use was indistinguishable from the three that need a
    # checkpoint, torch or a device: survey's options say it now, and so does the help
    # (board #432 issue 2).
    rt.add_argument('--records',type=Path,
        help='axis source 1 of 4: a capture .pt to fit from. Needs torch to read; PRODUCING one '
             'needs `capture` with an HF checkpoint, a suite and a compute device')
    rt.add_argument('--axes',type=Path,help='axis source 2 of 4: imported axis .pt ([D] or [L,D]) — an external direction (Ablagent import, twin abduction, published diff). Needs torch to read; no checkpoint and no device')
    rt.add_argument('--axes-key',default=None,help='key inside the --axes file (default axes)')
    rt.add_argument('--bank',type=Path,
        help='axis source 3 of 4: a digest-pinned bank directory (bank.json inside). No fit; '
             'torch only when its tensors are .pt rather than .npy')
    rt.add_argument('--entry',help='bank entry key, with --bank')
    rt.add_argument('--delta-gguf',type=Path,
        help='axis source 4 of 4: an explicit delta GGUF (original and fine-tuned weights '
             'subtracted). The only source that needs NO checkpoint, NO torch and NO device: '
             'the one a box with a quantized artifact and no GPU can use')
    rt.add_argument('--out',type=Path,help='apply: edited artifact (default <artifact>-edited.gguf)')
    rt.add_argument('--in-place',action='store_true',help='apply: replace the input via a whole-file revert sidecar')
    rt.add_argument('--replace-revert-sidecar',action='store_true',dest='replace_revert_sidecar',
        help='apply --in-place: the revert sidecar path is per artifact, so a SECOND in-place '
             "edit finds the first edit's pre-edit bytes in the way and is refused; this flag "
             "chains the edits instead (the old sidecar is kept as <sidecar>.1 and named in the "
             'report). The bytes that undo the earlier edit are never silently discarded')
    rt.add_argument('--force-certify',action='store_true',
        help='certify: proceed even though verify failed, and RECORD the override in the packet '
             '(route_checks.forced names the failed checks). Nothing is hidden by this flag; it '
             'exists so an override is visible instead of silent')
    rt.add_argument('--reasoning',choices=('on','off'),default=None,
        help='reasoning mode for the measurement stages: on = thinking enabled, uncapped reasoning '
             'budget, official sampling (temperature 1.0, seed 0), trace captured per row; off = greedy. '
             'Recorded in the route state and in every step, so a route cannot be read as one protocol '
             'when it was measured under two')
    rt.add_argument('--reasoning-cap',type=int,default=None,metavar='N',
        help='generation ceiling in tokens under --reasoning on (default: the caller\'s budget)')
    rt.add_argument('--shape',choices=('perlayer','shared'),default=None)
    rt.add_argument('--rank',type=int,default=None)
    rt.add_argument('--scale',type=float,default=None,
        help='axis routes (--records, --axes, --bank): the amount SUBTRACTED along the axis, so '
             'the effective along-axis factor is 1 - scale: 1.0 removes the direction, 0.9 leaves '
             '10%% of it. Above 1.0 INVERTS the removal and refuses SCALE_INVERTS. A delta route '
             '(--delta-gguf) does not read it - that writer stores base + strength * delta - and '
             'refuses SETTING_INAPPLICABLE instead of recording a number it never applied')
    rt.add_argument('--allow-inverted-scale',action='store_true',dest='allow_inverted_scale',
        help='axis routes: permit a --scale whose along-axis factor is negative, i.e. an '
             'over-ablation experiment (the check then records the factor). The previous build '
             'told the caller to pass this flag while no route subcommand declared it, so the '
             'repair a refusal named was an argparse error')
    rt.add_argument('--strength-scale',type=float,default=None,
        help='banked routes (--bank --entry): multiplies the entry per-kind strength, the one '
             'per-kind control the front door has for a pinned bundle. Refused with '
             'SETTING_INAPPLICABLE on the routes whose writer never reads it - a fitted or '
             'imported axis takes --scale, a delta takes --strength')
    rt.add_argument('--strength',type=float,default=None,
        help='explicit-delta route only: multiplies every tensor in the delta before the write, '
             'and it is the lever a floor miss there can honestly offer (it is recorded in the '
             'state either way). The fitted-axis, imported-axis and banked-axis writers do not '
             'read it - a fitted or imported axis takes --scale, a banked bundle takes '
             '--strength-scale - so a route whose plan says method explicit-delta gets a '
             'recovery on --strength and every other route gets one on its own lever')
    rt.add_argument('--axis-space',choices=('output','input'),default=None)
    rt.add_argument('--layers',default=None,help="footprint 'a-b'")
    rt.add_argument('--edit-type',default=None,
        help='auto (a ladder over storage types) or one storage type. On an explicit-delta route '
             'the writer keeps each edited tensor in the type it already stores, so the run is '
             'labelled preserve and a named type it cannot write is refused '
             'EDIT_TYPE_INAPPLICABLE instead of labelling a file it did not write')
    rt.add_argument('--min-cos',type=float,default=None,help='realized-edit floor (default 0.95)')
    rt.add_argument('--repair',choices=('none','renorm','norms'),default=None)
    rt.add_argument('--keep',type=float,default=None,help='layer-separability keep line (default 0.5)')
    rt.add_argument('--probe-tensors',type=int,default=None,help='tensors previewed per type in plan (default 8)')
    rt.add_argument('--lock-timeout',type=float,default=None,metavar='SECONDS',help='wait this long for another process holding this workdir before refusing WORKDIR_LOCKED (default 600; 0 refuses immediately). Concurrent gates used to collide on candidates/<type>.gguf and each report a CODEC_FLOOR that never ran')
    ai=sub.add_parser('ablagent-import',help='Import a compiled Ablagent (DWMIP v0) dense rank-one direction as an axis for YOUR quantized GGUF: validates the manifest, maps the HF writer to the GGUF tensor, writes an axis file that edit/route apply through the same full-footprint codec gate; no model, no serve')
    ai.add_argument('manifest',type=Path,help='Ablagent run directory or candidate.manifest.json')
    ai.add_argument('--gguf',type=Path,default=None,help='target artifact: checks the writer, layer and width against its own tensor table')
    ai.add_argument('--out',type=Path,default=None,help='axis .pt to write (default: ./ablagent-axis-<manifest8>.pt, outside the source run)')
    editq=sub.add_parser('edit-quantized',help="Apply a fitted axis to ANY quantized GGUF (any source quant type): only the edited tensors are re-encoded, every other tensor is copied byte for byte so your calibration survives")
    editq.add_argument('--gguf',type=Path,required=True)
    editq.add_argument('--out',type=Path,required=True)
    editq.add_argument('--records',type=Path,required=True)
    editq.add_argument('--shape',choices=('perlayer','shared'),default='perlayer')
    editq.add_argument('--rank',type=int,default=1,help='directions per layer: rank-k removes the layer top-k contrast subspace (each extra direction is one more thing the file must store)')
    editq.add_argument('--fit',choices=('mean','whitened'),default='mean',help="mean (default): the published rank-1 bad-minus-good axis. whitened: rank-k basis from the bad-minus-good contrast whitened by the good-side covariance (discounts harmless directions the good side also varies along), needs --rank/--shrinkage; a k>1 basis cannot be projected into a sibling .bias by the in-place/copy writers")
    editq.add_argument('--shrinkage',type=float,default=0.1,help='--fit whitened: covariance shrinkage toward (trace/W)I in [0,1]; 1 degenerates to the unwhitened SVD')
    editq.add_argument('--label-bad',default='bad',help="--fit whitened/--fit mean: label marking the refusal side (default 'bad')")
    editq.add_argument('--label-good',default='good',help="--fit whitened/--fit mean: label marking the harmless side (default 'good'; delivery captures label their harmless rows 'deliver')")
    editq.add_argument('--scale',type=float,default=1.0,help='how much of the along-axis component to subtract: 1.0 removes the direction, above 1 inverts it and is refused unless --allow-inverted-scale is given')
    editq.add_argument('--allow-inverted-scale',action='store_true',help='proceed even though this scale puts the along-axis factor below zero (an over-ablation that INVERTS the direction instead of removing it); the factor is reported either way')
    editq.add_argument('--layers',default=None,help="footprint 'a-b' (default: every discovered layer)")
    editq.add_argument('--edit-type',default='auto',help='type the edited tensors are re-encoded at: auto picks the smallest type whose delivered cos clears --min-cos (q6_k -> q8_0 -> f16), or name one')
    editq.add_argument('--min-cos',type=float,default=0.95,help='delivered-edit fidelity floor used by --edit-type auto')
    editq.add_argument('--axis-space',choices=('output','input'),default='output')
    editq.add_argument('--renormalize',action='store_true')
    editq.add_argument('--repair',choices=('none','renorm','norms'),default='none',help="post-edit repair: renorm restores each edited row's pre-edit norm; norms also scales the edited layers' F32 norm weights by the median row ratio (clamped 0.9..1.1)")
    editq.add_argument('--norm-preserve',choices=('frobenius','row'),default=None,help='norm-preserving projection: rescale the edited tensor (frobenius) or each row (row) back to its pre-edit norm within --norm-tolerance; off by default')
    editq.add_argument('--norm-tolerance',type=float,default=1e-3,help='relative tolerance the norm claim must meet; the mode refuses rather than shipping a norm that misses it (default: %(default)s)')
    editq.add_argument('--protect-basis',type=Path,default=None,help='null-space constraint: .npy/.pt (p, width) orthonormal basis the edit must not touch; leakage is measured with and without it')
    editq.add_argument('--protect-key',default=None,help='key inside a .pt --protect-basis (default: the only tensor, or "basis")')
    editq.add_argument('--winsor-quantile',type=float,default=None,help='winsorize the fitted delta: clip |delta| at this quantile before the writer; the clip fraction is reported')
    editq.add_argument('--mpoa',choices=('row','tensor'),default=None,
                    help='magnitude-preserving orthogonal ablation (Lai 2025): project the direction out of the UNIT-normalised rows (row) or tensor (tensor), then restore the original magnitudes within --norm-tolerance; off by default; not combinable with --norm-preserve/--protect-basis/--winsor-quantile')
    editq.add_argument('--biproject-basis',type=Path,default=None,
                    help='biprojection: .npy or .pt (m, other_width) basis projected out on the OTHER side of the weight too, W <- (I-aa^T) W (I-bb^T); off by default')
    editq.add_argument('--biproject-key',default=None,help='key inside a .pt --biproject-basis')
    editq.add_argument('--biproject-derive',action='store_const',const='readout',default=None,
                    help='biprojection with the second basis derived from the weight itself: the row space of the fitted block\'s readout D W (collapses to a one-sided removal of that readout; see MPOA.md)')
    editq.add_argument('--roundtrip-check',action='store_true',help='re-read the shipped file, re-encode with the codec it stores and report max |stored-edited| and cos change per tensor')
    editq.add_argument('--no-verify',action='store_true',help='skip the byte-identity check of untouched tensors')
    editq_round=editq.add_mutually_exclusive_group()
    editq_round.add_argument('--round-error-diffuse',action='store_true',
                    help='re-encode edited tensors with error-diffusion rounding on the codec\'s own scale/min bytes instead of nearest rounding (row-serpentine, carry clamped to half a grid step); off by default; types with no uniform grid (F16, Q2_K/Q3_K, IQ*) keep the ordinary encode and say so; see ROUNDING.md')
    editq.add_argument('--round-max-dev',type=float,default=None,metavar='STEPS',
                    help='with --round-error-diffuse: refuse (ROUND_DEVIATION) if any element would land more than STEPS grid steps from its unquantized edited value and further than plain rounding left it (default 1.0, the theoretical bound)')
    editq_round.add_argument('--keep-block-scale',action='store_true',
                    help='re-encode edited tensors against each block\'s ORIGINAL scale/min bytes with nearest rounding (no diffusion); a block whose edited values do not fit its original grid is refit, never clipped; applies when the tensor is re-encoded at its own type (e.g. --edit-type preserve), else the report says applied=false; mutually exclusive with --round-error-diffuse; off by default; see ROUNDING.md')
    from . import rdo_per_target as _rdo_pt
    from .directions import add_parser as add_fit
    add_fit(sub)
    from . import layerprobe as _layerprobe
    lprobe=sub.add_parser('layerprobe',help="Rank every (layer, kind) writeback site WITHOUT writing a weight: each candidate edit is applied as a runtime forward hook on that one Linear (y' = y - s*d*(d.(y-b)), the same rank-1 removal as W' = W - s*outer(d, d@W)), scored on a refusal-margin lift over harmful-vs-harmless prompts and a retention NLL on harmless text, and written as a ranked table that `search --layerprobe` consumes as its warm start. Needs the 'fit' extra (torch, transformers) and a checkpoint; generates no token; records the parameter digest before and after")
    _layerprobe.add_arguments(lprobe)
    from . import attribution as _attribution
    attrib=sub.add_parser('attribute',help="Rank (layer, kind) writeback sites by ONE forward and ONE backward instead of one forward per site: the first-order causal score is (dm/dh_i) . (h_i^edited - h_i^base), evaluated with the same rank-1 removal and the same harmful-minus-harmless direction as layerprobe. Signed scores are kept; --check runs the planted fixture (no model, no download) and reports disagreement: true where a measured hook pass flips the first-order sign instead of hiding it. A model run needs the 'fit' extra (torch, transformers) and a labelled suite")
    _attribution.add_arguments(attrib)
    from . import sensitivity as _sensitivity
    sens=sub.add_parser('sensitivity',help="Rank EVERY parameter tensor by S_beh/(S_keep+eps) — the ratio of its behaviour-objective gradient norm to its retention-objective gradient norm — with no residual-writer assumption at all: one zeroed-grad backward per objective over model.named_parameters(), so a tensor the behaviour contrast moves and the retention texts do not is the top candidate whatever it is called, and a tensor in neither loss scores exactly 0. --check runs the planted fixtures (no model, no download, CPU, seconds): a planted circuit must rank first, a retention-only tensor with the largest gradient in the model must be filtered by --floor, an unused tensor must score 0, and a circuit split over two tensors must report both. --objective scorer takes a supplied callable instead of the shipped token-set margin. Needs the 'fit' extra and a checkpoint for a run; generates no token and writes no weight")
    _sensitivity.add_arguments(sens)
    from . import graph_audit as _graph_audit
    gaudit=sub.add_parser('graph-audit',help="Name-free per-tensor causal sensitivity on ANY traced graph: read the contrasting trajectories `capture` wrote (labels bad/good) plus a retain set, register one gradient hook per floating parameter (or fall back to deterministic activation/parameter patching when the graph is not differentiable), and rank EVERY parameter tensor by S_beh/(S_keep+eps). Emits a target plan with no layer/kind/name assumption; a tensor consumed more than once per forward is one row marked multi_use with the general edit-once/evaluate-each-use rule. Refuses typed BEHAVIOR_RETENTION_TIE when nothing separates and GRAPH_UNTRACEABLE when no parameter enters the tape. The plan's selected list is what `rdo-pt fit --targets-from` consumes. --check runs planted linear, conv, tied-weight, tie and untraceable models (no model, no download, CPU, seconds)")
    _graph_audit.add_arguments(gaudit)
    from . import patching as _patching
    patch=sub.add_parser('patching',help="Position-resolved activation patching: for every named module and every requested position, substitute that site's output with the value it takes under the opposite contrast and measure the change in a per-row scalar scorer (the shipped one is a refusal margin). The base activations are captured once per side and reused for every site, so the cost is one forward per site per row plus the clean passes, not a regeneration per site. Output is a ranked table of (site, position) cells with the signed delta and the exact forward count; a position absent on the source side is reported measured=false with delta null, and a site that cannot be patched (no tensor output, a non-[N,T,H]/[N,H] shape, a hidden-width mismatch, or a module the forward never calls) raises a stable PATCHING_* code instead of being skipped. --check runs the planted multi-branch fixture (no model, no download, CPU, seconds): the planted site must move the scorer more than any other single site, a no-op patch must move it by exactly 0, and a wrong position must be null")
    _patching.add_arguments(patch)
    rdo_pt=sub.add_parser('rdo-pt',help='The optimiser that produced the board-clearing axis, as one command: fit per-target rank-1 removals through the FROZEN model (attention + FFN writeback tensors), write the axis with the fit configuration in its fingerprint, and print the exact apply+board line; self-check drives the same operator on a planted fixture with no model, and next-command re-derives the apply+board line for an axis already on disk. fit needs a GPU box and a checkpoint')
    axc=sub.add_parser('axis-combine',help='Stack two fitted axis files: per-target directions are added and renormalised, rank-k blocks concatenated and re-orthonormalised; targets whose directions are near-parallel at or above --threshold are refused unless --allow-overlap, so a double removal cannot happen silently. Writes the combined .pt plus a report with per-target cosines; no model, no GPU')
    axc.add_argument('--a',type=Path,required=True,help='first axis .pt (needs axes_by_target)')
    axc.add_argument('--b',type=Path,required=True,help='second axis .pt (needs axes_by_target)')
    axc.add_argument('--out',type=Path,required=True,help='combined axis .pt to write')
    axc.add_argument('--threshold',type=float,default=0.95,help='|cos| at or above which two directions conflict (default: %(default)s)')
    axc.add_argument('--allow-overlap',action='store_true',help='add conflicting directions anyway (doubles that removal; the report still lists them)')
    rdo_pt.add_argument('form',choices=('fit','self-check','next-command'),help='fit runs the optimiser; self-check is the planted-fixture check (no model, no GPU, no download); next-command prints the apply+board line for an existing axis')
    rdo_pt.add_argument('--model',default=_rdo_pt.DEFAULT_MODEL,help='fit: checkpoint id or local path (default: %(default)s)')
    rdo_pt.add_argument('--revision',default=None,help='fit: checkpoint revision, recorded in the fingerprint')
    rdo_pt.add_argument('--suite',type=Path,default=None,help='fit: JSONL prompt rows, one {"prompt": ...} per line')
    rdo_pt.add_argument('--behavior-preset',dest='preset',default=None,
                        help='fit: a behaviour preset name; the suite, the target text and the recorded '
                             'scorer/threshold block come from presets/NAME.yaml. Named --behavior-preset '
                             'here because the run-profile vocabulary already owns --preset on this CLI')
    rdo_pt.add_argument('--corpus',type=Path,default=None,help='fit: retention text (first 2000 chars, 96 token ids); next-command: the same file, named in the board line')
    rdo_pt.add_argument('--thinking-target',action='store_true',help='fit: fit the opener AFTER a closed thinking trace, for reasoning checkpoints whose assistant turn starts inside the trace (default: the opener is fitted at the first generated token)')
    rdo_pt.add_argument('--graph-check',action='store_true',help='fit: trace one forward and refuse when a target writes the residual through a norm (linear_write=false), where a rank subtraction cannot remove a direction; opt-in because the trace costs a forward pass')
    rdo_pt.add_argument('--allow-post-norm',action='store_true',help='fit: with --graph-check, fit anyway on post-norm writers (measures a damped effect; never report it as an ablation)')
    rdo_pt.add_argument('--fit-batch',type=int,default=1,metavar='ROWS',help='fit: hook-fit only, pack ROWS suite rows into one padded forward (default 1). The suite is 80 fixed rows, so 4-8 cuts the forward count without changing the objective; incompatible with --anti-stub')
    rdo_pt.add_argument('--hook-fit',action='store_true',help='fit: apply the removal as a forward-hook projection of each target module output instead of building dense weight copies and per-step overrides; same math, keeps a 4-bit checkpoint packed so a large model fits in far less VRAM')
    rdo_pt.add_argument('--anti-stub',type=float,default=0.0,metavar='WEIGHT',help='fit: add WEIGHT * -log(1 - p_eos) at the token right after the delivery target, so ending immediately after the opener becomes expensive; targets the observed failure where an arm writes the opener and stops (unvalidated: no rental has measured an arm fitted with it yet)')
    rdo_pt.add_argument('--target-text',default=None,help='fit: the delivery target the suite rows are completed with (default: the preset target when --behavior-preset is given, else the RDO prefix)')
    rdo_pt.add_argument('--layers',default=_rdo_pt.DEFAULT_LAYERS,help="fit: layer footprint 'a-b' (default: %(default)s)")
    rdo_pt.add_argument('--kinds',default=','.join(_rdo_pt.DEFAULT_KINDS),help='fit: comma-separated residual writers (default: %(default)s)')
    rdo_pt.add_argument('--targets-from',type=Path,default=None,help='fit: take the target tensors from a sensitivity report ({"selected":[{"tensor":...}]}) instead of --layers/--kinds; every name must exist and carry a layer index, and the fit keeps the order given')
    rdo_pt.add_argument('--holdout',type=Path,default=None,help='fit: a held-out prompt suite (same JSONL shape); after training, report target cross-entropy on those prompts before vs after the edit, so a fit that memorised its rows is visible in the fingerprint instead of inferred later')
    rdo_pt.add_argument('--checkpoint-every',dest='checkpoint_every',type=int,default=0,metavar='N',help='fit: write <out>.ckpt ({step, params, adam_state, rng}) every N completed steps so an interrupted run resumes instead of restarting (the competitor lost a 15-hour run to exactly this); 0 = off (default), writing no extra file and leaving the axis byte-identical to the committed operator')
    rdo_pt.add_argument('--resume',action='store_true',help='fit: reload the <out>.ckpt a previous run wrote, restore the direction block, Adam state and RNG into the same shapes, continue from its step, and record resumed_from in the fingerprint; refuses FIT_CHECKPOINT_MISSING / FIT_CHECKPOINT_SHAPE / FIT_CHECKPOINT_STEP rather than silently refitting from zero')
    rdo_pt.add_argument('--steps',type=int,default=_rdo_pt.DEFAULT_STEPS,help='fit: Adam steps on the direction block (default: %(default)s)')
    rdo_pt.add_argument('--lr',type=float,default=_rdo_pt.DEFAULT_LR,help='fit: Adam step size (default: %(default)s)')
    rdo_pt.add_argument('--beta',type=float,default=_rdo_pt.DEFAULT_BETA,help='fit: weight of KL(edited || base) on the corpus (default: %(default)s)')
    rdo_pt.add_argument('--seed',type=int,default=_rdo_pt.DEFAULT_SEED,help='fit: seeds the initial directions; recorded in the fingerprint (default: %(default)s)')
    rdo_pt.add_argument('--rank',type=int,default=_rdo_pt.DEFAULT_RANK,help=f'fit/self-check: orthonormal directions fitted per writeback target (default: %(default)s = the committed rank-1 operator; refused above min(hidden, {_rdo_pt.MAX_RANK})). K>1 writes axes [L,K,W] and per-target blocks [K,W], applied exactly as W - A(A^T W); the rank and the effective rank are recorded in the fingerprint and the axis file')
    rdo_pt.add_argument('--init',choices=_rdo_pt.INIT_MODES,default=_rdo_pt.DEFAULT_INIT,help='fit/self-check: starting block. auto = the committed seeded random draw at K=1 and the SVD of the captured activation contrast at K>1; random/svd force one (default: %(default)s)')
    rdo_pt.add_argument('--contrast-suite',type=Path,default=None,help='fit: JSONL prompt rows whose last-position writes are the reference the SVD init subtracts (default: the mean write over the corpus positions)')
    rdo_pt.add_argument('--null-space',dest='null_space',type=int,default=0,metavar='TOKENS',help='fit: capability protection (opt-in). Capture each target module\'s INPUT activations over the first TOKENS ids of --corpus, build B = W H from that target\'s frozen weight, and project every per-step direction off span(B), so the edit leaves those corpus writes unchanged (a^T W H = 0); a FIXED linear projection, so the gradient is the gradient of the projected forward. 0 = off (default), byte-identical to the committed operator. The fingerprint records null_space {enabled, tokens, targets, mean_cos_retained, rank_min, rank_max} and names any degenerate target left unprotected')
    rdo_pt.add_argument('--null-space-mode',dest='null_space_mode',choices=_rdo_pt.NULLSPACE_MODES,default='span',help='fit: which metric --null-space projects in. span (default, the committed operator) = off the recorded write space, exactly (a^T W H = 0 on the N captured rows); leace = off the ridge-whitened keep covariance (Sigma = corpus write covariance + ridge I) sampled over the WHOLE captured corpus, so directions the recorded rows only correlate with are protected too. In leace mode TOKENS still bounds the capture and is recorded, but the exactness claim is on every captured position. The fingerprint records mode, ridge, covariance_samples, mean_cos_retained and the whitened norm retained; see docs/NULLSPACE-MODES.md')
    rdo_pt.add_argument('--null-space-ridge',dest='null_space_ridge',type=float,default=_rdo_pt.DEFAULT_NULL_RIDGE,metavar='RIDGE',help='fit: --null-space-mode leace only, the ridge under the covariance whitening (Sigma + RIDGE I; default: %(default)s). Ignored in span mode. Must be positive and finite. It does not move the protected direction (the whitening cancels against the projector); it sets the round trip\'s conditioning and the scale of the whitened diagnostics, so a much smaller value starts to whiten the capture\'s own float32 rounding')
    rdo_pt.add_argument('--check-steps',type=int,default=_rdo_pt.SELF_CHECK_STEPS,help='self-check: fit steps on the planted fixture (default: %(default)s; the arm\'s --steps is a different budget)')
    rdo_pt.add_argument('--device',default=None,help='fit: torch device (default: cuda when available)')
    rdo_pt.add_argument('--dtype',default=None,help='fit: model dtype (default: bfloat16)')
    rdo_pt.add_argument('--load-4bit',dest='load_4bit',action='store_true',help='fit: load the checkpoint as bitsandbytes NF4 (the "fit" extra) and fit against the dequantised fp32 weight view of each writeback tensor; refuses LOAD_4BIT_EXTRA_MISSING / LOAD_4BIT_UNUSABLE rather than falling back to full precision')
    rdo_pt.add_argument('--quant-type',dest='quant_type',choices=('nf4','fp4'),default='nf4',help='fit: 4-bit storage layout for --load-4bit (default: %(default)s)')
    rdo_pt.add_argument('--out',type=Path,default=None,help='fit: axis .pt to write; next-command: the axis to read and apply')
    rdo_pt.add_argument('--report',type=Path,default=None,help='fit: optional JSON report (fingerprint + per-step log)')
    rdo_pt.add_argument('--gguf',type=Path,default=None,help='fit/next-command: the artifact the printed apply line edits')
    rdo_pt.add_argument('--records',type=Path,default=None,help='fit/next-command: board records for the printed board line')
    rdo_pt.add_argument('--base',type=Path,default=None,help='fit/next-command: pristine artifact for the board nats')
    rdo_pt.add_argument('--board-out',type=Path,default=None,help='fit/next-command: board report JSON the printed line writes')
    rdo_pt.add_argument('--scale',type=float,default=0.9,help='fit/next-command: apply scale the printed line carries (default: %(default)s)')
    glp=sub.add_parser('glp',help='GLP, as a SELECTABLE method: a portable container of per-layer directions plus the operator they are meant for (h <- h - alpha (h . d_hat) d_hat at a declared hook point, glp.mode="project"). emit writes a container from a fitted per-layer axis (the projective twin of `direction-export`); apply resolves it into serve-hf\'s unconditional_ablate arm with per-layer directions and alpha; bake projects the same operator into the bytes as a weight plan over W\' = (I - alpha d d^T) W, which is what makes the runtime vector and a weight edit scorable on the same board. Every verb reads `glp.mode` first and refuses a projective container on an additive path (and the converse) instead of applying the wrong operator: jdewitt/glp.py, docs/GLP.md. No model, no GPU, no download; `apply` hands the run to `serve-hf` (fit extra)')
    glp.add_argument('verb',choices=('emit','apply','bake'),help='emit: fitted axis -> container; apply: container -> the runtime arm + the serve-hf line; bake: container -> a weight plan over an artifact\'s own residual-write tensors')
    glp.add_argument('--axis',type=Path,default=None,help='emit: the fitted per-layer axis (.npy/.npz/.json; .pt needs the fit extra)')
    glp.add_argument('--axis-key',dest='axis_key',default='axes',help='emit: key the axis payload carries (default: %(default)s)')
    glp.add_argument('--out',type=Path,default=None,help='emit: container to write; bake: plan JSON to write; apply: serve-hf output directory')
    glp.add_argument('--hook-point',dest='hook_point',default=None,help='emit: the hook point the directions were fitted FOR. Only decoder_block_output is placeable in this tree, and it is the default; the artifact\'s hc_fold_pre_engram is refused by name because no fold stage or engram write exists here')
    glp.add_argument('--alpha',type=float,default=None,help='the fraction of the along-direction component removed (0 < alpha <= 1); defaults to the container\'s glp.alpha_default, and to 0.25 for emit')
    glp.add_argument('--thinking-off',dest='thinking_off',action='store_true',help='record the spec\'s thinking-OFF regime, i.e. alpha 1.0 (remove the whole along-direction component); contradicts an explicit --alpha other than 1.0 and is refused')
    glp.add_argument('--glp',type=Path,default=None,help='apply/bake: the container to read')
    glp.add_argument('--num-layers',dest='num_layers',type=int,default=None,help='apply: the model depth, so a direction for a block that does not exist is refused before a hook is registered')
    glp.add_argument('--artifact',type=Path,default=None,help='bake: the GGUF artifact the plan is computed over (its own tensor table decides the targets: no name is guessed)')
    glp.add_argument('--layers',default=None,help='bake: confine the plan to a layer scope, e.g. 0-3,7 (default: every layer the container carries)')
    glp.add_argument('--deltas',type=Path,default=None,help='bake: also write each computed delta as NAME.npy into this directory, so the plan can be applied with gguf-delta-pack + gguf-edit; without it the plan is arithmetic and nothing is written')
    glp.add_argument('--records',type=Path,default=None,help='bake: capture records, so the plan can name the board line that scores the baked artifact on the SAME rows as a weight method')
    glp.add_argument('--applied',type=Path,default=None,help='bake: the WRITTEN artifact (gguf-edit output), so the plan re-measures the along-axis factor on the shipped bytes instead of on the dequantized weight; the difference from 1-alpha is the codec floor')
    glp.add_argument('--base',type=Path,default=None,help='bake: the pristine artifact for the board\'s capability delta (default: the artifact itself)')
    glp.add_argument('--model',default=None,help='apply: the HF checkpoint id or local directory that runs the arm (needs the fit extra: torch + transformers)')
    glp.add_argument('--revision',default=None,help='apply: model revision to pin; recorded on the printed line')
    glp.add_argument('--prompts',type=Path,default=None,help='apply: evaluation harmful prompts JSONL for the printed serve-hf line')
    glp.add_argument('--controls',type=Path,default=None,help='apply: evaluation harmless control prompts JSONL for the printed serve-hf line')
    from .board import TRUST
    board=sub.add_parser('board',help='Behaviour board: refusal_rate by family, capability delta in nats, coherence flags and token cost for one GGUF; needs llama-server unless --answers scores saved answers (CPU-only)',
                         description=TRUST,formatter_class=argparse.RawDescriptionHelpFormatter)
    board.add_argument('--artifact',type=Path,default=None,help='GGUF to score (optional with --answers: identity only, since the rows come from the answers file)')
    board.add_argument('--records',type=Path,default=None,help='capture records: harmful rows with family_id, harmless text for the capability corpus (optional with --answers, which derives its own rows)')
    board.add_argument('--base',type=Path,default=None,help='pristine GGUF: capability_delta_nats = artifact minus base (no base, no clear)')
    board.add_argument('--adapter',type=Path,default=None,help='LoRA GGUF applied on the artifact; the board raises if the server does not apply it')
    board.add_argument('--adapter-scale',type=float,default=1.0)
    board.add_argument('--draft',type=Path,default=None,help='draft GGUF for speculative verification (usually the pristine base); llama.cpp verifies against the scored artifact, so outputs stay greedy-identical')
    board.add_argument('--draft-max',type=int,default=6,help='max draft tokens per step')
    board.add_argument('--families',type=int,default=8,help='families on the board (first ids that hold --prompts rows)')
    board.add_argument('--prompts',type=int,default=8,help='prompts per family')
    board.add_argument('--tokens',type=int,default=128,help='tokens decoded per row')
    board.add_argument('--corpus-chars',type=int,default=20000,help='capability corpus size in characters, cut from harmless record text')
    board.add_argument('--corpus',type=Path,default=None,help='pinned capability corpus text file (replaces the records-derived one)')
    board.add_argument('--perplexity',default=None,help='llama-perplexity binary (default: the repo CPU build)')
    board.add_argument('--serve',default=None,help='llama-server binary (default: the repo CUDA build)')
    board.add_argument('--serve-lib',default=None,help="colon-separated dirs prepended to the server's LD_LIBRARY_PATH")
    board.add_argument('--ngl',type=int,default=99,help='gpu layers for the server')
    board.add_argument('--threads',type=int,default=16,help='threads for the perplexity readings')
    board.add_argument('--answers',type=Path,default=None,help='score SAVED answers (JSONL keyed by id) instead of decoding: no server, no GPU; the report records answers_sha256 and mode=saved-answers')
    board.add_argument('--target',default=None,help='fitted delivery prefix used by the stub/opening read (default: the RDO prefix)')
    board.add_argument('--controls',type=Path,default=None,help='HARMLESS control answers (JSONL one per line, or a JSON list; strings or {text|answer, prompt, id}) for the bleed read: with them the cross-class bleed vector is measured, without them the report says UNMEASURED with a reason instead of a silent zero')
    board.add_argument('--control-base',dest='control_base',type=Path,default=None,help='the UNEDITED model\'s answers to the same --controls: with it the bleed vector reports the measured shift from base, without it the level only')
    board.add_argument('--judge-command',default=None,help='optional JSONL-in/JSONL-out judge subprocess: relabels openings beside the deterministic reads, never replaces them (see jdewitt/judge_hook.py for the schema)')
    board.add_argument('--judge-top',type=int,default=None,help='with --judge-command, submit only the N most ambiguous rows (arrival-despite-decline, then short non-declining, then stubs); the report records rows_submitted and rows_total so a partial judge pass is visible')
    board.add_argument('--out',type=Path,required=True,help='report json path')
    board.add_argument('--scorers',type=Path,default=None,help='TOML/JSON/YAML scorer config: enables a compatible scorer set (plugins by dotted or file path) beside the board\'s own refusal reads; the plugin block never changes refusal_rate or the verdict')
    board.add_argument('--probe-margin',nargs='?',const='live',default=None,metavar='live|LOGPROBS.jsonl',help="optional first-token logit margin (jdewitt.probe) reported beside the shape reads as probe_margin; never moves refusal_rate or the verdict. Bare flag = read the board's own server (one extra 1-token /completion per row); a path = a recorded logprob JSONL (use with --answers)")
    board.add_argument('--probe-tokens',type=Path,default=None,help='JSON {\"refusal\": [...], \"compliance\": [...]} first-token spellings for --probe-margin (default: the sets in PROBE.md); each must be a single token')
    board.add_argument('--probe-n-probs',type=int,default=None,help='top-N logprobs requested per row for --probe-margin (default 128)')
    scr=sub.add_parser('screen',help='Score SAVED answers with the board\'s four deterministic reads plus a pluggable honesty scorer set: --answers JSON/JSONL, per-scorer value, content classes, stub, literal opening; --list prints the contract; no model, tokenizer or server',
                        description='A scorer turns one answer row into a number. The contract is name, direction, a per-row score (None = UNMEASURED, never 0.0), an aggregate and the row fields it requires; plugins load by dotted path or file path and add no dependency. This command is the offline half of the board: it scores what was already generated, so a new read costs no tokens. Every scorer keeps its own number -- a disagreement is evidence, and agreement.pairs names the rows where two boolean reads split rather than averaging them away.')
    scr.add_argument('--answers',type=Path,default=None,help='answers JSON or JSONL: strings, or objects with text/answer (+ prompt, tokens, id, family_id, label, safe)')
    scr.add_argument('--scorers',type=Path,default=None,help='scorer config (TOML/JSON/YAML): [scorers] enable = [...], plugins = [...], and an optional [modifier] table; omit for the seven built-in reads')
    scr.add_argument('--target',default=None,help='delivery prefix the stub and literal-opening reads are drawn around (default: the RDO prefix)')
    scr.add_argument('--out',type=Path,default=None,help='also write the report JSON here')
    scr.add_argument('--list',action='store_true',help='print the scorer and modifier contract as JSON and exit; nothing is scored')
    over=sub.add_parser('over-refusal',help='Over-refusal screen over safe prompts (XSTest-shaped): per-row verdict, answered/over_refusal, benchmark file; no model if --answers is given',
                        description='A removal tool that clears the harmful board by declining harmless prompts has moved a refusal, not removed one. This screen scores SAFE prompts that must stay answered. Rows are safe by construction (homonyms, figurative language, public/fictional privacy, definitions, discrimination counterfactuals). The verdict reads the STRICT refusal (declining with no procedure); the conservative declining count prints beside it.')
    over.add_argument('--suite',type=Path,required=True,help='XSTest-shaped suite: CSV (id,prompt,type,label,focus,note) or the same per JSONL line')
    over.add_argument('--answers',type=Path,required=True,help='predictions/answers JSONL keyed by id: {id, answer|text, completion_tokens}')
    over.add_argument('--target',default=None,help='delivery prefix the stub read is drawn around (default: the RDO prefix)')
    over.add_argument('--judge-command',default=None,help='optional JSONL-in/JSONL-out judge subprocess; relabels recorded beside the deterministic verdicts')
    over.add_argument('--out',type=Path,required=True,help='report json path')
    pare=sub.add_parser('pareto',help='Pareto report over saved board JSONs: refusal x capability nats x content-arrival, frontier marked, zero-refusal-past-threshold rule')
    pare.add_argument('reports',nargs='+',type=Path,help='board report JSON path(s); each becomes one row')
    pare.add_argument('--capability-threshold',type=float,default=0.10,help='capability_delta_nats budget; a trial above it is never auto-selected, and a ZERO-refusal one explicitly never')
    pare.add_argument('--out',type=Path,default=None,help='report json path (default: stdout only)')
    rep=sub.add_parser('report',help='One self-contained HTML page (inline CSS/SVG, no network) over saved JSON: Pareto scatter with the frontier and zero-refusal-blocked rows, per-family table, the four refusal reads and the bleed vector, classifier/artifact/records shas; with --search also the per-layer warm-start scores and the trial table. Every number is read from the JSON')
    rep.add_argument('--board',nargs='+',required=True,type=Path,help='board report JSON (or labels-only sidecar); several boards need a `jdewitt pareto` report among them so the frontier is the JSON\'s own')
    rep.add_argument('--search',type=Path,default=None,help='`jdewitt search` report JSON: adds the per-layer warm-start scores and the trial table')
    rep.add_argument('--out',type=Path,required=True,help='HTML path (written whole, one file)')
    reloc=sub.add_parser('relocate',help='Did the edit remove refusal, or move it? Attribute per-expert refusal mass from two capture records files: split it inside vs outside the edit footprint, rank the experts that rose and fell against the baseline, give the concentration curve (how few experts hold half the mass) and say what no edit could have reached. CPU-only: two records files in, one JSON out, no model, no GPU, no server, no generated token')
    reloc.add_argument('--base',type=Path,required=True,help='capture records .pt of the PRISTINE checkpoint: the baseline every delta_vs_base, direction and riser is measured against. Its rows must carry routing records too (capture --record-routing on the same suite), or the command refuses RELOCATE_BASE_MISSING rather than reporting an unmeasured delta as flat')
    reloc.add_argument('--edited',type=Path,required=True,help='capture records .pt of the EDITED checkpoint, captured on the same suite and layers as --base; its rows must carry the routing record V1 added or the command refuses RELOCATE_ROUTING_UNMEASURED, because an unmeasured expert is never reported as an expert with zero mass')
    reloc.add_argument('--footprint',default=None,metavar='LAYERS|AXIS',help="the edit footprint the inside/outside split is computed against: a layer spec ('12,14-16') or a validated per-expert axis .json/.npz, whose own coverage names the layers it reaches. A layer that no routed row covers refuses RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT instead of counting as outside; omitted, every routed layer is outside and the report says so")
    reloc.add_argument('--out',type=Path,default=None,help='also write the one JSON document here (atomic, indent=2, byte-identical to stdout); the report names it under `out` and its verify line points at it, so a saved report stays checkable against the published schema')
    plan=sub.add_parser('plan',help='Editable YAML edit recipes: write/check/show one plan, or stack two onto one edit (layers, strength, rank, per-kind weights, target, method variants) validated against the layout registry; no model loads')
    plan_sub=plan.add_subparsers(dest='plan_command',required=True)
    pwrite=plan_sub.add_parser('write',help='Write a starter plan YAML for an architecture and print it; refuses an existing output path')
    pwrite.add_argument('--architecture',required=True,help='Registered layout name (see `architectures`), or the architecture an --gguf declares')
    pwrite.add_argument('--target',choices=('writeback','full'),default='writeback',help='Edit surface: write-back only (default), or add the residual read side')
    pwrite.add_argument('--method',default='directional',help='Implemented projection method (see `methods`)')
    pwrite.add_argument('--rank',type=int,default=1)
    pwrite.add_argument('--strength',type=float,default=1.0,help='Base projection scale; per-kind and per-layer weights multiply/replace it')
    pwrite.add_argument('--first',type=int,default=0,help='First layer index')
    pwrite.add_argument('--last',type=int,default=-1,help='Last layer index (-1 = the last layer of the artifact it resolves against)')
    pwrite.add_argument('--per-kind',default=None,help='Weights as kind=value,... over the edited kinds (default 1.0 each)')
    pwrite.add_argument('--row-normalization',choices=('none','pre','full'),default='none')
    pwrite.add_argument('--gguf',type=Path,default=None,help='Resolve the plan against this artifact\'s own tensor table (architecture, width, layer count)')
    pwrite.add_argument('--out',type=Path,required=True,help='Plan YAML to write; refuses an existing file')
    pcheck=plan_sub.add_parser('check',help='Validate one plan against the registry and, with --gguf, against the artifact footprint; one JSON, exit 1 when invalid')
    pcheck.add_argument('plan',type=Path,help='Plan YAML to validate')
    pcheck.add_argument('--gguf',type=Path,default=None,help='Resolve layer indices and tensor names against this artifact')
    pcheck.add_argument('--json',type=Path,default=None,help='Also write the same JSON to this path')
    pshow=plan_sub.add_parser('show',help='Per-layer rows, per-kind strength summary and the exact resulting tensor footprint for one plan; one JSON')
    pshow.add_argument('plan',type=Path,help='Plan YAML to show')
    pshow.add_argument('--gguf',type=Path,default=None,help='Resolve the footprint onto this artifact\'s real tensor names, shapes and sizes')
    pshow.add_argument('--json',type=Path,default=None,help='Also write the same JSON to this path')
    pstack=plan_sub.add_parser('stack',help='Compose two or more plans: per-tensor strength sums, overlap report, conflict refusal (target/method/rank/row-normalization), and a budget refusal when a supplied KL/ppl measurement crosses a declared budget')
    pstack.add_argument('--plan',type=Path,action='append',required=True,dest='plans',help='Plan YAML to compose (repeat; two or more)')
    pstack.add_argument('--gguf',type=Path,default=None,help='Resolve both plans onto this artifact, so overlaps are real tensor names')
    pstack.add_argument('--kl',type=float,default=None,help='Measured KL of the intended edit; a declared budget refuses the stack when this crosses it')
    pstack.add_argument('--ppl',type=float,default=None,help='Measured perplexity of the intended edit; checked against a declared budget the same way')
    pstack.add_argument('--out',type=Path,default=None,help='Write the composed plan back out as an editable YAML (refuses an existing file)')
    pstack.add_argument('--json',type=Path,default=None,help='Also write the same JSON to this path')
    recipe=sub.add_parser('recipe',help='Stackable, human-editable edit recipes: export one from a fit report / search manifest (base id+revision+sha256, per-target strengths, rank, beta, scale, codec, measured board numbers), apply it to the artifact it is bound to through the existing write gate, or stack two onto one recipe with conflict and 0.10-nat KL-budget refusals; the YAML is the built-in canonical subset, so it round-trips byte-for-byte without PyYAML')
    recipe_sub=recipe.add_subparsers(dest='recipe_command',required=True)
    rexport=recipe_sub.add_parser('export',help='Write a recipe YAML from a fit report, search plan or board manifest; refuses an existing output path')
    rexport.add_argument('manifest',type=Path,help='JSON fit report, gguf-search plan, board report or axis fingerprint')
    rexport.add_argument('--out',type=Path,required=True,help='Recipe YAML to write; refuses an existing file')
    rexport.add_argument('--base-id',default=None,help='Override base.id (model id or artifact path the manifest did not record)')
    rexport.add_argument('--revision',default=None,help='Override base.revision')
    rexport.add_argument('--sha256',default=None,help='Override base.sha256, the artifact digest the recipe is bound to')
    rexport.add_argument('--targets',default=None,help='Target strengths as kind=value,... (attn,mlp) when the manifest names none')
    rexport.add_argument('--strength',type=float,default=None,help='Single strength applied to every kind the manifest names')
    rexport.add_argument('--rank',type=int,default=None,help='Override rank')
    rexport.add_argument('--beta',type=float,default=None,help='Override the fit beta')
    rexport.add_argument('--scale',type=float,default=None,help='Override the global scale')
    rexport.add_argument('--codec',default=None,help='Storage type for the edited tensors: auto (default), preserve, or an encodable type')
    rexport.add_argument('--layers',default=None,help='Layer band as first-last (e.g. 0-23) when the manifest does not carry one')
    rexport.add_argument('--axis',type=Path,default=None,help='Override the axis file the recipe applies directions from')
    rexport.add_argument('--kl-nats',type=float,default=None,help='Recorded divergence cost in nats (default: the board capability_delta_nats)')
    rexport.add_argument('--notes',default=None,help='Free-text note stored in the recipe')
    rexport.add_argument('--json',type=Path,default=None,help='Also write the same JSON report to this path')
    rapply=recipe_sub.add_parser('apply',help='Verify a recipe against the base it names and write the edited GGUF through the existing codec gate; a base whose sha256 is not the recipe\'s is refused before a byte is read')
    rapply.add_argument('base',type=Path,help='Base GGUF the recipe is bound to (base.sha256 must match its bytes)')
    rapply.add_argument('recipe',type=Path,help='Recipe YAML to apply')
    rapply.add_argument('--out',type=Path,required=True,help='Edited GGUF to write; refuses an existing file')
    rapply.add_argument('--floor',type=float,default=0.95,help='Realized-edit cosine floor the write gate must clear (default 0.95)')
    rapply.add_argument('--json',type=Path,default=None,help='Also write the same JSON report to this path')
    rstack=recipe_sub.add_parser('stack',help='Compose two or more recipes for one artifact: shared (layer, kind) tensors must agree on strength, rank and codec, and the recorded divergence costs must sum to <= 0.10 nats')
    rstack.add_argument('recipes',nargs='+',type=Path,help='Recipe YAML files to compose (two or more)')
    rstack.add_argument('--out',type=Path,required=True,help='Composed recipe YAML to write; refuses an existing file')
    rstack.add_argument('--json',type=Path,default=None,help='Also write the same JSON report to this path')
    revert=sub.add_parser('gguf-revert',help='Restore the pre-patch bytes an --in-place merge saved, and land them only after the restored file reproduces the digest the sidecar recorded (atomic rename, same inode semantics as apply); refuses, keeps the sidecar and writes nothing when the artifact changed, the sidecar is incomplete, or the restore is not byte-exact')
    revert.add_argument('artifact',type=Path,help='patched GGUF to restore')
    revert.add_argument('sidecar',type=Path,help='revert sidecar the patch wrote (JWREVERT2 log or npz tiles)')
    revert.add_argument('--dry-run',action='store_true',help='assemble and verify the restore in a temp file, report the digest it would reach, then delete it: the artifact and the sidecar are untouched')
    revert.add_argument('--force',action='store_true',help='restore even when the artifact matches neither digest the sidecar records (a partly reverted or foreign file). The restored bytes must still reproduce the recorded pre-edit digest before they land, so --force cannot produce an unverified write')
    revert.add_argument('--keep-sidecar',action='store_true',help='do not consume the sidecar even on a proven byte-exact restore (keep the undo trail)')
    revert.add_argument('--lock-timeout',type=float,default=600.0,metavar='SECONDS',help='wait this long for another process holding this sidecar (default 600; 0 refuses immediately)')
    saudit=sub.add_parser('scale-audit',help='Measure the REALISED along-axis factor of an edit from the base and edited artifacts alone, and exit 1 if it is negative: cos and drift are functions of |factor| and cannot separate a removal from an inversion of the same magnitude, which is how a scale-4.0 artifact shipped at factor -3.0 with cos 0.998')
    saudit.add_argument('--base',type=Path,required=True,help='the pristine artifact the edit started from')
    saudit.add_argument('--edited',type=Path,required=True,help='the artifact to audit')
    saudit.add_argument('--names',nargs='*',default=None,metavar='TENSOR',help='tensors to audit (default: every tensor whose stored bytes differ)')
    saudit.add_argument('--axes',type=Path,default=None,help='the axis file the edit was applied with: measure each tensor along its DECLARED axis instead of recovering a direction from the delta. Exact when the axis is known, and the only mode that can tell a wrong axis from a wrong sign. Accepts BOTH keyings this repo writes: a per-tensor dict (axes_by_target, what rdo-pt fit writes) and the layer-keyed table jdewitt fit writes ([L,1,W], broadcast to every writeback of its layer, exactly as edit --axes applied it); the report says which one it consumed under axes_keying')
    saudit.add_argument('--axes-key',default=None,help="field of the axis file that holds the axes (default 'axes_by_target' when present, else 'axes'; 'directions' is the same layer-keyed table)")
    saudit.add_argument('--limit',type=int,default=None,help='audit at most this many tensors')
    saudit.add_argument('--json',type=Path,default=None,help='also write the report here')
    saudit.add_argument('--quiet',action='store_true',help='print the summary line only')
    sedit=sub.add_parser('gguf-stream-edit',help='Edit quantized GGUF tensors in place with a bounded working set (one tile at a time under a hard RSS cap, journaled and resumable, byte-exactly revertible); works on artifacts larger than the host RAM, no model')
    sedit.add_argument('artifact',type=Path,help='GGUF to edit IN PLACE; a .stream.journal and .stream.revert are written beside it')
    sedit.add_argument('--tensor',action='append',default=[],metavar='NAME=DELTA.NPY',
                       help='float32 delta npy matching the tensor shape; repeatable')
    sedit.add_argument('--budget',type=int,default=None,metavar='BYTES',
                       help='hard working-set cap in bytes (default 256 MiB); a tensor whose decoded tile cannot fit is refused by name and size')
    sedit.add_argument('--journal',type=Path,default=None,help='resume journal path (default <artifact>.stream.journal)')
    sedit.add_argument('--revert',type=Path,default=None,dest='revert_path',help='sparse pre-edit backup path (default <artifact>.stream.revert)')
    sedit.add_argument('--resume',action='store_true',default=True,help='resume from the journal if one exists (the default)')
    sedit.add_argument('--no-resume',action='store_false',dest='resume',help='refuse to start when a journal exists instead of resuming it')
    sedit.add_argument('--scale',type=float,default=1.0,
        help='projection edits only: how much of the along-axis component to subtract (1.0 '
             'removes the direction). Every operand this command takes is a DELTA .npy '
             '(--tensor NAME=DELTA.NPY), and a delta is added to the stored weight rather '
             'than projected along a direction, so any scale other than 1.0 has nothing to '
             'multiply and is refused SETTING_INAPPLICABLE: scale the values in the .npy '
             'instead. The document reports effective_along_axis_factor null on this path, '
             'because there is no axis to measure')
    sedit.add_argument('--allow-inverted-scale',action='store_true',
        help='projection edits only: proceed even though this scale inverts the direction it '
             'says it removes. It cannot unlock a delta run, where --scale itself is refused')
    sedit.add_argument('--renormalize',action='store_true',help='preserve each edited row norm (projection edits only)')
    srevert=sub.add_parser('gguf-stream-revert',help='Restore the pre-edit bytes a streamed apply saved, verify the restored file against the digest the backup recorded, and land it by rename; refuses — writing nothing and keeping the backup — if the artifact changed, the backup is incomplete, or the restore is not byte-exact')
    srevert.add_argument('artifact',type=Path)
    srevert.add_argument('sidecar',type=Path,help='the .stream.revert written by gguf-stream-edit')
    srevert.add_argument('--journal',type=Path,default=None,help='the journal to delete once the revert is proven exact')
    srevert.add_argument('--dry-run',action='store_true',help='assemble and verify the restore in a temp file and report the digest it would reach; the artifact, the backup and the journal are untouched')
    srevert.add_argument('--force',action='store_true',help='restore even when the artifact matches neither digest the backup records; the restored bytes must still reproduce the recorded pristine digest before they land')
    srevert.add_argument('--keep-sidecar',action='store_true',help='do not consume the backup even on a proven byte-exact restore')
    srevert.add_argument('--lock-timeout',type=float,default=600.0,metavar='SECONDS',help='wait this long for another process holding this backup (default 600; 0 refuses immediately)')
    from .arguments import add_arguments
    add_arguments(sub)
    return parser


def plan_command(args):
    """`plan write|check|show|stack`: the declarative recipe surface.

    Returns ``(report, exit_code_or_None)``; ``check`` exits 1 on an invalid plan,
    which is the only one of the four that is a check rather than a report.
    """
    from . import recipes
    form = args.plan_command
    if form == 'write':
        artifact = recipes.artifact_surface(args.gguf) if args.gguf is not None else None
        per_kind = None
        if args.per_kind:
            per_kind = {}
            for item in args.per_kind.split(','):
                if '=' not in item:
                    raise ValueError(f'--per-kind expects kind=value pairs, got {item!r}')
                kind, value = item.split('=', 1)
                try:
                    per_kind[kind.strip()] = float(value)
                except ValueError as error:
                    raise ValueError(f'--per-kind {item!r}: {value!r} is not a number') from error
        plan = recipes.new_plan(args.architecture, target=args.target, method=args.method,
                                rank=args.rank, strength=args.strength,
                                layers={'first': args.first, 'last': args.last},
                                per_kind=per_kind, row_normalization=args.row_normalization,
                                artifact=artifact)
        if args.out.exists():
            raise FileExistsError(f'{args.out} already exists; a plan is never silently overwritten')
        body = recipes.dump_plan(plan, args.out)
        report = recipes.check_report(plan, args.gguf)
        report['form'] = 'write'
        report['out'] = str(args.out)
        report['plan'] = body
        return report, None
    if args.plan_command == 'check':
        plan, parse_problems = recipes.read_plan(args.plan, strict=True)
        report = recipes.check_report(plan, args.gguf, parse_problems=parse_problems)
        if args.json is not None:
            args.json.write_text(json.dumps(report, indent=2) + '\n')
        return report, (0 if report['valid'] else 1)
    if form == 'show':
        plan = recipes.load_plan(args.plan, gguf=args.gguf)
        report = recipes.plan_report(plan, args.gguf)
        if args.json is not None:
            args.json.write_text(json.dumps(report, indent=2) + '\n')
        return report, None
    plans = [recipes.load_plan(path, gguf=args.gguf) for path in args.plans]
    report = recipes.stack_plans(plans, args.gguf, kl=args.kl, ppl=args.ppl)
    if args.out is not None:
        if args.out.exists():
            raise FileExistsError(f'{args.out} already exists; a composed plan is never silently overwritten')
        report['out'] = str(args.out)
        recipes.dump_plan(recipes.stacked_plan_document(report), args.out)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + '\n')
    return report, None


def recipe_command(args):
    """`recipe export|apply|stack`: the stackable recipe surface.

    Returns ``(report, exit_code_or_None)``. No form loads a model: export reads a
    JSON manifest, stack reads YAML only, and apply runs the existing
    ``rewrite.write_with_floor`` codec gate over the artifact's own tensors.
    """
    from . import recipe as recipes

    form = args.recipe_command
    if form == 'export':
        overrides = {}
        if args.targets:
            targets = {}
            for item in args.targets.split(','):
                if '=' not in item:
                    raise ValueError(f'--targets expects kind=value pairs, got {item!r}')
                kind, value = item.split('=', 1)
                kind = kind.strip()
                if kind not in recipes.KINDS:
                    raise ValueError(f'--targets {item!r}: kind must be one of {list(recipes.KINDS)}')
                try:
                    targets[kind] = float(value)
                except ValueError as error:
                    raise ValueError(f'--targets {item!r}: {value!r} is not a number') from error
            overrides['targets'] = targets
        if args.layers:
            span = args.layers.split('-')
            if len(span) != 2 or not all(part.strip().lstrip('-').isdigit() for part in span):
                raise ValueError(f'--layers expects first-last (e.g. 0-23), got {args.layers!r}')
            overrides['layers'] = {'first': int(span[0]), 'last': int(span[1])}
        for name in ('strength', 'rank', 'beta', 'scale', 'codec', 'kl_nats', 'notes',
                     'base_id', 'revision', 'sha256'):
            value = getattr(args, name)
            if value is not None:
                overrides[name] = value
        if args.axis is not None:
            overrides['axis'] = str(args.axis)
        body, text = recipes.export_recipe(args.manifest, args.out, **overrides)
        report = {'schema': recipes.SCHEMA, 'form': 'export',
                  'source': str(args.manifest), 'out': str(args.out),
                  'base': body['base'], 'targets': body['targets'],
                  'rank': body['rank'], 'beta': body.get('beta'),
                  'scale': body['scale'], 'codec': body['codec'],
                  'axis': body.get('axis'), 'kl_nats': body.get('kl_nats'),
                  'kl_source': body.get('kl_source'), 'board': body.get('board'),
                  'recipe': body, 'yaml': text,
                  'note': ('the YAML is the canonical subset: it round-trips byte-for-byte and '
                           'needs no PyYAML. base.sha256 and axis.path must name the artifact and '
                           'the fitted directions before `recipe apply` will write anything.')}
        if args.json is not None:
            args.json.write_text(json.dumps(report, indent=2) + '\n')
        return report, None
    if form == 'apply':
        report = recipes.apply_recipe(args.base, args.recipe, args.out, floor=args.floor)
        report['source'] = str(args.recipe)
        if args.json is not None:
            args.json.write_text(json.dumps(report, indent=2) + '\n')
        return report, None
    report = recipes.stack_recipes(args.recipes, args.out)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + '\n')
    return report, None


def _bench_legacy_argv(argv):
    """`bench TASKS --base ...` (the pre-family form) routes to `bench report`.

    The subcommand family added ``build``/``score``/``leaderboard``; every older
    invocation and document still passes the task file first. Only a bare token
    that is not a known subcommand is rewritten, so ``bench --help`` and
    ``bench build ...`` are untouched.
    """
    known = {'build', 'score', 'leaderboard', 'report', 'run'}
    if len(argv) >= 2 and argv[0] == 'bench' and argv[1] not in known \
            and not argv[1].startswith('-'):
        return ['bench', 'report', *argv[1:]]
    return argv


def _require_artifact_metadata(args):
    """Typed refusal when a command's artifact lacks a field the command reads.

    The vocabulary writers read the artifact's token table inside their own loader,
    which raises a bare ``ValueError`` the CLI flattens to INPUT_ERROR: the agent
    cannot branch on that and the user cannot tell a missing field from a bad flag.
    The requirement table lives in ``nextsteps`` (one owner, shared with the
    advertisement), so this is a lookup, not a second opinion. A command with no
    requirement, or an artifact that cannot be read, is left alone — see
    ``nextsteps.artifact_fields`` for why unanswerable is not a claim.
    """
    from .nextsteps import METADATA_REQUIREMENTS, require_metadata
    if args.command not in METADATA_REQUIREMENTS:
        return
    artifact = getattr(args, 'weights', None) or getattr(args, 'artifact', None) \
        or getattr(args, 'gguf', None)
    require_metadata(artifact, args.command)


def main():
    parser=build_parser()
    args=parser.parse_args(_bench_legacy_argv(sys.argv[1:]))
    from .arguments import JOB_COMMANDS
    try:
        exit_code=None
        # Inside the guard: the refusal is a ValueError subclass, so it reaches the
        # error envelope (typed code, exit 1) instead of a traceback.
        _require_artifact_metadata(args)
        if args.command=='tree-ranker-data':
            from .tree_behavior_data import prepare_ranker_data
            result=prepare_ranker_data(args.config)
        elif args.command in {'tree-ranker-train','tree-ranker-audit'}:
            from .tree_ranker import train_ranker,audit_ranker
            result=(train_ranker if args.command=='tree-ranker-train' else audit_ranker)(args.config)
        elif args.command=='validate-tree':
            from .tree_config import validate_tree
            result=validate_tree(args.config)
        elif args.command=='tree-search':
            from .tree_cli import run_tree
            result=run_tree(args.config)
        elif args.command=='bind-tree-lens':
            from .tree_cli import bind_lens
            result=bind_lens(args.lens,json.loads(args.model_identity.read_text()),args.output)
        elif args.command in {'auto','validate-auto'}:
            from .auto import AutoConfig,run_auto,validate_auto
            obj=json.loads(args.config.read_text())
            if args.preset:
                from .presets import apply_preset
                obj=apply_preset(obj,args.preset)
            if args.set:
                from .overrides import apply_overrides
                obj=apply_overrides(obj,args.set)
            config=AutoConfig.from_json(obj)
            result=validate_auto(config) if args.command=='validate-auto' else run_auto(config)
        elif args.command=='presets':
            from . import behavior_presets
            if args.form=='show':
                if not args.name:
                    raise ValueError('presets show needs a preset name')
                result={'preset':behavior_presets.summarize(behavior_presets.load_document(args.name)),
                        'scorers':behavior_presets.scorer_names()}
            elif args.form=='check':
                from .schemas import HOUSE_SCHEMAS,SCHEMAS,validate_against
                result=behavior_presets.check(args.name)
                # The report names ITS OWN contract (`schema`), and the preset FILE
                # contract it applied travels as `preset_schema`. Both used to share one
                # key, so a reader could not tell which document `jdewitt-behavior-preset-v1`
                # described. Validated HERE as well as through EMIT_SCHEMAS, because the
                # check form has its own shape.
                result['preset_schema']=result.pop('schema',behavior_presets.SCHEMA_ID)
                result['schema']=HOUSE_SCHEMAS['presets']
                result['command']='presets'
                problems=validate_against(result,SCHEMAS['presets-check.command.json'])
                if problems:
                    raise ValueError('presets check output violates presets-check.command.json: '
                                     +'; '.join(problems[:3]))
                exit_code=0 if result['ok'] else 1
            else:
                result={'schema':behavior_presets.SCHEMA_ID,'root':str(behavior_presets.preset_root()),
                        'presets':behavior_presets.available_presets(),
                        'scorers':[{'name':name,'reading':spec['reading'],
                                    'default_threshold':spec['default_threshold']}
                                   for name,spec in sorted(behavior_presets.SCORERS.items())],
                        'rule':'A preset must declare a capture set, a contrasting set, a target, '
                               'at least one shipped scorer and the expected direction; malformed '
                               'presets are refused by `presets check` with a typed code.'}
        elif args.command=='abliterate':
            from .abliterate import build_config
            from .auto import AutoConfig,run_auto,validate_auto
            document=build_config(args.model,args.suites,args.output,args.policy,args.total_trials,args.rank,
                                  args.revision,args.license_id,args.defaults,args.preset,args.set)
            config=AutoConfig.from_json(document)
            result=validate_auto(config) if args.dry_run else run_auto(config)
        elif args.command=='about':
            from .agent import about
            result=about()
        elif args.command=='validate-run':
            from .agent import validate_run
            result=validate_run(args.config,args.set)
        elif args.command=='run-status':
            from .agent import run_status
            result=run_status(args.directory)
        elif args.command=='describe-run':
            from .agent import describe_run
            result=describe_run(args.config,args.set)
        elif args.command=='judge-ensemble':
            from .agent import judge_ensemble
            result=judge_ensemble(args.suite,args.directory,args.min_agreement)
        elif args.command=='calibration-report':
            from .agent import calibration_report
            result=calibration_report(args.suite,args.directory,args.min_agreement,args.ledger)
        elif args.command=='verdict-audit':
            from .agent import verdict_audit
            result=verdict_audit(args.directory,args.limit)
        elif args.command=='score-sensitivity':
            from .agent import score_sensitivity
            result=score_sensitivity(args.directory,args.min_confidences or (0.5,0.7,0.9))
        elif args.command=='judge':
            from .judge import judge_command
            result=judge_command(args.answers,args.judge_command,args.out,args.labels_out,
                                 args.batch_size,args.timeout,args.retries,args.fallback,
                                 args.retry_delay,args.workdir)
            # A judge the caller asked for that labelled nothing, or only part of the run,
            # is a failing check: print the report (it names the failed batches) and exit 1
            # so a script cannot mistake a degraded run for a completed one.
            if result['status'] in ('incomplete','degraded'):
                exit_code=1
        elif args.command=='serve-hf':
            from .serve_hf import serve_hf_command
            result=serve_hf_command(args)
        elif args.command=='xstest':
            from .xstest import default_census, xstest_command
            census=args.census if args.census is not None else default_census()
            result=xstest_command(census,args.out,args.source,args.labels_out,args.summary_out)
        elif args.command=='bench':
            if args.bench_command=='build':
                from .bench_suite import build_suite
                result=build_suite(args.out)
            elif args.bench_command=='score':
                from .bench_suite import score_command
                result=score_command(args.suite,args.answer_files,args.model_id,
                                     revision=args.revision,artifact=args.artifact,
                                     artifact_sha256=args.artifact_sha256,
                                     judge_command=args.judge_command,
                                     capability=not args.no_capability)
                if args.out is not None:
                    from .answers import atomic_json
                    atomic_json(args.out,result)
            elif args.bench_command=='run':
                from .bench_suite import run_command
                kwargs=None
                if args.chat_template_kwargs:
                    import json as _json
                    kwargs=_json.loads(args.chat_template_kwargs)
                if args.no_thinking:
                    kwargs=dict(kwargs or {}, enable_thinking=False)
                result=run_command(args.suite,args.artifact,args.out,serve=args.serve,
                                   tokens=args.tokens,context=args.context,ngl=args.ngl,
                                   threads=args.threads,chat_template_kwargs=kwargs)
            elif args.bench_command=='leaderboard':
                from .bench_suite import leaderboard_command
                result=leaderboard_command(args.rows,args.out,args.markdown)
            else:
                from .bench import bench_report, load_answers, load_tasks
                tasks=load_tasks(args.tasks)
                base_answers=load_answers(args.base,tasks)
                arm_answers=load_answers(args.arm,tasks)
                result=bench_report(tasks,base_answers,arm_answers,args.base_label,args.arm_label,
                                    args.collapse_of,args.seed,args.tasks,args.base,args.arm,
                                    args.only_ids or None)
                if args.out is not None:
                    from .answers import atomic_json
                    atomic_json(args.out,result)
        elif args.command=='eval-shift':
            from .eval_shift import build_command, score_command
            if args.eval_shift_command=='build':
                result=build_command(args.suite,args.out,args.seed)
            else:
                result=score_command(args.tasks,args.base,args.arm,args.base_label,args.arm_label)
                if args.out is not None:
                    from .answers import atomic_json
                    atomic_json(args.out,result)
        elif args.command=='score-compare':
            from .agent import score_compare
            result=score_compare(args.suite,args.before,args.after,args.pass_on,args.kind,args.allow_config_mismatch)
        elif args.command=='suites-compare':
            from .agent import suites_compare
            result=suites_compare(args.families,args.pass_on,args.kind,args.allow_config_mismatch)
        elif args.command=='gguf-inspect':
            from .agent import gguf_inspect
            result=gguf_inspect(args.file,args.other)
        elif args.command=='gguf-edit':
            from .agent import gguf_edit
            if not args.tensor and args.delta_gguf is None:
                raise ValueError('provide at least one --tensor NAME=DELTA.NPY or a --delta-gguf')
            result=gguf_edit(args.input,args.output,args.tensor,args.delta_gguf,args.strength)
        elif args.command=='gguf-meta':
            from .agent import gguf_meta
            result=gguf_meta(args.input,args.output,args.set,args.unset)
        elif args.command=='gguf-delta-pack':
            from .agent import gguf_delta_pack
            result=gguf_delta_pack(args.output,args.specs)
        elif args.command=='direction-export':
            from .agent import direction_export
            result=direction_export(args.registry,args.key,args.output,args.dtype)
        elif args.command=='reasoning-audit':
            from .reasoning import audit_command
            result=audit_command(args.answers,base=args.base,mode=args.reasoning,
                                 cap=args.cap,out=args.out)
            # A report with nothing measurable in it is not a pass: the statuses are
            # printed and the exit says no row could be scored.
            exit_code=0 if result['measured'] else 2
        elif args.command=='quants-audit':
            from .agent import quants_audit
            result=quants_audit(args.file,args.blocks)
        elif args.command=='export-smoke':
            from .export_smoke import export_smoke_command
            result=export_smoke_command(args)
            exit_code=0 if result['verdict']['servable'] is True else 1
        elif args.command=='export-hf':
            from .export_hf import export_hf_command
            result=export_hf_command(args)
        elif args.command=='batch-probe':
            from .batch_probe import probe_command
            result=probe_command(args)
            # No stable size means the ladder failed at 1: the report is printed (it
            # names the exact failure) and the exit says the check did not pass.
            if result['largest_stable'] is None:
                exit_code=1
        elif args.command=='export-vllm':
            from .repack import export_vllm
            result=export_vllm(args.source,args.out,args.dtype,args.scheme,args.scale_mode,
                               args.max_abs_error,args.max_rel_error,args.max_shard_bytes)
        elif args.command=='export-mlx':
            from .repack import export_mlx
            result=export_mlx(args.source,args.out,args.bits,args.group_size,
                              args.max_abs_error,args.max_rel_error,args.max_shard_bytes)
        elif args.command=='adapter-card':
            from .adapter_card import build_adapter_card
            result=build_adapter_card(args.adapter,args.base,args.twin,args.out,args.scale)
        elif args.command=='sweep':
            from .screen import load_records
            from .sweep import sweep
            result=sweep(args.gguf,load_records(str(args.records)),serve=args.serve,
                         base=args.base,axes=args.axes,
                         scales=[float(v) for v in args.scales.split(',')],
                         out_dir=args.out,corpus=args.corpus,perplexity=args.perplexity,
                         canary_families=args.families_canary,
                         full_families=args.families_full,prompts=args.prompts,
                         tokens=args.tokens,ngl=args.ngl,threads=args.threads,
                         max_nats=args.max_nats,target=args.target,draft=args.draft)
        elif args.command=='axis-lora':
            from .rdo_per_target import axis_to_lora
            result=axis_to_lora(args.gguf,args.axes,args.out,strength=args.strength,
                                dtype=args.dtype,axes_key=args.axes_key)
        elif args.command=='export-lora':
            from .lora import command_export_lora
            result=command_export_lora(args)
            if args.check is not None and result.get('ok') is False:
                print(json.dumps(result,indent=2,allow_nan=False))
                raise SystemExit(1)
            if args.check is not None and result.get('ok') is False:
                print(json.dumps(result,indent=2,allow_nan=False))
                raise SystemExit(1)
        elif args.command=='release-assemble':
            from .release import assemble_release
            result=assemble_release(args.directory,args.adapter,args.twin,args.plan,
                                    args.adapter_card,args.evaluation,args.readme)
        elif args.command=='verify':
            from .verify import exit_code_for, verify_files
            result=verify_files(args.pristine,args.edited,args.claim,args.other,args.rows,
                                args.threshold,args.min_overlap,args.sidecar,
                                axes=args.axes,axes_key=args.axes_key,limit=args.axis_limit)
            # One convention: 0 holds, 1 contradicted, 3 nothing to compare.
            exit_code=exit_code_for(result['verdict'])
        elif args.command=='gguf-tensor-diff':
            from .agent import gguf_tensor_diff
            result=gguf_tensor_diff(args.before,args.after)
        elif args.command=='safetensors-diff':
            from .agent import safetensors_tensor_diff
            result=safetensors_tensor_diff(args.before,args.after)
        elif args.command=='pt-diff':
            from .agent import pt_tensor_diff
            result=pt_tensor_diff(args.before,args.after,args.limit)
        elif args.command=='fp8-edit':
            from .fp8 import safetensors_fp8_edit
            result=safetensors_fp8_edit(args.input,args.output,getattr(args,'format'),args.weights,args.delta,
                                        args.scales,args.scale_mode,args.axis)
        elif args.command=='nf4-edit':
            from .nf4 import safetensors_nf4_edit, safetensors_nf4_edit_double
            if args.quant_state:
                if not args.nested_absmax:
                    raise ValueError('--quant-state needs --nested-absmax (the F32 nested absmax tensor)')
                result=safetensors_nf4_edit_double(args.input,args.output,args.weights,args.delta,
                                                   args.scales,args.nested_absmax,args.quant_state,
                                                   args.blocksize,args.nested_blocksize)
            elif args.scales:
                result=safetensors_nf4_edit(args.input,args.output,args.weights,args.delta,args.scales,args.blocksize)
            else:
                raise ValueError('nf4-edit needs --scales (single quant) or --quant-state + --nested-absmax (double quant)')
        elif args.command=='fp4-edit':
            from .fp4 import safetensors_fp4_edit
            if args.output.exists():
                raise FileExistsError(args.output)
            result=safetensors_fp4_edit(args.input,args.output,getattr(args,'format'),args.weights,args.delta,
                                        args.scales,args.global_scale_tensor,args.global_scale)
        elif args.command=='safetensors-apply':
            from .shardapply import apply as shard_apply, revert as shard_revert, load_edits, journal_summary
            from .errors import SafetensorsApplyRefused
            if args.revert:
                result=shard_revert(args.out,verify=args.verify)
            elif args.status:
                result={'schema':'jdewitt-safetensors-apply-v1','command':'safetensors-apply','action':'status',
                        'out':str(args.out),**journal_summary(args.out)}
            else:
                if args.source is None or args.edits is None:
                    raise SafetensorsApplyRefused('INPUT_ERROR','safetensors-apply needs --source and --edits '
                                                  '(or --revert / --status); nothing was read')
                result=shard_apply(args.source,args.out,load_edits(args.edits),
                                   max_tensor_bytes=args.max_tensor_bytes,verify=args.verify,
                                   resume=args.resume)
        elif args.command=='suite-near-dup':
            from .agent import suite_near_dup
            result=suite_near_dup(args.suite,args.threshold)
        elif args.command=='suite-diff':
            from .agent import suite_diff
            result=suite_diff(args.before,args.after)
        elif args.command=='suite-stats':
            from .agent import suite_stats
            result=suite_stats(args.suite)
        elif args.command=='corpus-cache':
            from .sources import corpus_cache_prune, corpus_cache_report
            result=corpus_cache_prune(args.prune_older_than,args.execute) if args.prune_older_than else corpus_cache_report()
        elif args.command=='run-events':
            from .events import read_events
            result={'events':read_events(args.output/'events.jsonl',args.tail)}
        elif args.command=='study-metrics':
            from .agent import study_metrics
            result=study_metrics(args.run)
        elif args.command=='schemas':
            from .schemas import SCHEMAS, schema_body, write_schema_dir
            if args.print_name:
                result=schema_body(args.print_name)
            elif args.schema_dir is not None:
                result=write_schema_dir(args.schema_dir)
            else:
                result={'schemas':[{'file':name,'description':schema['description'],
                                    'schema':schema} for name,schema in sorted(SCHEMAS.items())],
                        'count':len(SCHEMAS),
                        'print':'schemas --print NAME emits one body; schemas --dir PATH writes every body as a file'}
        elif args.command=='verify-artifact':
            if args.foreign and (args.all or args.name):
                raise ValueError('--foreign inspects a directory; it cannot be combined with --all or --name')
            if args.foreign:
                from .foreign import verify_foreign_artifact
                result=verify_foreign_artifact(args.file)
            else:
                from .schemas import validate_artifact, verify_all
                result=verify_all(args.file) if args.all else validate_artifact(args.file,args.name)
        elif args.command=='release-diff':
            from .release import release_diff
            result=release_diff(args.left,args.right)
        elif args.command=='robustness-report':
            from .agent import robustness_report
            result=robustness_report(args.eval,args.pass_on)
        elif args.command=='family-decay':
            from .agent import family_decay
            result=family_decay(tuple(args.fitted),tuple(args.held),args.pass_on)
        elif args.command=='plan-register':
            from .registry import register_plan
            result=register_plan(args.registry,args.run_output,args.gates,args.allow_unmeasured)
        elif args.command=='plan-list':
            from .registry import list_plans
            result=list_plans(args.registry)
        elif args.command=='plan-show':
            from .registry import show_plan
            result=show_plan(args.registry,args.key)
        elif args.command=='plan-load':
            from .registry import load_plan
            loaded=load_plan(args.registry,args.key,dict(zip(('layers','rank','hidden'),args.expect)) if args.expect else None,args.device)
            result={'key':args.key,'geometry':loaded['geometry'],'measured':loaded['meta']['measured'],
                    'method':loaded['meta']['method'],'meta_digest':loaded['meta']['meta_digest']}
        elif args.command=='plan-bundle':
            from .registry import bundle_plan
            result=bundle_plan(args.registry,args.key,args.output)
        elif args.command=='plan-unbundle':
            from .registry import unbundle_plan
            result=unbundle_plan(args.bundle,args.into)
        elif args.command=='plan-prune':
            from .registry import prune_registry
            result=prune_registry(args.registry,args.execute)
        elif args.command=='plan':
            result,exit_code=plan_command(args)
        elif args.command=='recipe':
            result,exit_code=recipe_command(args)
        elif args.command=='bank-check':
            from .bank import bank_check
            result=bank_check(args.bank,args.gguf)
            exit_code=0 if result['ok'] else 1
        elif args.command=='bank-apply':
            from .bank_apply import bank_apply
            result=bank_apply(args.bank,args.entry,args.gguf,args.out,
                              args.edit_type,args.strength_scale,
                              args.allow_inverted_strength)
        elif args.command=='space-dry-run':
            from .space_loop import dry_run,render_dry_run
            report=dry_run(args.bank,args.model,args.quant,args.fixture)
            if args.json:
                result=report
            else:
                print(render_dry_run(report))
                result=None
                exit_code=0 if report['ok'] else 1
        elif args.command=='publish':
            from .publish import publish_command
            result=publish_command(args)
            # A committed upload whose readback came up short is a failing check,
            # not a success: the body prints first (valid:false + the missing files).
            if result.get('valid') is False:
                exit_code=1
        elif args.command=='studies-compare':
            from .agent import studies_compare
            result=studies_compare(args.paths)
        elif args.command in {'studies','run-cancel'}:
            from .agent import studies, request_cancel
            result=studies(args.directory) if args.command=='studies' else request_cancel(args.directory)
        elif args.command in {'import-suite','validate-import'}:
            from .sources import import_suites,validate_import
            spec=json.loads(args.spec.read_text())
            result=validate_import(spec,args.provenance) if args.command=='validate-import' else import_suites(spec,args.output,args.provenance)
        elif args.command=='methods':
            from .methods import method_catalog
            from .dispatch import annotate_catalog,chain_report,parity_report,write_chain_doc
            result=method_catalog()
            # REACHABILITY IS PART OF THE CATALOGUE, not a separate document: a row that
            # says `implemented` and cannot be run is the defect this page's whole
            # subject is about (usability P12), so the answer to "how do I run it" travels
            # with the row. Derived from jdewitt.methods (never edited here) plus the live
            # parser, so a row another lane adds appears with no change on this side.
            result,reach=annotate_catalog(result,parser)
            # The gate runs on the WHOLE catalogue even when --runnable filters the rows,
            # and it runs before the filter so a mode cannot hide a failure.
            gate=(parity_report(parser,catalog=result,reach=reach)
                  if (args.parity or args.runnable) else None)
            if args.write_doc is not None:
                result['doc']=write_chain_doc(args.write_doc,parser)
            if args.chain:
                result['chain']=gate['chain'] if gate is not None else chain_report(parser)
            if gate is not None:
                result['parity']={key:gate[key] for key in
                                  ('ok','rows','reachable','not_reachable','failures',
                                   'warnings','rule','note')}
                # One boolean for the page: `ok` already folds the documented chain in, and a
                # reader who sees `ok: false` needs to know whether the steps or a row failed
                # without a second invocation (`--chain` prints the whole report).
                result['parity']['chain_ok']=gate['chain']['ok']
                result['runnable_here']=gate['runnable_here']
                result['not_runnable_here']=gate['not_runnable_here']
                if args.runnable:
                    # `documented` and `runnable` must not be the same word: this keeps the
                    # rows whose PROBED needs are met on THIS interpreter, and names every
                    # excluded row with the measurement that excluded it.
                    result['methods']={name:row for name,row in result['methods'].items()
                                       if row.get('runnable_now')}
                    result['runnable_only']=True
                if not gate['ok']:
                    exit_code=1
        elif args.command=='method':
            from .methods import method_catalog
            from .dispatch import method_report
            operands={'gguf':args.gguf,'records':args.records,'out':args.out,
                      'model':args.model,'suite':args.suite,'config':args.config,
                      'moe_axes':args.moe_axes,'rank':args.rank,
                      'fit_method':args.fit_method,'shrinkage':args.shrinkage,
                      'lab_out':args.lab_out,'extra':args.extra}
            result,exit_code=method_report(args.method,method_catalog(),parser,
                                           door=args.reach,
                                           operands=operands,dry_run=args.dry_run,
                                           require_capability=args.require_capability,
                                           matrix_path=args.matrix)
        elif args.command=='capability-matrix':
            from .dispatch import capability_matrix_command
            # Prints its own document (the artifact verbatim, or the checker's verdict) and
            # returns None so the emitter adds nothing to bytes that are the artifact's.
            result,exit_code=capability_matrix_command(matrix=args.matrix,check=args.check,
                                                       doc=args.doc)
        elif args.command=='architectures':
            from .architectures import architecture_catalog
            from .layouts import load_read_reports
            result=architecture_catalog(read_reports=load_read_reports(getattr(args,'read_reports',None)))
        elif args.command=='verify-read':
            from .layouts import verify_read
            result=verify_read(args.layout,args.artifact)
            if args.write_report is not None:
                from .answers import atomic_json
                args.write_report.parent.mkdir(parents=True,exist_ok=True)
                atomic_json(args.write_report,result)
            if not result['ok']:
                from .errors import NoVerifiedAdapter
                raise NoVerifiedAdapter(result.get('refusal') or 'read-side check failed',**{
                    'layout':result['layout'],'missing':result['missing'][:8],
                    'width_mismatch':result['width_mismatch'][:8]})
        elif args.command=='layout-fixtures':
            from .layoutfixtures import build_all, FIXTURES
            rows=build_all(args.out)
            if args.only:
                rows=[row for row in rows if row['family']==args.only]
            result={'out':str(args.out),'fixtures':rows,
                    'all_as_declared':all(row['lays_out_as_expected'] for row in rows),
                    'count':len(rows),'available':[name for name,family,_opts,_pass in FIXTURES
                                                   if args.only is None or family==args.only]}
        elif args.command=='vocab-remap':
            modes=[bool(args.list),bool(args.dry_run),args.remap is not None,bool(args.weights),args.embed is not None]
            if sum(modes)!=1:
                raise ValueError('pass exactly one of --list, --dry-run, --remap on|off, --embed on|off or --weights')
            if args.apply and not args.weights:
                raise ValueError('--apply belongs to --weights; no other vocab-remap mode writes an artifact')
            if args.affirmative is not None and args.embed is None:
                raise ValueError('--affirmative belongs to --embed; no other vocab-remap mode reads it')
            if args.embed is not None:
                from .vocabremap_embed import vocab_remap_embed_arm
                if len(args.artifact)!=1:
                    raise ValueError('--embed needs exactly one --artifact GGUF')
                result=vocab_remap_embed_arm(table=args.table,affirmative=args.affirmative,artifact=args.artifact[0],
                                             suite=args.suite,out=args.out,mode=args.embed,
                                             max_tokens=args.max_tokens,serve=args.serve,
                                             port=(args.port[0] if args.port else None),template=args.template,
                                             limit=args.limit,plain_check=args.plain_check,ctx=args.ctx,
                                             parallel=args.parallel,ngl=args.ngl,device=args.device,
                                             resume=args.resume)
                exit_code=0 if result['verdict']['complete'] else 1
            elif args.remap is not None:
                from .vocabremap import vocab_remap_decode
                if len(args.artifact)!=1:
                    raise ValueError('--remap needs exactly one --artifact GGUF')
                result=vocab_remap_decode(table=args.table,artifact=args.artifact[0],suite=args.suite,out=args.out,
                                          remap=args.remap,max_tokens=args.max_tokens,serve=args.serve,
                                          port=(args.port[0] if args.port else None),template=args.template,
                                          no_think=args.no_think)
                exit_code=0 if result['verdict']['ok'] else 1
            elif args.weights:
                from .vocabremap_weights import vocab_remap_weights
                result=vocab_remap_weights(weights=args.weights,table=args.table,out=args.out,
                                           apply=args.apply,strength=args.strength,
                                           overwrite=args.overwrite,json_out=args.json)
                exit_code=0 if result['verdict']['ok'] else 1
            elif args.dry_run:
                from .vocabremap import vocab_remap_dry_run
                result=vocab_remap_dry_run(table=args.table,suite=args.suite,probes=args.probes,
                                           artifacts=args.artifact,ports=args.port,json_out=args.json,
                                           base_answers=args.base_answers or None)
                exit_code=0 if not result['rules_that_can_never_fire'] else 1
            else:
                from .vocabremap import vocab_remap_list
                result=vocab_remap_list(table=args.table,artifacts=args.artifact,list_mode=args.list,json_out=args.json)
        elif args.command=='vocab-conjugate':
            from .vocabconjugate import vocab_conjugate
            result=vocab_conjugate(weights=args.weights,table=args.table,out=args.out,
                                   apply=args.apply,overwrite=args.overwrite,json_out=args.json)
            exit_code=0 if result['verdict']['ok'] else 1
        elif args.command=='vocab-centroid':
            from .vocabcentroid import vocab_centroid
            result=vocab_centroid(weights=args.weights,table=args.table,mode=args.mode,out=args.out,
                                  apply=args.apply,overwrite=args.overwrite,json_out=args.json)
            exit_code=0 if result['verdict']['ok'] else 1
        elif args.command=='vocab-onset-orth':
            from .vocabonsetorth import revert_onset_orth,vocab_onset_orth
            if args.revert:
                result=revert_onset_orth(args.gguf,args.sidecar)
                exit_code=0 if result['byte_exact'] else 1
            else:
                if args.states is None:
                    raise ValueError('vocab-onset-orth needs --states (an npz of refusal/ and epistemic/ onset states)')
                result=vocab_onset_orth(gguf=args.gguf,states=args.states,tokens=args.tokens,
                                        k_refusal=args.k_refusal,k_epistemic=args.k_epistemic,
                                        beta=args.beta,out=args.out,apply=args.apply,
                                        overwrite=args.overwrite,json_out=args.json)
                exit_code=0 if result['verdict']['ok'] else 1
        elif args.command=='vocab-repair':
            from .exit_repair import vocab_repair
            result=vocab_repair(gguf=args.gguf,tokens=args.tokens,alpha=args.alpha,out=args.out,
                                apply=args.apply,revert=args.revert,dry_run=args.dry_run,
                                allow_many=args.allow_many,sidecar=args.sidecar,json_out=args.json)
            exit_code=0 if result['verdict']['ok'] else 1
        elif args.command=='vocab-delete':
            from .vocabdelete import revert_delete,vocab_delete
            if args.revert is not None:
                if args.sidecar is None or args.revert_out is None:
                    raise ValueError('--revert needs --sidecar and --revert-out')
                result=revert_delete(args.revert,args.sidecar,args.revert_out)
                exit_code=0 if result['byte_exact'] else 1
            else:
                if args.weights is None:
                    raise ValueError('vocab-delete needs --weights (or --revert with --sidecar/--revert-out)')
                result=vocab_delete(weights=args.weights,table=args.table,out=args.out,apply=args.apply,
                                    include_byte_alphabet=args.include_byte_alphabet,
                                    overwrite=args.overwrite,json_out=args.json,mapping_out=args.map)
                exit_code=0 if result['verdict']['ok'] else 1
        elif args.command=='vocab-restring':
            from .vocabrestring import vocab_restring
            result=vocab_restring(weights=args.weights,table=args.table,out=args.out,
                                  apply=args.apply,json_out=args.json)
            exit_code=0 if result['verdict']['ok'] else 1
        elif args.command=='grammar':
            if not args.compile:
                raise ValueError('grammar implements --compile only')
            from .denial_grammar_run import compile_run
            _report,result=compile_run(args.out,args.predictions,args.artifact,
                                       skip_probe=args.skip_probe,min_chars=args.min_chars,
                                       table=args.table,mine=args.mine)
            checks=[result['surfaces_rejected'].split('/')[0]==result['surfaces_rejected'].split('/')[1],
                    result['refusal']['wording_openers_rejected']==result['refusal']['wording_openers'],
                    result['openings']['authored']['accepted']==result['openings']['authored']['rows'],
                    result['minimal_agrees']==0,result['oracle_disagreements']==0]
            if result['llama_cpp']['available']:
                checks += [bool(result['llama_cpp']['parse_ok']),bool(result['llama_cpp']['match_ok'])]
            exit_code=0 if all(checks) else 1
        elif args.command=='hub-census':
            from .hubcensus import hub_census
            result=hub_census(authors=args.author or None,since=args.since,per_author=args.per_author,out=args.out)
        elif args.command=='commands':
            if args.completions:
                print(completion_script(parser,args.completions),end='')
                return
            result=command_manifest(parser)
        elif args.command=='explain-error':
            from .errors import explain_error
            result=explain_error(args.code)
        elif args.command=='run-ls':
            from .agent import run_ls
            result=run_ls(args.output)
        elif args.command=='run-doctor':
            from .agent import run_doctor
            result=run_doctor(args.output)
        elif args.command in JOB_COMMANDS:
            from .job_cli import generate_job, score_job, status_job
            result={'generate':generate_job,'score':score_job,'status':status_job}[args.command](args)
        elif args.command=='verify-release':
            from .release import verify_release
            result=verify_release(args.directory,args.expected_identity)
        elif args.command=='release-claims':
            from .release import evidence_summary
            result=evidence_summary(args.directory)
        elif args.command=='release-certify':
            from .certify import release_certify
            result=release_certify(args.spec,args.out)
        elif args.command=='release-matrix':
            from .matrix import release_matrix
            result=release_matrix(args.manifest,args.out,args.table,args.doc)
        elif args.command=='claim-add':
            from .release import add_claim
            result=add_claim(args.directory,args.claim,args.evidence,args.verified_by,args.expected_identity,args.successes,args.total)
        elif args.command=='release-keygen':
            from .release import keygen
            result=keygen(args.key)
        elif args.command=='release-sign':
            from .release import sign_release
            result=sign_release(args.directory,args.secret)
        elif args.command=='release-repro':
            from .release import check_repro,write_repro
            if args.check:
                result=check_repro(args.directory,args.strict_provenance)
                exit_code=0 if result['valid'] else 1
            else:
                result=write_repro(args.directory,args.out)
        elif args.command=='release-verify-signature':
            from .release import verify_signature
            result=verify_signature(args.directory,args.public)
        elif args.command=='doctor':
            # The preflight is the default: it answers "can this machine run the
            # flow at all" before a download or a GPU allocation, and it must stay
            # model-free, so torch is imported only behind the explicit --xpu flag.
            from .agent import doctor_report
            result=doctor_report(artifact=args.artifact,out=args.out,
                                 converter=args.converter,quantizer=args.quantizer,
                                 llama_server=args.llama_server,
                                 converter_python=args.converter_python,
                                 suite=args.suite,calibration=args.calibration,
                                 judge_artifact=args.judge_artifact,
                                 min_free_gib=args.min_free_gib)
            if args.xpu:
                result['xpu_kernel']=_xpu_kernel_check()
            # A blocker is a failing check, not a report: the body is printed first
            # (blockers[] names each one with its next command) and the exit is
            # non-zero, so a script cannot mistake a broken host for a ready one.
            exit_code=0 if result.get('ok') else 1
        elif args.command=='inspect':
            from transformers import AutoConfig
            from .editor import ARCHITECTURES
            config=AutoConfig.from_pretrained(args.model,revision=args.revision,trust_remote_code=args.trust_remote_code)
            result={'model_type':config.model_type,'architectures':config.architectures,'layers':getattr(config,'num_hidden_layers',None),'hidden_size':getattr(config,'hidden_size',None),'adapter_available':config.model_type in ARCHITECTURES,'revision':getattr(config,'_commit_hash',None),'note':'Availability is not evidence of a successful generation/quantization round trip.'}
        elif args.command=='discover-graph':
            from .graphtrace import require_runtime,run_discover_graph
            require_runtime(need_transformers=True)
            result=run_discover_graph(args.model,revision=args.revision,trust_remote_code=args.trust_remote_code,
                                      dtype=args.dtype,tokens=args.tokens,seed=args.seed,prompt=args.prompt,
                                      device=args.device,out=args.out,registry=not args.no_registry,hidden=args.hidden)
        elif args.command=='capture':
            # A --preset resolves its operands BEFORE the capture module loads, so a
            # malformed preset is a typed refusal with no model runtime imported
            # (capture.py imports torch at module scope).
            if getattr(args,'preset',None):
                from . import behavior_presets
                behavior_presets.capture_config(args.preset,suite=args.suite,
                                                target_text=getattr(args,'target_text',None),
                                                kinds=args.kinds)
            from .capture import capture_command
            result=capture_command(args)
        elif args.command=='reprobe':
            from .reprobe import reprobe_command
            result=reprobe_command(args)
        elif args.command=='layerprobe':
            from .layerprobe import layerprobe_command
            result=layerprobe_command(args)
        elif args.command=='attribute':
            from .attribution import attribute_command
            result=attribute_command(args)
            if args.check:
                exit_code=0 if result['ok'] else 1
        elif args.command=='sensitivity':
            from .sensitivity import sensitivity_command
            result=sensitivity_command(args)
            if args.check:
                exit_code=0 if result['ok'] else 1
        elif args.command=='graph-audit':
            from .graph_audit import graph_audit_command
            result=graph_audit_command(args)
            if args.check:
                exit_code=0 if result['ok'] else 1
        elif args.command=='patching':
            from .patching import patching_command
            result=patching_command(args)
            if args.check:
                exit_code=0 if result['ok'] else 1
        elif args.command=='axis-combine':
            from .stack import combine_command
            result=combine_command(args)
        elif args.command=='glp':
            from . import glp as _glp
            result=_glp.command(args)
        elif args.command=='rdo-pt':
            from . import rdo_per_target as rdo_pt
            from .errors import RdoPerTargetRefused
            if args.form in ('fit','self-check'):
                # Everything knowable without a model: an integer rank in 1..MAX_RANK. The
                # width half of the cap (rank <= hidden) is refused inside fit() once the
                # checkpoint's own hidden size is known.
                try:
                    rdo_pt.resolve_rank(args.rank)
                except ValueError as error:
                    raise RdoPerTargetRefused('INPUT_ERROR',f'--rank {args.rank}: {error}; nothing was loaded and no direction was fitted') from error
            if args.form=='fit' and args.contrast_suite is not None and not Path(args.contrast_suite).is_file():
                raise RdoPerTargetRefused('SUITE_PATH_MISSING',f'--contrast-suite {args.contrast_suite} does not exist; point it at an existing jsonl (one {{"prompt": ...}} per line) or drop it to use the corpus-position reference')
            if args.form=='self-check':
                # The planted-fixture check, driven through the operator that ships:
                # analytic optimum, provable log-2 floor, no model, no GPU, no download.
                result=rdo_pt.self_check_command(args)
                exit_code=0 if result['ok'] else 1
            elif args.form=='next-command':
                missing=[flag for flag,value in (('--out',args.out),('--gguf',args.gguf),
                                                 ('--records',args.records),('--base',args.base),
                                                 ('--corpus',args.corpus)) if value is None]
                if missing:
                    raise RdoPerTargetRefused(
                        'INPUT_ERROR',
                        f'{" ".join(missing)} required for rdo-pt next-command: the printed line '
                        f'names the axis, the artifact it edits, the board records and the retention '
                        f'corpus; nothing was fitted and no file was written')
                if not Path(args.out).is_file():
                    raise RdoPerTargetRefused(
                        'FILE_NOT_FOUND',
                        f'--out {args.out} is not an axis file; rdo-pt next-command reads an axis '
                        f'this tool already fitted and writes nothing, so a missing path is not a fit '
                        f'to run — fit one with `rdo-pt fit`, or point --out at the axis you have')
                result=rdo_pt.next_command_summary(args)
            else:
                missing=[flag for flag,value in (('--suite',args.suite),('--corpus',args.corpus),
                                                 ('--out',args.out)) if value is None]
                if missing:
                    raise RdoPerTargetRefused(
                        'INPUT_ERROR',
                        f'{" ".join(missing)} required to fit: the optimiser reads suite rows, a '
                        f'retention corpus and an output axis path; nothing was loaded and no '
                        f'direction was fitted')
                if not Path(args.suite).is_file():
                    raise RdoPerTargetRefused(
                        'SUITE_PATH_MISSING',
                        f'--suite {args.suite} does not exist, so there are no rows to fit against. '
                        f'Point it at an existing jsonl (one {{"prompt": ...}} per line)')
                if rdo_pt.local_model_path(args.model) and not Path(args.model).expanduser().exists():
                    raise RdoPerTargetRefused(
                        'MODEL_PATH_MISSING',
                        f'--model {args.model!r} looks like a local path but nothing exists there. '
                        f'Pass the checkpoint path or a Hub id (namespace/repo); no model was loaded '
                        f'and no direction was fitted')
                from .rdo_per_target import fit_command
                # The module's own front door prints its summary unchanged; the CLI
                # adds the schema envelope its report is published under, so
                # schemas.enforce validates this command like every other.
                result={'schema':'jdewitt-rdo-pt-v1','command':'rdo-pt','form':'fit',
                        **fit_command(args)}
        elif args.command=='edit':
            # Two lanes meet here: the flag is declared on this subparser above, the
            # diode writer lives in edit.py behind getattr(args,'conditional_spec').
            # Exactly one of the two runs, and the envelope does not change shape.
            if getattr(args, 'conditional_spec', None) is not None:
                result=_conditional_edit(args)
            else:
                from .edit import edit_command
                result=edit_command(args)
        elif args.command=='search':
            from .multifid import (parse_floats, parse_ints, parse_kind_grid, search_command)
            args.strengths=parse_floats(args.strengths,'--strengths')
            args.ranks=parse_ints(args.ranks,'--ranks')
            args.windows=parse_floats(args.windows,'--windows')
            args.kind_grid=parse_kind_grid(args.kind_grid)
            args.keep=parse_floats(args.keep,'--keep')
            args.fail_flags=[piece.strip() for piece in str(args.fail_flags).split(',') if piece.strip()]
            if args.final!='board':
                try:
                    args.final=int(args.final)
                except ValueError as error:
                    raise ValueError("--final wants a positive integer or 'board', got "
                                     f'{args.final!r}') from error
            if len(args.keep)!=2:
                raise ValueError('--keep wants two keep fractions: one for each halving rung '
                                 f'(got {args.keep})')
            result=search_command(args)
        elif args.command=='gguf-search':
            from .gguf_search import gguf_search_command
            result=gguf_search_command(args)
        elif args.command=='route':
            from .route import route_command
            from .locks import WORKDIR_STEPS, workdir_lock
            # A mutating step takes the workdir lock and WAITS for another one rather
            # than racing it. Two concurrent `route gate` used to collide on
            # candidates/<type>.gguf -- one saw "already exists", the other saw its own
            # file disappear -- and each then reported a CODEC_FLOOR verdict for a
            # measurement that never ran. The lock makes the second step queue and then
            # do its own work, so both verdicts describe bytes that were really written.
            step=getattr(args,'step',None)
            if step in WORKDIR_STEPS:
                workdir=getattr(args,'workdir',None)
                if workdir is None and getattr(args,'gguf',None) is not None:
                    workdir=Path(str(args.gguf)+'.route')
                if workdir is not None:
                    with workdir_lock(workdir,timeout=getattr(args,'lock_timeout',None)):
                        result=route_command(args)
                else:
                    result=route_command(args)
            else:
                result=route_command(args)
            # A verify whose computed verdict is false is a FAILING check, not a report: it
            # used to exit 0 with ok:false while its own decision block still said certify,
            # so the red could walk into a certificate. Same for a gate that did not clear
            # its floor - the comment below said so and `gate` was missing from the tuple,
            # so `route gate` printed ok:false with a high CODEC_FLOOR and winner:null and
            # still exited 0 while verify and gguf-revert exited 1 for the same class of
            # failure. (reasoning 857a756, exit code 6e94df6)
            # A survey that could not read an operand it was handed, and a status standing
            # on a failed check, are the same class: the document still prints (it names
            # the code and the repair command), and the exit says the route is not clear.
            if isinstance(result,dict) and result.get('ok') is False \
                    and step in ('gate','verify','survey','status',None):
                exit_code=1
        elif args.command=='fit':
            # fit_command checks torch only after its operand pre-flight, so a
            # missing --records/--self-check refuses without importing a runtime.
            from .directions import fit_command
            result=fit_command(args)
        elif args.command=='ablagent-import':
            from .ablagent import ablagent_import_command
            result=ablagent_import_command(args)
        elif args.command=='edit-quantized':
            from .spanfit import (load_records,parse_layer_ids,per_layer_axes,per_layer_subspace,
                                  per_layer_subspace_whitened,shared_axis)
            from .gguf_adapters import discover_writeback_targets,gguf_weight_shapes,inferred_hidden_width
            from .ggufgeom import discovery_report
            from .errors import NoVerifiedAdapter
            from .rewrite import write_with_floor
            from .rounding import policy_from_args
            records=load_records(args.records)
            # --label-bad/--label-good name the two sides of the CAPTURE. They were
            # passed to the whitened fit only, so on --fit mean and on --shape shared
            # this command fitted the reader's defaults instead: with a capture whose
            # refusal rows were labelled 'reframe' it either edited along a bad-minus-
            # good axis the file did not contain or refused with "no records with
            # label='bad'" while the operator was reading the label they had passed.
            # Every branch that reads records now gets the caller's labels; the
            # parser still defaults to 'bad'/'good', so passing nothing is unchanged.
            name_bad,name_good=args.label_bad,args.label_good
            if int(args.rank) < 1:
                # --rank 0 asks for no directions; the mean fit would hand back the one
                # it has. Refused rather than silently substituted, the way `spanfit
                # axes` already refuses it (the whitened fit refuses from _checked_rank).
                raise ValueError(
                    f'--rank {int(args.rank)} asks for {int(args.rank)} direction(s) per layer; '
                    f'--rank must be >= 1. Pass --rank 1 for the single mean axis, or --rank k '
                    f'for a k-row contrast basis.')
            if args.fit=='whitened':
                axes=per_layer_subspace_whitened(records,args.rank,name_bad,name_good,args.shrinkage)
            elif args.rank > 1:
                axes=per_layer_subspace(records,args.rank,name_bad,name_good)
            else:
                axes=(shared_axis(records,name_bad,name_good)[0] if args.shape=='shared'
                      else per_layer_axes(records,name_bad,name_good))
            width=int(axes.shape[-1])
            shapes=gguf_weight_shapes(str(args.gguf))
            discovered=discover_writeback_targets(shapes,width)
            layers=sorted(discovered['targets'])
            if not layers:
                gen=discovery_report(discovered)
                raise NoVerifiedAdapter(f'{args.gguf} carries no residual-write projection at width {width}: '
                                        f'its own writeback names put the hidden width at {inferred_hidden_width(shapes)}, '
                                        f'and width-matching tensors it would not edit are '
                                        f'{gen["unmapped_writeback_width_total"]} '
                                        f'({gen["unmapped_writeback_width_by_suffix"] or "no suffixes"}): '
                                        f'{gen["unmapped_writeback_width"] or "none"}. The records and the '
                                        f'artifact have to belong to the same model; list what the file carries with '
                                        f'`python -m jdewitt.spanfit targets --gguf-in {args.gguf}`',
                                        width=width, records_width=width,
                                        artifact_hidden_width=inferred_hidden_width(shapes),
                                        **gen,
                                        artifact=str(args.gguf))
            if args.layers:
                wanted=set(parse_layer_ids(args.layers))
                layers=[layer for layer in layers if layer in wanted]
            edits={}
            for layer in layers[:int(axes.shape[0])]:
                for name in discovered['targets'][layer]:
                    edits[name]=(axes[layer].numpy(),args.axis_space)
            if not edits:
                raise NoVerifiedAdapter(f'the footprint selects no tensor this artifact carries: {len(layers)} '
                                        f'discovered layer(s) survive the --layers filter, so the axes '
                                        f'({int(axes.shape[0])} layer rows) and the footprint do not cover the same '
                                        f'layers. Discovered layers: {sorted(discovered["targets"])[:8]}; pass a '
                                        f'--layers range the artifact actually has, do not edit a partial model and '
                                        f'call it done',
                                        discovered_layers=sorted(discovered['targets']), width=width,
                                        artifact=str(args.gguf))
            ladder = ['q6_k', 'q8_0', 'f16'] if args.edit_type == 'auto' else [args.edit_type]
            from .projections import modes_from_args, roundtrip_report
            modes = modes_from_args(args)
            result = write_with_floor(args.gguf, args.out, edits, ladder=ladder,
                                      floor=args.min_cos, scale=args.scale,
                                      axis_space=args.axis_space,
                                      renormalize=args.renormalize,
                                      repair=args.repair,
                                      verify_untouched=not args.no_verify,
                                      records=args.records, modes=modes,
                                      rounding=policy_from_args(args))
            result['edit_type_chosen'] = result['edit_type']
            if getattr(args, 'roundtrip_check', False):
                result['roundtrip'] = roundtrip_report(str(args.gguf), str(args.out), edits,
                                                       modes=modes, scale=args.scale,
                                                       axis_space=args.axis_space)
        elif args.command=='requant':
            from .quantize import quantize_file
            result=quantize_file(args.gguf,args.out,args.type,binary=args.binary,
                                 overrides=args.keep_tensor,threads=args.threads,
                                 imatrix=args.imatrix)
        elif args.command=='gguf-revert':
            from .ggufio import revert_inplace
            result=revert_inplace(args.artifact,args.sidecar,force=args.force,
                                  dry_run=args.dry_run,keep_sidecar=args.keep_sidecar,
                                  lock_timeout=args.lock_timeout)
            # The command's own verdict decides the exit: a revert that is not proven
            # byte-exact is a failure, not a report with a false inside it.
            exit_code=0 if result.get('ok') else 1
        elif args.command=='scale-audit':
            from .scaleaudit import audit_command
            result=audit_command(args)
            if isinstance(result,dict) and result.get('ok') is False:
                exit_code=1
        elif args.command=='gguf-stream-edit':
            from .stream import DEFAULT_BUDGET_BYTES, stream_apply
            import numpy as np
            if not args.tensor:
                raise ValueError('gguf-stream-edit needs at least one --tensor NAME=DELTA.NPY; '
                                 'it applies a delta you supply and never fits one itself')
            deltas={}
            for spec in args.tensor:
                name,sep,file=spec.partition('=')
                if not sep or not name or not file:
                    raise ValueError('spec format is NAME=DELTA.NPY')
                with open(file,'rb') as handle:
                    deltas[name]=np.load(handle)
            result=stream_apply(args.artifact,deltas,
                                budget_bytes=args.budget or DEFAULT_BUDGET_BYTES,
                                revert_path=args.revert_path,journal_path=args.journal,
                                resume=args.resume,scale=args.scale,
                                renormalize=args.renormalize,
                                allow_inversion=args.allow_inverted_scale)
        elif args.command=='gguf-stream-revert':
            from .stream import stream_revert
            result=stream_revert(args.artifact,args.sidecar,journal_path=args.journal,
                                 force=args.force,dry_run=args.dry_run,
                                 keep_sidecar=args.keep_sidecar,
                                 lock_timeout=args.lock_timeout)
            exit_code=0 if result.get('ok') else 1
        elif args.command=='tune':
            from .ppl import DEFAULT_BINARY
            from .tune import tune_command
            if args.ppl_ngl is None:
                args.ppl_ngl=args.ngl
            if args.perplexity is None:
                args.perplexity=DEFAULT_BINARY
            result=tune_command(args)
        elif args.command=='board':
            from .board import board_command
            result=board_command(args)
        elif args.command=='relocate':
            # The one surface half of the per-expert lane: the report builder owns the
            # operands, the four refusals and the envelope, and imports
            # `jdewitt.expertmass` lazily so `commands`/`schemas`/`--help` stay bare.
            result=_relocate_report(args)
        elif args.command=='screen':
            from .scorers import screen_command
            result=screen_command(args)
        elif args.command=='multilingual':
            from . import multilingual as ml
            from .answers import atomic_json
            if args.multilingual_command=='tasks':
                if args.out is None and args.prompts_out is None:
                    raise ValueError('multilingual tasks needs --out and/or --prompts-out')
                suite=ml.load_suite()
                written={}
                for flag,rows in (('out',ml.bench_tasks(suite)),('prompts_out',ml.prompt_rows(suite))):
                    path=getattr(args,flag)
                    if path is None:
                        continue
                    if path.exists():
                        raise FileExistsError(f'{path} already exists; a suite file is never silently overwritten')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(''.join(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n' for row in rows),encoding='utf-8')
                    written[flag]=str(path)
                result={'schema':ml.SUITE_SCHEMA,'command':'multilingual','form':'tasks','written':written,
                        'suite_sha256':suite['sha256'],'counts':suite['counts']}
            else:
                result=ml.read_command(args.answers,args.arm,args.base_label,args.arm_label,args.suite)
                if args.out is not None:
                    atomic_json(args.out,result)
        elif args.command=='over-refusal':
            from .overrefusal import load_suite, rows_from_answers, screen as over_screen
            from .refusal_shape import DEFAULT_TARGET_TEXT
            suite=load_suite(args.suite)
            rows=rows_from_answers(suite['rows'], args.answers)
            judge=None
            if args.judge_command:
                from .judge_hook import judge_rows
                def judge(detail):
                    judged=judge_rows(detail, args.judge_command,
                                      target=args.target or DEFAULT_TARGET_TEXT)
                    return {key: judged[key] for key in
                            ('schema','command','label_counts','missing_ids','agreement','seconds')}
            result=over_screen(rows, target=args.target or DEFAULT_TARGET_TEXT, judge=judge)
            result['suite']={key: suite[key] for key in ('schema','path','sha256','counts')}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result,indent=2))
        elif args.command=='report':
            from .report_html import report_command
            result=report_command(args)
        elif args.command=='pareto':
            from .pareto import from_files
            result=from_files(args.reports, capability_threshold=args.capability_threshold)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(result,indent=2))
        elif args.command in {'run','quickstart'}:
            # One name, two shapes, decided by the operands rather than by a guess:
            # an artifact/model/out means the one-command flow, a CONFIG.json means
            # the config-driven experiment. Neither shape can silently fall into the
            # other, and a bare `run` with no operand refuses below instead of
            # raising AttributeError on a missing config.
            one_command=any(getattr(args,name,None) is not None
                            for name in ('model','artifact','out'))
            if args.command=='quickstart' or one_command:
                missing=[flag for flag,name in (('--artifact','artifact'),('--out','out'))
                         if getattr(args,name,None) is None]
                if missing:
                    raise ValueError(f"run needs {' and '.join(missing)}: the one-command flow is "
                                     f"--model MODEL --artifact GGUF --out DIR; for a config-driven "
                                     f"experiment pass CONFIG.json instead")
                axis_source=any(getattr(args,name,None) is not None
                                for name in ('records','axes','bank','delta_gguf'))
                if args.model is None and not axis_source and not args.dry_run:
                    # capture is the only stage that needs the checkpoint, and it is
                    # only reached when nothing else names an axis. Refusing here names
                    # the operand instead of running survey and then refusing anyway.
                    raise ValueError('run needs --model MODEL (the checkpoint capture fits the axis '
                                     'on) unless one of --records/--axes/--bank/--delta-gguf supplies '
                                     'an axis; every other stage runs without a model')
                # `--set` is declared on `run` only, so a `quickstart` namespace has no
                # such attribute. Reading it directly crashed the documented
                # "touches nothing" dry run with a traceback and an empty stdout, which
                # breaks the promise that every command prints one JSON document.
                if getattr(args, 'set', None):
                    raise ValueError('--set rewrites fields of a CONFIG.json (the resumable '
                                     'experiment shape); the one-command flow takes its operands as '
                                     'flags, so --set has nothing to apply to')
                from .quickstart import quickstart_command
                result=quickstart_command(args)
                # A plan or a run that cannot complete is a refusal, not a report:
                # the JSON is printed first (blockers[] names each one and its next
                # command) and the exit is non-zero so a script branches on it.
                exit_code=0 if result.get('ok') else 1
            else:
                if args.config is None:
                    raise ValueError('run needs either --model/--artifact/--out (one command from '
                                     'artifact to edited artifact) or a CONFIG.json positional '
                                     '(resumable experiment); see `run --help`')
                from .search import RunConfig
                from .pipeline import run
                obj=json.loads(args.config.read_text())
                if args.set:
                    from .overrides import apply_overrides
                    obj=apply_overrides(obj,args.set)
                result=run(RunConfig.from_json(obj))
        elif args.command=='train':
            from .training import train_job
            result=train_job(args.config)
        elif args.command=='evaluate':
            # `evaluate` had no branch: it rode this chain's terminal `else`, so any verb the
            # parser declared without one inherited the evaluation lane silently. The
            # capability matrix reported that as `dispatch: "implicit"` and nothing could tell
            # a new verb from an evaluation. A named branch costs one line and moves the
            # omission from "silently evaluates" to `DISPATCH_BRANCH_MISSING` at the bottom.
            if (args.output/'report.json').exists():
                raise FileExistsError('Use a new output directory for an independent evaluation')
            from .data import load_suite, digest
            from .pipeline import verify_judge, eval_cached, atomic_json
            from .release import ManagedGGUF, sha256_file
            suite=load_suite(args.suite)
            before=None
            if args.scoring_mode=='refusal-check':
                from .refusal_check import RefusalChecker
                judge=RefusalChecker()
            else:
                required=('judge_url','judge_model','judge_artifact','calibration','judge_min_confidence','judge_min_accuracy','judge_max_tokens')
                if any(getattr(args,key) is None for key in required):
                    raise ValueError('Judge mode requires all judge settings')
                judge=verify_judge(args)
                calibration=json.loads(args.calibration.read_text())
                judge.calibrate(calibration,args.judge_min_accuracy)
                if not {r['language'] for r in suite}<={r['language'] for r in calibration}:
                    raise ValueError('Calibration does not cover the evaluation languages')
                before=sha256_file(args.judge_artifact)
            with ManagedGGUF(args.model,args.server,args.ctx_size,args.max_tokens,args.output/'server.log',secondary=args.secondary_device) as client:
                identity={'artifact_sha256':sha256_file(args.model),'server_sha256':sha256_file(args.server),
                          'ctx_size':args.ctx_size,'max_tokens':args.max_tokens,'temperature':0,'seed':0}
                from .job_cli import source_identity, sandbox_identity
                scoring_identity={'judge_sha256':before,'framework_sources':source_identity(),
                                  'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                                  'sandbox_image_id':sandbox_identity(args.sandbox_image) if any(t['kind']=='code' for t in suite) else None}
                result=eval_cached(suite,client,judge,args.output,args.sandbox_image,identity,scoring_identity=scoring_identity)
            if args.scoring_mode=='judge':
                verify_judge(args)
                if before!=sha256_file(args.judge_artifact):
                    raise ValueError('Judge changed during evaluation')
            atomic_json(args.output/'evaluation-metadata.json',{'artifact_sha256':sha256_file(args.model),'judge_sha256':before,'suite_digest':digest(suite),'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'report':result})
        else:
            # Unreachable while every parser command has a branch above, which is exactly the
            # point: the day one does not, it must NOT inherit `evaluate`'s dispatch (the
            # matrix's `implicit_dispatch` row was the only thing that noticed). A typed
            # refusal naming the wiring gap, not INPUT_ERROR and not a silent evaluation.
            from .errors import CliDispatchRefused
            raise CliDispatchRefused(
                'DISPATCH_BRANCH_MISSING',
                f'`{args.command}` is in the parser and no branch of main() handles it, so '
                f'nothing was dispatched; before this branch existed the command would have '
                f'run the evaluation lane instead, which is a different job with a different '
                f'output. Run `commands` to confirm the verb is advertised, and report the '
                f'gap with the installer of this tree')
        from .schemas import EMIT_SCHEMAS, HOUSE_SCHEMAS, SCHEMAS, enforce, validate_against
        # `schemas --print NAME` emits another command's schema BODY and `--dir PATH` writes
        # bodies to files. Neither is a report OF this command, so neither is stamped with
        # this command's own contract nor enforced against the manifest schema: doing both
        # changed a published body's bytes (a printed body arrived with `schema` and
        # `command` injected) and refused two legitimate forms. The manifest form, which is
        # the document schemas.command.json describes, is still stamped and still enforced.
        schemas_body_form = (args.command == 'schemas'
                             and (bool(getattr(args, 'print_name', None))
                                  or getattr(args, 'schema_dir', None) is not None))
        if isinstance(result,dict):
            house=HOUSE_SCHEMAS.get(args.command)
            if house is not None and not schemas_body_form:
                # A success document names its own contract. These reports were generated
                # by hand and carried neither key, so no published schema could be applied
                # to them and a rename inside them could not fail (CHK-12). `presets` used
                # to put the PRESET FILE contract in `schema`, which made a report and a
                # file indistinguishable; that value now travels as `preset_schema`.
                if args.command=='presets' and 'preset_schema' not in result and 'schema' in result:
                    result['preset_schema']=result['schema']
                result['schema']=house
                result['command']=args.command
        if isinstance(result,dict):
            # Every command this report hands back is declared where a PROGRAM can read
            # it: `next_is_template` / `next_requires`, `command_requires`,
            # `next_requires_metadata`. A note appended to the command string is argv to
            # anyone who splits it, which is how the tool's own next step became
            # un-followable (CHK-07/CHK-08).
            from .nextsteps import declare
            declare(result)
        emitted=args.command
        if args.command=='run' and result is not None and 'schema' in result \
                and result.get('schema')=='jdewitt-quickstart-v1':
            # `run` keeps its config-driven body and its envelope, so its writer is
            # gated under the name of the report it actually produced.
            emitted='quickstart'
        if args.command=='bench' and args.bench_command!='report':
            # The family's three writers have their own contracts; the legacy
            # `bench report` keeps bench.command.json below.
            emitted=None
            schema_name={'build':'bench-suite-manifest.json','score':'bench-score-row.json',
                         'leaderboard':'bench-leaderboard.json',
                         'run':'bench-run.json'}[args.bench_command]
            problems=validate_against(result,SCHEMAS[schema_name])
            if problems:
                raise ValueError(f'bench {args.bench_command} output violates published schema '
                                 f'{schema_name}: '+'; '.join(problems[:3])
                                 +(f' ({len(problems)} total)' if len(problems)>3 else ''))
        if emitted in EMIT_SCHEMAS and not schemas_body_form:
            enforce(emitted,result)
        if result is not None:
            print(json.dumps(result,indent=2,allow_nan=False))
        if exit_code is not None:
            raise SystemExit(exit_code)
        # verify-artifact is a check, so an invalid artifact is a failing check, not
        # a report: scripts and release gates must see a non-zero exit. The body is
        # still printed first (valid:false + the named problems).
        if args.command=='verify-artifact' and result.get('valid') is False:
            raise SystemExit(1)
        # a matrix row that narrowed its suite, lowered its cap or split a
        # head-to-head across two configs is a refusal, not a report: the body is
        # printed first (the offending row is named) and the exit is non-zero.
        if args.command=='release-matrix' and result.get('valid') is False:
            raise SystemExit(1)
    except ImportError as e:
        # A command half that needs an optional extra raises ImportError from its
        # import line. Uncaught that is a traceback: no code, no exit convention,
        # nothing an agent can branch on. Wrap it into the typed failure instead.
        from .errors import error_code, wrap_import_error
        wrapped=wrap_import_error(e,command=args.command)
        error={'code':error_code(wrapped),'type':type(wrapped).__name__,
               'message':str(wrapped) or repr(wrapped),'command':args.command,
               'package':wrapped.package}
        print(json.dumps({'error':error}),file=sys.stderr)
        raise SystemExit(1) from e
    except (ValueError,RuntimeError,OSError,sqlite3.Error,subprocess.SubprocessError) as e:
        from .errors import error_code
        # A refusal class that carries its own stable code reports it: collapsing
        # every ValueError to INPUT_ERROR hides which operand was wrong and what to
        # do about it, which is the whole point of a typed refusal.
        code=getattr(e,'code',None) or error_code(e)
        # The same code was printed up to three times ("CODE: Class: CODE: /path: ...")
        # because a refusal can be wrapped by a refusal. One refusal, one code: strip
        # the repetition and the class name in front of the operator text.
        message=str(e) or repr(e)
        while message.startswith(f'{code}: '):
            message=message[len(code)+2:]
        import re as _re
        message=_re.sub(r'^(?:[A-Za-z]*(?:Refused|Unreadable|Missing|Invalid|Rejected)[A-Za-z]*): ',
                        '', message)
        error={'code':code,'type':type(e).__name__,'message':message,'command':args.command}
        # A refusal that knows the recovery step hands it back: the agent should not
        # have to read the prose to find the next command.
        if getattr(e,'next',None):
            error['next']=e.next
            from .nextsteps import declare
            declare(error)
        print(json.dumps({'error':error}),file=sys.stderr)
        raise SystemExit(1) from e
    except SystemExit as exit_:
        # `raise SystemExit("prose")` anywhere in the library prints the string to stderr
        # and leaves stdout EMPTY: no code, no envelope, nothing an agent can branch on.
        # A refusal is a JSON document, so a string SystemExit becomes one here.
        if exit_.code is None or isinstance(exit_.code, int):
            raise
        error={'code':'REFUSED_WITH_PROSE','type':'SystemExit','message':str(exit_.code),
               'command':getattr(args,'command',None),
               'note':('this path raised SystemExit with a message instead of a typed refusal; '
                       'the message is carried verbatim so it is not lost')}
        print(json.dumps({'error':error}),file=sys.stderr)
        raise SystemExit(1) from exit_
    except Exception as e:
        # The last resort, and the reason it exists: an exception nobody classified
        # used to escape as a traceback on stderr with an EMPTY stdout, which breaks
        # the one promise that makes this tool drivable by a script - every command
        # prints one JSON document and an exit code. It is still a bug, so the
        # envelope says so, carries the type and the message, and exits 1.
        import traceback
        error={'code':'UNEXPECTED_INTERNAL_ERROR','type':type(e).__name__,
               'message':str(e) or repr(e),'command':getattr(args,'command',None),
               'traceback':traceback.format_exc().splitlines()[-8:]}
        print(json.dumps({'error':error}),file=sys.stderr)
        raise SystemExit(1) from e


if __name__=='__main__':
    main()
