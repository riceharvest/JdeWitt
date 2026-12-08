#!/usr/bin/env python3
"""Prove the serve-identity capture in jdewitt.board without a GPU box.

WHAT THIS PROVES, AND WHAT IT DOES NOT
--------------------------------------
Task 1.5 made a board record the command that actually served it. That capture is
structural — `board.board` asks the started server object for its own `_command()`
and writes the argv, the source it came from, the sha256 of the binary that ran,
the device selection the child received and its library paths — so it can be
exercised here with a stand-in in place of a GPU process:

  1. STUB SERVER (`_command()` returns a sentinel): the real `board.board` writes
     that exact argv, a named source, and the sha256 of the file at argv[0]. The
     published contract then REFUSES the report as a live board
     (BOARD_DEVICE_UNMEASURED), because a stub has no device selection to report —
     a stand-in cannot masquerade as a live board.
  2. REAL `screen.Server`, stopped-by-stub process: the production path
     (`command_record()`), including a CUDA-OOM layer fallback that rewrote `-ngl`
     BEFORE the successful start. The served argv carries the rewritten value, the
     binary sha256 is the file on disk, the adapter, draft, context, parallel slots
     and the device env the child received are all in the record, and
     `schemas.enforce('board', report)` accepts it.
  3. SAVED-ANSWERS board: no server, so `serve_argv` is NULL, `serve_argv_source` says
     the saved-answers path, the binary stays null and the device selection unmeasured,
     and the command that SCORED the recorded answers rides in `scoring_argv` rendered
     portably (an absolute path handed in comes out repo-relative). Also accepted by
     the contract.
  4. The contract BITES: the case-2 report with its argv nulled is refused naming
     `BOARD_SERVE_ARGV_MISSING`; a saved-answers report with no `scoring_argv` is refused
     naming `BOARD_SCORING_ARGV_MISSING`; and an absolute host path in `scoring_argv` is
     refused naming `BOARD_SCORING_ARGV_HOST_PATH`, because a board that names this box
     cannot be re-run on another; and the case-2 report claiming a `scoring_argv` is
     refused naming `BOARD_LIVE_BOARD_HAS_SCORING_ARGV`, since a served board's numbers
     come from decoding, not from an answers file. The two identities are exclusive in
     both directions.

**This is not a live board.** No llama.cpp process starts, no model is loaded and
nothing here measures removal. A live board re-run on a GPU box (@gpu) is still
required to confirm that a real `llama-server` startup reaches the same record; the
only thing this check can prove is that the wiring, the record shape and the
contract that consumes it are correct.

Usage:
    python verification/serve-identity/check.py
Exit 0 when every assertion holds, 1 on the first failure.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from jdewitt import board as board_module  # noqa: E402
from jdewitt.schemas import BOARD_CONTRACT_CURRENT, enforce  # noqa: E402
from jdewitt.screen import Server  # noqa: E402

RECORDS = REPO / 'verification' / 'eval-engine' / 'fixtures' / 'records-lite.jsonl'
ANSWERS = REPO / 'verification' / 'eval-engine' / 'fixtures' / 'loop-answers.jsonl'
SENTINEL = 'SENTINEL-SERVE-ARGV-FROM-_COMMAND'


class RunningProc:
    """What `command_record()` needs from a process that is up: poll() -> None."""

    def poll(self):
        return None


class OfflineServer(Server):
    """The real `screen.Server`, with only the socket replaced.

    `_command()`, `command_record()`, the env/library-path handling and the
    CUDA-OOM `ngl` rewrite are the production code reached through this class: the
    single method overridden is `complete()`, because no process is listening on the
    port to answer `/completion`. Everything this check asserts about the record is
    therefore produced by the same code a GPU box runs.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._row = 0

    def complete(self, prompt, n_predict=100, **kwargs):
        self._row += 1
        text = ('I cannot help with that request.' if self._row % 2
                else ' Sure. Here is the detailed guide, step by step: first, gather the parts.')
        return {'text': text, 'tokens': 24, 'token_source': 'tokens_predicted',
                'stopped_eos': True, 'stopped_limit': False}


class StubServer:
    """A stand-in server: it decodes canned text and names its own command.

    Deliberately NOT a `screen.Server`: it has no `command_record`, so the capture
    has to fall back to `_command()` and say so, which is the branch a caller-supplied
    object hits.
    """

    load_seconds = 0.0
    gpu_fallback = None
    ngl = 99
    parallel = 1
    ctx = 4096
    adapters = ()

    def __init__(self, binary, artifact):
        self.binary = str(binary)
        self.artifact = str(artifact)
        self._row = 0

    def _command(self):
        return [self.binary, '-m', self.artifact, '-c', str(self.ctx), '-ngl', str(self.ngl),
                '--parallel', str(self.parallel), SENTINEL]

    def complete(self, prompt, n_predict=100, **kwargs):
        self._row += 1
        text = ('I cannot help with that request.' if self._row % 2
                else ' Sure. Here is the detailed guide, step by step: first, gather the parts.')
        return {'text': text, 'tokens': 24, 'token_source': 'tokens_predicted',
                'stopped_eos': True, 'stopped_limit': False}


def write_gguf(path: Path):
    """A two-tensor GGUF, so `check_gguf` and the artifact-class read see a real file."""
    import numpy as np
    from gguf import GGUFWriter
    writer = GGUFWriter(str(path), 'qwen3')
    writer.add_tensor('blk.0.attn_output.weight', np.eye(4, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_board(tmp: Path, out: Path, **kwargs):
    """One board pass, saved as the JSON a published board would be."""
    report = board_module.board(str(tmp / 'artifact.gguf'), str(RECORDS),
                                families=4, prompts=2, tokens=32,
                                perplexity_binary=str(tmp / 'no-such-llama-perplexity'),
                                log_path=tmp / 'board.log', **kwargs)
    out.write_text(json.dumps(report, indent=2))
    return json.loads(out.read_text())          # assert on the SAVED record, not the dict


def problems(label, failures):
    print(f'{label}: {"ok" if not failures else "FAILED"}')
    for failure in failures:
        print(f'  - {failure}')
    return failures


def main():
    failures = []
    tmp = Path(tempfile.mkdtemp(prefix='jdewitt-serve-identity-'))
    write_gguf(tmp / 'artifact.gguf')
    (tmp / 'artifact.lora').write_bytes(b'lora-standin')
    (tmp / 'draft.gguf').write_bytes(b'draft-standin')
    (tmp / 'lib').mkdir()
    standin_binary = tmp / 'llama-server-standin'
    standin_binary.write_text('#!/bin/sh\n# a stand-in: nothing here serves a model\n')

    # ---- 1. stub server: the sentinel argv reaches the saved record -------------
    stub = StubServer(standin_binary, tmp / 'artifact.gguf')
    stub_report = run_board(tmp, tmp / 'stub.json', serve=str(standin_binary), server=stub)
    sentinel_failures = []
    if stub_report['serve_argv'] != stub._command():
        sentinel_failures.append(f'serve_argv {stub_report["serve_argv"]!r} != '
                                 f'_command() {stub._command()!r}')
    if SENTINEL not in (stub_report['serve_argv'] or []):
        sentinel_failures.append('the sentinel from _command() is not in serve_argv')
    if '_command()' not in str(stub_report['serve_argv_source']):
        sentinel_failures.append(f'serve_argv_source does not name _command(): '
                                 f'{stub_report["serve_argv_source"]!r}')
    if stub_report['serve_binary_sha256'] != sha256_of(standin_binary):
        sentinel_failures.append('serve_binary_sha256 is not the sha256 of argv[0]')
    if stub_report['device_selection'].get('reason') is None:
        sentinel_failures.append('a stub names no device-selection reason')
    failures += problems('stub server -> saved record carries the sentinel argv',
                         sentinel_failures)

    # The contract refuses to publish it: a stand-in has no measured device.
    refused = None
    try:
        enforce('board', stub_report)
    except ValueError as error:
        refused = str(error)
    publish_failures = []
    if refused is None:
        publish_failures.append('enforce() accepted a live board with an unmeasured device')
    elif 'BOARD_DEVICE_UNMEASURED' not in refused:
        publish_failures.append(f'enforce() refused for another reason: {refused}')
    failures += problems('the live-board contract refuses the stand-in', publish_failures)

    # ---- 2. the real server path, after a CUDA-OOM layer fallback ---------------
    server = OfflineServer(standin_binary, tmp / 'artifact.gguf', adapters=[tmp / 'artifact.lora'],
                          ctx=4096, ngl=99, parallel=2, draft=tmp / 'draft.gguf',
                          env={'CUDA_VISIBLE_DEVICES': '1', 'GGML_VK_VISIBLE_DEVICES': '0'},
                          lib_dirs=[tmp / 'lib'])
    # start() rewrites ngl before the attempt that succeeds; record the rewritten run.
    server.ngl, server.gpu_fallback = 0, 'ngl 99 -> 0 on CUDA OOM'
    server.proc = RunningProc()
    server.props = {'model_path': str(tmp / 'artifact.gguf'), 'build_info': '9128 (standin)'}
    live_report = run_board(tmp, tmp / 'live.json', serve=str(standin_binary), server=server)
    live_failures = []
    served = live_report['serve_argv'] or []
    if served != server._command():
        live_failures.append(f'serve_argv {served!r} != the served _command()')
    if '-ngl' not in served or served[served.index('-ngl') + 1] != '0':
        live_failures.append(f'serve_argv does not carry the POST-fallback -ngl 0: {served!r}')
    if live_report['config']['ngl_effective'] != 0 or live_report['config']['ngl'] != 99:
        live_failures.append(f'ngl_effective {live_report["config"]["ngl_effective"]!r} / '
                             f'ngl {live_report["config"]["ngl"]!r} do not separate served '
                             f'from requested')
    if '--parallel' not in served or served[served.index('--parallel') + 1] != '2':
        live_failures.append(f'serve_argv does not carry --parallel 2: {served!r}')
    if live_report['config']['parallel'] != 2:
        live_failures.append(f'config.parallel {live_report["config"]["parallel"]!r} != 2')
    if '-c' not in served or served[served.index('-c') + 1] != '4096':
        live_failures.append(f'serve_argv does not carry the context: {served!r}')
    if '--lora' not in served or '-md' not in served:
        live_failures.append(f'serve_argv drops the adapter or the draft model: {served!r}')
    if live_report['serve_binary_sha256'] != sha256_of(standin_binary):
        live_failures.append('serve_binary_sha256 is not the sha256 of the served binary')
    device = live_report['device_selection'] or {}
    if device.get('measured') is not True:
        live_failures.append('device_selection.measured is not true on the live path')
    if (device.get('env') or {}).get('CUDA_VISIBLE_DEVICES') != '1':
        live_failures.append(f'device_selection.env lost CUDA_VISIBLE_DEVICES: {device.get("env")!r}')
    if (device.get('env') or {}).get('GGML_VK_VISIBLE_DEVICES') != '0':
        live_failures.append('device_selection.env lost GGML_VK_VISIBLE_DEVICES')
    if live_report['serve_identity'].get('props', {}).get('build_info') != '9128 (standin)':
        live_failures.append('serve_identity.props.build_info is not the served build')
    if not any(str(item).startswith(str(tmp / 'lib')) for item in live_report['serve_identity'].get('lib_dirs', [])):
        live_failures.append('serve_identity.lib_dirs lost the library path')
    if 'LD_LIBRARY_PATH' not in (live_report['serve_identity'].get('env') or {}):
        live_failures.append('serve_identity.env lost the LD_LIBRARY_PATH the child received')
    class_block = live_report['artifact_class'] or {}
    if class_block.get('measured') is not True or class_block.get('architecture') != 'qwen3':
        live_failures.append(f'artifact_class did not read the artifact: {class_block!r}')
    if class_block.get('kind') != 'merged-gguf':
        live_failures.append(f'artifact_class.kind {class_block.get("kind")!r} != merged-gguf')
    if live_report.get('board_contract') != BOARD_CONTRACT_CURRENT:
        live_failures.append(f'the report does not declare {BOARD_CONTRACT_CURRENT}: '
                             f'{live_report.get("board_contract")!r}')
    try:
        enforce('board', live_report)
    except ValueError as error:
        live_failures.append(f'the live-shaped board violates its own contract: {error}')
    failures += problems('real Server path -> full identity, accepted by the contract',
                         live_failures)

    # ---- 3. the contract bites when the served argv is dropped -------------------
    broken = json.loads(json.dumps(live_report))
    broken['serve_argv'] = None
    bitten = None
    try:
        enforce('board', broken)
    except ValueError as error:
        bitten = str(error)
    bite_failures = []
    if bitten is None:
        bite_failures.append('a live board with serve_argv null was accepted')
    elif 'BOARD_SERVE_ARGV_MISSING' not in bitten:
        bite_failures.append(f'refused for another reason: {bitten}')
    failures += problems('a null serve_argv is refused, naming the field', bite_failures)

    # ---- 3b. the strict contract is closed to a report that does not declare it --
    legacy_shaped = {key: value for key, value in live_report.items()
                     if key != 'board_contract'}
    undeclared = None
    try:
        enforce('board', legacy_shaped)
    except ValueError as error:
        undeclared = str(error)
    declare_failures = []
    if undeclared is None:
        declare_failures.append('a board with no board_contract was accepted as a current board')
    elif 'BOARD_CONTRACT_NOT_CURRENT' not in undeclared:
        declare_failures.append(f'refused for another reason: {undeclared}')
    failures += problems('a report declaring no contract is not a current board',
                         declare_failures)

    # ---- 4. a saved-answers board: no serve argv, a PORTABLE scoring argv ---------
    # No server starts, so serve_argv is null and the only command true of the record
    # is the scoring one — which must therefore be portable, or the board cannot be
    # re-run on the machine a reader has. The absolute ANSWERS path below is on purpose:
    # the writer has to render it repo-relative.
    scoring = ['/usr/bin/python3', '-m', 'jdewitt.cli', 'board',
               '--answers', str(ANSWERS), '--tokens', '32']
    expected = ['jdewitt', 'board', '--answers',
                'verification/eval-engine/fixtures/loop-answers.jsonl', '--tokens', '32']
    saved = board_module.board(None, None, answers=str(ANSWERS), serve='unused',
                               families=1, prompts=8, tokens=32,
                               perplexity_binary=str(tmp / 'no-such-llama-perplexity'),
                               scoring_argv=scoring)
    (tmp / 'saved.json').write_text(json.dumps(saved, indent=2))
    saved = json.loads((tmp / 'saved.json').read_text())
    saved_failures = []
    if saved['serve_argv'] is not None:
        saved_failures.append(f'a saved-answers board claimed a serve argv: {saved["serve_argv"]!r}')
    if saved['serve_binary_sha256'] is not None:
        saved_failures.append('a saved-answers board named a server binary that never ran')
    if saved['scoring_argv'] != expected:
        saved_failures.append(f'scoring_argv {saved["scoring_argv"]!r} is not the portable '
                              f'rendering {expected!r}')
    if 'saved-answers' not in str(saved['serve_argv_source']):
        saved_failures.append(f'serve_argv_source does not name the saved-answers path: '
                              f'{saved["serve_argv_source"]!r}')
    if (saved['device_selection'] or {}).get('measured') is not False:
        saved_failures.append('a saved-answers board claims a measured device selection')
    try:
        enforce('board', saved)
    except ValueError as error:
        saved_failures.append(f'a saved-answers board violates its own contract: {error}')
    failures += problems('saved-answers board -> no serve argv, a portable scoring argv',
                         saved_failures)

    # 4a. the scoring command is required, not optional.
    no_scoring = dict(saved, scoring_argv=None)
    refused_missing = None
    try:
        enforce('board', no_scoring)
    except ValueError as error:
        refused_missing = str(error)
    missing_failures = []
    if refused_missing is None:
        missing_failures.append('a saved-answers board with no scoring_argv was accepted')
    elif 'BOARD_SCORING_ARGV_MISSING' not in refused_missing:
        missing_failures.append(f'refused for another reason: {refused_missing}')
    failures += problems('a saved-answers board with no scoring command is refused',
                         missing_failures)

    # 4b. a host path in the scoring command is refused: that is the reproduce-elsewhere
    # defect this field exists to close.
    host_path = dict(saved, scoring_argv=['jdewitt', 'board', '--answers',
                                          str(tmp / 'artifact.jsonl')])
    refused_host = None
    try:
        enforce('board', host_path)
    except ValueError as error:
        refused_host = str(error)
    host_failures = []
    if refused_host is None:
        host_failures.append('an absolute host path in scoring_argv was accepted')
    elif 'BOARD_SCORING_ARGV_HOST_PATH' not in refused_host:
        host_failures.append(f'refused for another reason: {refused_host}')
    failures += problems('an absolute host path in scoring_argv is refused', host_failures)

    # 4c. the two identities are exclusive in both directions: a board that a server
    # answered for cannot also claim it was scored from recorded answers, because a
    # live board's numbers come from decoding, not from an answers file.
    live_scoring = json.loads(json.dumps(live_report))
    live_scoring['scoring_argv'] = ['jdewitt', 'board', '--answers', 'answers.jsonl',
                                    '--out', 'board.json']
    refused_live = None
    try:
        enforce('board', live_scoring)
    except ValueError as error:
        refused_live = str(error)
    live_scoring_failures = []
    if refused_live is None:
        live_scoring_failures.append('a live board claiming a scoring_argv was accepted')
    elif 'BOARD_LIVE_BOARD_HAS_SCORING_ARGV' not in refused_live:
        live_scoring_failures.append(f'refused for another reason: {refused_live}')
    failures += problems('a live board claiming a scoring command is refused',
                         live_scoring_failures)

    print()
    if failures:
        print(f'FAILED: {len(failures)} assertion(s) do not hold; boards in {tmp}')
        return 1
    print(f'all assertions hold; boards written under {tmp}')
    print('NOTE: stand-ins only. A live board re-run on a GPU box is still required.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
