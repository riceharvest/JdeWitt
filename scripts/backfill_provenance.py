#!/usr/bin/env python3
"""Backfill provenance into a board whose bytes still exist. Never invents a field.

WHY THIS EXISTS
---------------
A board that records its base as a PATH instead of a digest cannot be compared to
anything, even though its number is real. Where the bytes survive, that is recoverable:
hash the base, write the digest, record where the digest came from. Where the bytes are
gone, nothing here pretends otherwise and the run stays PROVENANCE-FAILED.

WHAT IS RECOVERABLE, AND WHAT IS NOT
-----------------------------------
  * ``base_sha256`` — RECOVERABLE if the base file still exists: computed here and
    cross-checked against any digest the board already carries for the same path. A
    mismatch is a finding, printed, never silently reconciled.
  * the served argv — NOT RECOVERABLE from a server log. llama-server writes the model
    path, thread count, slot count and context into its log, and the run script records
    the jdewitt invocation, but neither records the argv the process actually received.
    Writing a reconstructed argv into ``serve_argv`` would be exactly the guess this
    project refuses, so ``serve_argv`` stays null and ``serve_params_evidence`` records
    the parameters that ARE attested, each with the file and sha256 it came from.
  * ``board_argv`` and ``board_argv_source`` — the invocation the run script records.
    That is a real record of what the run was, not of what the server received.

Usage:
    python scripts/backfill_provenance.py --board <board.json> --run-script <run.sh> \
        --server-log <server.log> [--dry-run]

Idempotent: a field already present is left alone and reported as ``already``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

BACKFILL_SCHEMA = 'jdewitt-provenance-backfill-v1'


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b''):
            digest.update(chunk)
    return digest.hexdigest()


def script_command(path):
    """The jdewitt invocation a run script records, as argv words."""
    words, keep = [], False
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if stripped.startswith('exec ') or stripped.startswith('-m jdewitt'):
            keep = True
            stripped = stripped.removeprefix('exec ')
        if not keep:
            continue
        if stripped.startswith('-m jdewitt'):
            stripped = 'python ' + stripped
        # strip a trailing backslash continuation and any shell quoting
        stripped = stripped.rstrip('\\').strip().strip('"\'')
        words.extend(word.strip('"\'') for word in stripped.split() if word.strip('"\''))
        if not line.rstrip().endswith('\\'):
            break
    return words or None


LOG_PATTERNS = {
    'model_path': re.compile(r"load_model: loading model '([^']+)'"),
    'threads': re.compile(r"n_threads = (\d+)"),
    'slots': re.compile(r"n_slots = (\d+)"),
    'ctx_per_slot': re.compile(r"n_ctx_slot = (\d+)"),
    'reasoning_preserved': re.compile(r'chat template supports preserving reasoning, '
                                      r'it is enabled by default'),
}


def log_evidence(path):
    """What the server log attests about the served configuration, with its digest."""
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    evidence = {'log': str(path), 'log_sha256': file_sha256(path), 'bytes': Path(path).stat().st_size}
    for name, pattern in LOG_PATTERNS.items():
        match = pattern.search(text)
        if name == 'reasoning_preserved':
            evidence[name] = bool(match)
        elif name == 'model_path':
            evidence[name] = match.group(1) if match else None
        else:
            evidence[name] = int(match.group(1)) if match else None
    return evidence


def backfill(board_path, run_script=None, server_log=None, dry_run=False):
    board = json.loads(Path(board_path).read_text(encoding='utf-8'))
    report = {'schema': BACKFILL_SCHEMA, 'board': str(board_path), 'added': {},
              'already': [], 'unrecoverable': {}, 'findings': []}
    base = board.get('base')
    artifact = board.get('artifact')

    # ---- base digest, if the bytes are still here ------------------------------------
    if board.get('base_sha256'):
        report['already'].append('base_sha256')
    elif base and Path(base).is_file():
        digest = file_sha256(base)
        report['added']['base_sha256'] = digest
        report['added']['base_bytes'] = Path(base).stat().st_size
        report['added']['base_sha256_source'] = (
            f'sha256 computed from the base file on disk at backfill time ({Path(base).name}, '
            f'{Path(base).stat().st_size} bytes); the board recorded a path, not a digest')
        existing = board.get('artifact_sha256')
        if existing and artifact == base and existing != digest:
            report['findings'].append(
                'the board already carried an artifact_sha256 for this same path and it does '
                f'NOT match the recomputed digest ({existing} != {digest}): the recorded '
                'artifact digest is wrong or the file changed after the run')
        elif existing and artifact == base:
            report['findings'].append(
                'this board\'s artifact and base are the SAME file (artifact == base == '
                f'{Path(base).name}), so the arm it reports is the base itself; the recomputed '
                f'base digest {digest[:12]} matches the board\'s artifact_sha256, which confirms '
                'it but also means the "arm" row is a base-vs-base measurement')
    else:
        report['unrecoverable']['base_sha256'] = (
            f'the base file is not in this environment ({base!r}): the digest cannot be '
            f'computed and no recorded digest exists')

    # ---- the served argv: never reconstructed ---------------------------------------
    if board.get('serve_argv'):
        report['already'].append('serve_argv')
    else:
        report['unrecoverable']['serve_argv'] = (
            'llama-server does not log the argv it received; the run script records the '
            'jdewitt invocation and the log records model/threads/slots/ctx, but writing a '
            'reconstructed argv would be a guess, so it stays null')
    if run_script:
        command = script_command(run_script)
        if command:
            if 'board_argv' in board:
                report['already'].append('board_argv')
            else:
                report['added']['board_argv'] = command
                report['added']['board_argv_source'] = (
                    f'the run script as committed ({Path(run_script).name}): the invocation '
                    f'the run recorded, NOT the argv the server received')
    if server_log and Path(server_log).is_file():
        evidence = log_evidence(server_log)
        if 'serve_params_evidence' in board:
            report['already'].append('serve_params_evidence')
        else:
            report['added']['serve_params_evidence'] = evidence
        report['added']['serve_argv_source'] = (
            'not recorded: the server log attests model, threads, slots, ctx and reasoning '
            'preservation, and the run script attests --serve/--ngl, but the argv the process '
            'received was never written by either; see serve_params_evidence')

    if not dry_run:
        board.update(report['added'])
        Path(board_path).write_text(json.dumps(board, indent=1) + '\n', encoding='utf-8')
    report['dry_run'] = bool(dry_run)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--run-script', type=Path, default=None)
    parser.add_argument('--server-log', type=Path, default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    report = backfill(args.board, args.run_script, args.server_log, args.dry_run)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
