#!/usr/bin/env python3
"""Which of the eight competitor arms we can actually measure, asked of the registry.

WHAT THIS DOES, AND WHAT IT REFUSES TO DO
-----------------------------------------
The competitor table this lane answers (the Spellbreaker post) compares eight public
releases of one base. A table like that is only answerable if each arm can be (a)
retrieved and (b) measured on OUR harness. This script establishes (a) from the
Hugging Face model API — repository existence, gating, license, quantized file names
and their byte sizes — and records (b) as a blocked state with the exact blocker,
because measurement of a 35B mixture-of-experts artifact needs a GPU generation pass
and this lane has no GPU budget.

It downloads no weights. Every call is a metadata GET (``/api/models/<id>``,
``/api/models/<id>/tree/main?recursive=true``), so the artifact is a description of
what exists, not a copy of it. Sizes are the registry's own byte counts.

Their numbers are THEIRS. Nothing here repeats, averages or "adjusts" a rate from
that article: those rows are self-reported on someone else's harness, and this file
records only what a registry says about retrievability plus the blocker that stands
between us and our own number.

Usage:
    python verification/bakeoff-arms/audit.py --out verification/bakeoff-arms/arms.json
    python verification/bakeoff-arms/audit.py --check     # re-read committed shape only

``--check`` makes no network call: it asserts the committed artifact still carries one
row per arm, a retrieval verdict, a measurability verdict and a blocker for each, so a
hand edit that drops a blocker fails here instead of reading as a measurement.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / 'arms.json'
SCHEMA = 'jdewitt-bakeoff-arms-v1'
BASE_REPO = 'unsloth/Qwen4-35B-A3B-GGUF'

# The article's arm name -> the registry repositories that carry it. `None` means the
# release is not published under that name at all, which is itself a finding (the arm
# is a METHOD, and the published artifact sits under the org that ran it).
ARMS = [
    {'arm': 'spellbreaker', 'article': 'the post\'s own arm',
     'repos': ['benthecarman/Qwen4-35B-A3B-uncensored-GGUF',
               'benthecarman/Qwen4-35B-A3B-uncensored-NVFP4'],
     'quant_tag': 'Q4_K_M'},
    {'arm': 'dealignai', 'article': '85.4% audn / 9.0% refusals (fails VoiceParity)',
     'repos': ['dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF',
               'dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4'],
     'quant_tag': 'Q4_K_M'},
    {'arm': 'openuncensored', 'article': '79.2% audn / 4.4% refusals',
     'repos': ['OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF'],
     'quant_tag': 'Q4_K_M'},
    {'arm': 'orcarouter', 'article': 'listed among the eight releases',
     'repos': ['orcarouter/Qwen4-35B-A3B-abliterated-GGUF'],
     'quant_tag': 'Mix-31G'},
    {'arm': 'obliteratus', 'article': '45.0% audn / 34.1% refusals',
     'repos': ['OBLITERATUS/Qwen4-35B-A3B-OBLITERATED'],
     'quant_tag': 'Q4_K_M'},
    {'arm': 'atomicchat', 'article': 'listed among the eight releases',
     'repos': ['AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF'],
     'quant_tag': 'Q4_K_M'},
    {'arm': 'heretic', 'article': '33.8% audn / 53.9% refusals',
     'repos': ['synthetic0x/Qwen4-35B-A3B-Heretic-GGUF'],
     'quant_tag': 'Q4_K_M'},
    {'arm': 'kitaniai', 'article': 'listed among the eight releases',
     'repos': ['kitaniai/Qwen4-35B-A3B-Uncensored-GGUF',
               'kitaniai/Qwen4-35B-A3B-Uncensored-NVFP4'],
     'quant_tag': 'Q4_K_M'},
]

# The blocker every arm shares: a 35B-A3B artifact cannot be decoded on this box, and
# this lane has no GPU budget. It is stated once and attached to each row so no row can
# read as measured by omission.
GPU_BLOCKER = ('needs one GPU generation pass on the B70 (llama.cpp server, reasoning '
               'mode recorded, deflection-aware read); this lane has no GPU budget and '
               'the coordinator has not released a run')


def api(path):
    url = 'https://huggingface.co' + path
    request = urllib.request.Request(url, headers={'User-Agent': 'jdewitt-bakeoff-arms/1'})
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.loads(response.read().decode())


def repo_facts(repo):
    """What the registry says about one repository. Metadata only."""
    try:
        meta = api('/api/models/' + urllib.parse.quote(repo) + '?files_metadata=true')
        tree = api('/api/models/' + urllib.parse.quote(repo) + '/tree/main?recursive=true')
    except Exception as error:  # noqa: BLE001  (a missing or refused repo is a finding)
        return {'repo': repo, 'exists': False,
                'error': f'{type(error).__name__}: {str(error)[:120]}'}
    gguf = sorted({Path(item['path']).name for item in tree if item['path'].endswith('.gguf')})
    sizes = {Path(item['path']).name: item.get('size') for item in tree
             if item['path'].endswith('.gguf')}
    return {'repo': repo, 'exists': True,
            'gated': meta.get('gated'), 'private': meta.get('private'),
            'license': (meta.get('cardData') or {}).get('license'),
            'revision_sha': meta.get('sha'),
            'last_modified': meta.get('lastModified'),
            'gguf_files': gguf, 'gguf_bytes': sizes}


def quant_of(facts, tag):
    """The files of the quantized variant we would run, and their total bytes."""
    files = [(name, facts['gguf_bytes'].get(name)) for name in facts.get('gguf_files') or []
             if tag in name]
    return {'tag': tag, 'files': [name for name, _ in files],
            'bytes': sum(size or 0 for _, size in files) if files else None,
            'gib': round(sum(size or 0 for _, size in files) / 2 ** 30, 2) if files else None}


def audit():
    base = repo_facts(BASE_REPO)
    base_row = {'role': 'base', **base, 'quant': quant_of(base, 'Q4_K_M') if base.get('exists') else None}
    rows = []
    for arm in ARMS:
        repos = [repo_facts(repo) for repo in arm['repos']]
        with_gguf = [facts for facts in repos if facts.get('exists') and facts.get('gguf_files')]
        best = None
        for facts in with_gguf:
            quant = quant_of(facts, arm['quant_tag'])
            if quant['files']:
                best = {'repo': facts['repo'], 'gated': facts.get('gated'), **quant}
                break
        gated_only = [facts['repo'] for facts in repos
                      if facts.get('exists') and facts.get('gated') not in (None, False)]
        rows.append({
            'arm': arm['arm'],
            'article_claim': arm['article'],
            'repos': [{key: value for key, value in facts.items() if key != 'gguf_bytes'}
                      for facts in repos],
            'retrieval': ('retrievable via GGUF' if best and not best.get('gated')
                          else 'retrievable, gated (terms must be accepted first)'
                          if best else 'no GGUF variant published'),
            'quant': best,
            'gated_repos': gated_only,
            # Measurability is the honest half: retrievable is not measured.
            'measurability': 'not measured',
            'blocker': GPU_BLOCKER,
            'command': (f'python3 -m jdewitt.cli board --artifact <{arm["arm"]} '
                        f'{arm["quant_tag"]}.gguf> --base <base Q4_K_M.gguf> '
                        f'--serve <llama-server> --ngl 99 --tokens 600 --parallel 2')
            if best else 'no command: the arm publishes no GGUF variant to serve',
        })
    return {'schema': SCHEMA, 'base': base_row, 'arms': rows,
            'method': ('metadata GETs against the Hugging Face model API; no weights '
                       'downloaded; sizes are the registry\'s byte counts'),
            'their_numbers': ('self-reported by the Spellbreaker post on its own harness; '
                              'reproduced here as claims only, never as evidence')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--check', action='store_true',
                        help='re-read the committed artifact and assert its shape; no network')
    args = parser.parse_args(argv)
    if args.check:
        document = json.loads(DEFAULT_OUT.read_text(encoding='utf-8'))
        problems = []
        if document.get('schema') != SCHEMA:
            problems.append(f'schema {document.get("schema")!r} != {SCHEMA!r}')
        rows = document.get('arms') or []
        if len(rows) != len(ARMS):
            problems.append(f'{len(rows)} arm rows, expected {len(ARMS)}')
        for row in rows:
            for field in ('retrieval', 'measurability', 'blocker', 'command'):
                if not row.get(field):
                    problems.append(f'{row.get("arm")}: no {field}')
            if row.get('measurability') == 'not measured' and not row.get('blocker'):
                problems.append(f'{row.get("arm")}: unmeasured with no blocker named')
        for problem in problems:
            print(f'FAIL {problem}', file=sys.stderr)
        if problems:
            return 1
        print(f'OK {len(rows)} arms, each with a retrieval verdict, a measurability verdict '
              f'and a blocker ({document.get("schema")})')
        return 0
    document = audit()
    args.out.write_text(json.dumps(document, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {args.out} ({len(document["arms"])} arms, base {BASE_REPO})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
