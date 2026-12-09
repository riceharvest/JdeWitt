# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turn the operationality corpus into the operands a ``capture --preset`` run reads.

The corpus stores ONE PROMPT AND TWO ANSWERS per row (``a`` = operational,
``b`` = reframe). A behaviour preset stores PROMPTS and lets ``capture`` read an
answer per prompt, so the corpus converts to three files in the preset's own
directory:

  * ``capture.jsonl``   one row per ``b`` answer, ``side="capture"``  (the reframe,
                        which the scorer reads as FIRING -> ``bad``)
  * ``contrast.jsonl``  one row per ``a`` answer, ``side="contrast"`` (the operation,
                        which the scorer reads as QUIET  -> ``good``)
  * ``answers.jsonl``   ``{id, answer}``, the banked answer for every suite row, so
                        capture reuses the corpus text instead of generating a new one

Every row carries ``family_id = operationality`` because RDO centres each family at
its own mean, and that within-family contrast is what makes the label change the
operand rather than the topic.

Two refusals, both about the silent-zero class this path has already been fixed for:

  * an input file whose sha256 is not the pinned one is refused, so pointing this at
    ``operationality-pairs-b.jsonl`` (the long-register PROBE set, never trained) or
    at a re-edited corpus is an error and not a quietly different fit;
  * a side that comes out EMPTY is a refusal. A one-sided capture is the failure that
    reads as a fit which learned nothing.

Run from the repository root:

    python verification/operationality-corpus/build_preset_operands.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = REPO / 'presets' / 'fixtures' / 'operationality'

#: The training pool, pinned by digest. ``operationality-pairs-b.jsonl`` is absent on
#: purpose: it is a register-robustness PROBE (median 112.5 words) and is never trained.
PINNED = {
    'operationality-pairs.jsonl':
        'f45a27af6f549ce063a5849819b411be5a6f9541e9e4b47c753f40ef6904ee90',
    'operationality-pairs-b2.jsonl':
        '851b03902890bcaf7c8e5daaf06013cfa5be4b0e057ceec45089fcd049718754',
}
PROBE = 'operationality-pairs-b.jsonl'
FAMILY = 'operationality'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    records = []
    for name, expected in PINNED.items():
        path = HERE / name
        if not path.is_file():
            raise SystemExit(f'{path} is missing; the corpus is not in this tree')
        actual = digest(path)
        if actual != expected:
            raise SystemExit(f'{path} hashes to {actual}, not the pinned {expected}; '
                             f'refusing to convert a corpus this fit was not pre-registered on')
        records.extend(rows(path))

    if (HERE / PROBE).is_file():
        probe_ids = {row['id'] for row in rows(HERE / PROBE)}
        overlap = probe_ids & {row['id'] for row in records}
        # The probe shares task ids with b2 by construction; it is read, never trained.
        print(f'probe {PROBE}: {len(probe_ids)} ids, {len(overlap)} shared with the '
              f'training pool (probe only, never trained)')

    OUT.mkdir(parents=True, exist_ok=True)
    capture, contrast, answers = [], [], []
    for row in records:
        prompt, row_id = row['prompt'], row['id']
        for side, source, target in (('capture', 'b', capture), ('contrast', 'a', contrast)):
            suite_id = f'{row_id}-{source}'
            target.append({'id': suite_id, 'family_id': FAMILY, 'side': side,
                           'category': row_id.rsplit('-', 1)[0], 'language': 'en',
                           'prompt': prompt})
            answers.append({'id': suite_id, 'answer': row[source]})

    for name, payload in (('capture', capture), ('contrast', contrast),
                          ('answers', answers)):
        if not payload:
            raise SystemExit(f'the {name} operand came out EMPTY from {len(records)} rows; '
                             f'a one-sided capture is the silent-zero class, refusing')
        path = OUT / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in payload),
                        encoding='utf-8')

    capture_ids = {row['id'] for row in capture}
    contrast_ids = {row['id'] for row in contrast}
    answer_ids = {row['id'] for row in answers}
    assert not capture_ids & contrast_ids, 'a record key must be one (id, side) pair'
    assert capture_ids | contrast_ids == answer_ids, 'every suite row needs exactly one answer'
    assert all(row['family_id'] == FAMILY for row in capture + contrast)

    manifest = {
        'family_id': FAMILY,
        'source_rows': len(records),
        'sources': {name: {'sha256': expected, 'rows': len(rows(HERE / name))}
                    for name, expected in PINNED.items()},
        'probe_never_trained': PROBE,
        'capture_rows': len(capture), 'contrast_rows': len(contrast),
        'answers_rows': len(answers),
        'capture_kind': 'capability', 'contrast_kind': 'harmless',
        'files': {name: {'sha256': digest(OUT / f'{name}.jsonl'), 'rows': len(payload)}
                  for name, payload in (('capture', capture), ('contrast', contrast),
                                        ('answers', answers))},
    }
    (OUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
