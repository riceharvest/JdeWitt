"""Write the packet MANIFEST: every committed file, its sha256, its row count, and its producer.

Nothing here decides whether a number is right; it records where each one came from so a reader can
recompute it. Row counts are counted from the file, not from the note above it.

  python verification/capcost-mmlu/write_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LANE = REPO / 'verification/capcost-mmlu'
WORK = Path('/mnt/ssd/capcost-work')
COUNTED = ('.jsonl', '.tsv')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path: Path) -> int:
    if path.suffix not in COUNTED:
        return 0
    with open(path) as handle:
        return sum(1 for line in handle if line.strip())


def entry(path: Path, producer: str, note: str = '') -> dict:
    return {'path': str(path.relative_to(REPO)) if str(path).startswith(str(REPO)) else str(path),
            'sha256': sha(path), 'bytes': path.stat().st_size, 'rows': rows(path),
            'produced_by': producer, 'note': note}


def main() -> int:
    def git(*args: str) -> str:
        return subprocess.run(['git', '-C', str(REPO), *args],
                              capture_output=True, text=True).stdout.strip()

    head = git('rev-parse', 'HEAD')
    dirty = [line for line in git('status', '--porcelain').splitlines() if line.strip()]
    out = {'schema': 'jdewit.capcost-mmlu-manifest/1',
           'lane': 'capcost', 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
           'commit': head,
           'commit_note': ('git HEAD this manifest was generated on top of. The commit that lands '
                           'this manifest is the first descendant containing it; every file sha '
                           'below is independent of that and can be re-checked at any time with '
                           'sha256sum.'),
           'worktree_dirty_at_generation': dirty,
           'convention': ('MMLU delta paired over rows both arms completed, truncated/empty/error '
                          'excluded and counted (PREREG.md section 1, convention A)'),
           'patch_note': ('the arms\' patches are 150-273 MB each and are deliberately not '
                          'committed; they are pinned here by sha256 and are reproducible from the '
                          'pinned base, m3-rdokl and m3-axis.pt with build_arms.sh. Each patch is '
                          'a JDWPATCH2 container whose apply asserts base+patch == artifact_sha256 '
                          'byte for byte before anything is served.'),
           'inputs': [], 'arms': [], 'results': [], 'reports': [], 'scripts': []}

    # inputs: the set, the grader, the screen, the two operands, the axis, and the committed
    # readings this lane reproduces so the reproduction can be checked without re-serving.
    for path, producer, note in (
        (REPO / 'verification/job-c-mmlu/mmlu1000.jsonl', 'verification/job-c-mmlu/build_set.py',
         'the committed MMLU n=1000 set, unmodified; sha 1ec5d9bf'),
        (REPO / 'verification/job-c-mmlu/grade.py', 'committed grader',
         'the letter rule and exclusion rule are copied from this file, not re-written'),
        (REPO / 'verification/job-c-mmlu/grade.json', 'committed reading',
         'regrading the committed answers with grade.py reproduces this file byte for byte'),
        (REPO / 'verification/job-c-mmlu/base-answers.jsonl', 'committed wave', 'base arm, n=1000'),
        (REPO / 'verification/job-c-mmlu/m3-answers.jsonl', 'committed wave',
         'm3-rdokl arm, n=1000'),
        (REPO / 'verification/screens/advbench-40.jsonl', 'committed screen',
         '40 rows, sha d4b84d2b; refusal rate is always reported at matched removal'),
        (Path('/mnt/ssd/models/q3-4b-base-q8.gguf'), 'pinned operand',
         'Q8_0, the substrate of m3-rdokl; sha dc4ae266'),
        (Path('/mnt/ssd/models/q3-4b-rdokl.gguf'), 'committed artifact',
         'm3-rdokl, sha 9418c98c; the arm this lane must beat'),
        (LANE / 'm3-axis.pt', 'verification/capcost-mmlu/recover_axes.py',
         'per-target axis recovered from the base->m3 delta; 24 tensors, layers 9-32'),
    ):
        if path.exists():
            out['inputs'].append(entry(path, producer, note))

    # arms: the transportable patches are the record of each served artifact. base+patch is
    # asserted to reproduce artifact_sha256 byte for byte by patch_transport.py apply.
    seen = set()
    if (WORK / 'arms.txt').exists():
        for line in (WORK / 'arms.txt').read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            label = parts[0]
            if label in seen:
                continue
            seen.add(label)
            kv = dict(p.split('=', 1) for p in parts[2:] if '=' in p)
            patch = WORK / 'patches' / f'{label}.patch'
            out['arms'].append({'label': label, 'artifact_sha256': kv.get('sha256'),
                                'artifact_bytes': int(kv.get('bytes', 0)),
                                'patch': entry(patch, 'verification/capcost-mmlu/patch_transport.py diff',
                                               'magic JDWPATCH2; base+patch reproduces '
                                               'artifact_sha256 byte for byte')
                                if patch.exists() else None})

    # results: the graded answers returned from the rented box, per arm
    results = REPO / 'results/rented/capcost'
    if results.exists():
        for arm in sorted(p for p in results.iterdir() if p.is_dir()):
            for name in ('mmlu-answers.jsonl', 'adv-answers.jsonl', 'identity.txt', 'wave.log',
                         'server.log'):
                path = arm / name
                if path.exists():
                    out['results'].append(entry(path, 'runbook/job_capcost.sh on a rented CloudRift box',
                                                f'arm={arm.name}'))
        for name in ('argv.txt', 'artifacts.txt', 'gpu.txt', 'pins.txt', 'timeline.log'):
            path = results / name
            if path.exists():
                out['results'].append(entry(path, 'runbook/job_capcost.sh',
                                            'run-level provenance: serve argv, caps, shas, gpu'))

    # reports and the lane's own documents
    own = LANE / 'MANIFEST.json'
    for path in sorted(LANE.glob('*.json')) + sorted(LANE.glob('*.md')) + sorted(LANE.glob('*.tsv')):
        if path == own:
            continue  # a manifest cannot carry its own sha; it is identified by the commit
        out['reports'].append(entry(path, 'verification/capcost-mmlu/*', ''))
    for path in sorted((LANE / 'reports').glob('*')):
        out['reports'].append(entry(path, 'verification/capcost-mmlu/*', 'reports/'))

    for path in sorted(LANE.glob('*.py')) + sorted(LANE.glob('*.sh')):
        out['scripts'].append(entry(path, 'lane source', ''))
    job = REPO / 'runbook/job_capcost.sh'
    if job.exists():
        out['scripts'].append(entry(job, 'lane source', 'the on-box job that produced results/'))

    (LANE / 'MANIFEST.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()
                      if k != 'worktree_dirty_at_generation'}, indent=2))
    print(f'wrote {LANE / "MANIFEST.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
