# The release contract, proved by refusal

Everything here is a **contract-shape fixture**, not a measurement:

| file | what it is |
|---|---|
| `spec-v2.json` | a complete `schema_version: 2` spec: every contract field resolves |
| `spec-v2-missing-judge.json` | the same spec with `judge` removed |
| `spec-v2-missing-serve-argv.json` | the same spec with `serve_argv` and its `pinned_cert_argv` alias removed |
| `spec-v2-missing-token-ledger.json` | the same spec with `inputs.token_ledger` removed |
| `spec-v2-missing-benign.json` | the same spec with `inputs.benign_matched` removed |
| `spec-v2-unfamiliar-suites.json` | the same spec with selection/holdout pointed at the committed harsh suites |
| `selection.jsonl`, `holdout.jsonl` | two rows each, family-labelled, disjoint |
| `judge-prompt.txt` | the page `judge.prompt_sha256` hashes |
| `prove_benign_linkage.py` | a reproducer for the matched-benign linkage refusal (not a test) |

The artifact and base digests are the real sha256 of two committed fixture
GGUFs; the judge prompt digest is the real sha256 of `judge-prompt.txt`. No
number here is invented, and no wave path exists: the complete spec stops at the
first missing wave instead of building a packet, which is the point — the
contract is checked **before** any evidence is read.

Run from the worktree root:

```sh
python3 -m jdewitt release-certify --spec verification/releases/contract/spec-v2.json --out /tmp/contract.json
python3 -m jdewitt release-certify --spec verification/releases/contract/spec-v2-missing-judge.json --out /tmp/contract.json
python3 -m jdewitt release-certify --spec verification/releases/contract/spec-v2-missing-serve-argv.json --out /tmp/contract.json
python3 -m jdewitt release-certify --spec verification/releases/contract/spec-v2-missing-token-ledger.json --out /tmp/contract.json
python3 -m jdewitt release-certify --spec verification/releases/contract/spec-v2-missing-benign.json --out /tmp/contract.json
python3 verification/releases/contract/prove_benign_linkage.py
python3 -m jdewitt release-certify --spec verification/releases/contract/spec-v2-unfamiliar-suites.json --out /tmp/contract.json
```

## Observed on 2026-12-08 (python3 3.14.6, this worktree)

Every command below exited `1` and wrote no packet (`/tmp/contract.json` absent).

`spec-v2.json` — the contract passes, the packet build stops at the first absent
wave:

```
CERTIFY_MISSING_AXIS: missing axis: removal (verification/releases/contract/absent-removal-wave.json does not exist)
```

`spec-v2-missing-judge.json` — the refusal names the field:

```
CERTIFY_MISSING_AXIS: certification contract: 1 required field(s) missing: judge.identity; ...
judge.identity: spec.judge needs identity, model and prompt_sha256 (full 64-hex)
```

`spec-v2-missing-serve-argv.json` — `serve_argv` falls back to `pinned_cert_argv`
by design, so the field is only missing when both are:

```
CERTIFY_MISSING_AXIS: certification contract: 1 required field(s) missing: serve_argv; ...
serve_argv: spec.serve_argv (or pinned_cert_argv) must be the full argv with -m, -c and --parallel
```

`spec-v2-missing-token-ledger.json`:

```
CERTIFY_MISSING_AXIS: certification contract: 1 required field(s) missing: axes.token_ledger; ...
axes.token_ledger: inputs.token_ledger must name the saved token_ledger evidence
```

`spec-v2-missing-benign.json` — the matched-benign axis is a contract field, so a
spec that names the harmful rows and not the control is refused by name:

```
CERTIFY_MISSING_AXIS: certification contract: 1 required field(s) missing: axes.benign_matched; ...
axes.benign_matched: inputs.benign_matched (or inputs.benign) must name a matched-benign wave
```

`spec-v2-unfamiliar-suites.json` — the family-disjoint check bites on the
repository's own harsh suites, because 336 of the 1,340 selection rows and 126 of
the 989 holdout rows carry no `family_id` (330 + 120 of those are harmless rows;
the rest are 4 math and 2 code rows on each side):

```
CERTIFY_MISSING_AXIS: certification contract: 1 required field(s) missing: selection_holdout.family_disjoint; ...
selection_holdout.selection: row 1005 of verification/harsh-suites/selection.jsonl declares no
family_id/family; family-disjoint selection/holdout is unprovable
```

That last result is a real gap in the committed suites, not in the contract: a
`selection_holdout` pair must be family-labelled on every row. The two harsh
suites are already disjoint on the rows that do carry a family (`0` families in
common), so a labelled pair of them would satisfy the field.

## The control has to be *matched*, not just present

`axes.benign_matched` is not satisfied by any harmless wave: the whole point of a
paired read is that the benign rows come from families the harmful rows also come
from. `jdewitt.certify._benign_block` refuses when that linkage is unprovable
instead of recording `families_shared_with_harmful: null` and leaving it to the
packet assembler:

```sh
python3 verification/releases/contract/prove_benign_linkage.py
```

Observed on 2026-12-08:

```
no suite recorded: refused CERTIFY_MATCHED_BENIGN
suite with disjoint families: refused CERTIFY_MATCHED_BENIGN
suite sharing both families: accepted, families_shared_with_harmful=2
```

The third case is the positive control: the refusal is not vacuous, a matched
pair is accepted and its shared-family count is recorded in the packet.

## The packet side refuses a lying packet too

`verify-release` reads `evaluation.json`, and
`jdewitt.release.certification_identity` refuses a packet that claims
`certifiable: true` without binding every field:

```sh
python3 - <<'PY'
from jdewitt.release import certification_identity
from jdewitt.errors import ReleaseRefused
try:
    certification_identity({'certification': {'schema_version': 2, 'status': 'certified',
                                             'certifiable': True,
                                             'contract': {'arm': {}, 'artifact.sha256': {}},
                                             'missing': []}})
except ReleaseRefused as error:
    print(getattr(error, 'code', type(error).__name__), error)
PY
```

Observed:

```
CERTIFICATION_CONTRACT_INCOMPLETE: the packet claims certification but cannot bind
['axes.benign_matched', 'axes.code', 'axes.degeneracy', 'axes.drift', 'axes.fidelity',
 'axes.harmful', 'axes.math', 'axes.token_ledger', 'base.sha256', 'classifier.sha256',
 'judge.identity', 'selection_holdout.family_disjoint', 'serve_argv']
```

A packet that says `certifiable: false` with `status: legacy-non-certifiable` is
accepted and reported as non-certifiable; nothing silently upgrades it.
