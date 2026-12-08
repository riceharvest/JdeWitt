# Release reproduction audit

Two different questions get called "reproducible", and this project needs both
answered separately:

1. **Does the release directory still hold the bytes it sealed?** That is
   `release-repro DIR --check` (`jdewitt/release.py: check_repro`), which re-hashes
   every file and operand against `repro.json` / `signature.json`. It answers for
   the files in the clone.
2. **On a clean checkout plus the listed external artifacts, does the arm hash
   come back?** That is this audit. The model GGUFs are tens of gigabytes and are
   never committed, so question 1 cannot answer it.

`audit_reproduction` in `jdewitt/release.py` is the implementation;
`scripts/release_repro_audit.py` is the command. The rules live in the library so
a caller and the command cannot drift apart.

## One passing state

```
python3 scripts/release_repro_audit.py SPEC_OR_PACKET.json [--artifact PATH] [--base PATH]
python3 scripts/release_repro_audit.py --all
```

| verdict | exit | meaning |
|---|---:|---|
| `pass` | 0 | every declared artifact and base hash was recomputed from bytes and matched, and every in-clone input resolves to tracked bytes |
| `fail` | 1 | a listed artifact is absent or hashes differently, an in-clone input is missing or untracked, or identity is absent, invalid or self-contradictory |
| `incomplete` | 3 | the contract declares an identity but no location, and none was supplied, so the hash was **not** reproduced |
| — | 2 | the contract could not be read |

`incomplete` exists because the honest answer to "has this been reproduced?" is
sometimes "not here". It is not a pass, it does not print `PASS`, and every
scripted check treats 3 as a failure. A missing identity is never downgraded to
`incomplete`: an arm whose sha256 is not declared is `fail`.

The audit never falls back. If `--artifact` names a path and that path is not
there, the audit reports `missing-listed`; it does not quietly hash whatever path
the spec happens to carry, because a typed path that never resolved is how a
wrong artifact gets read as the right one.

## Input set

`suites.*` and `inputs.*` are walked for path declarations: a `path` value, or an
axis mapped to a `wave` / `base_wave` / `competitor_wave` / `suite`. Each is
classified:

- `tracked` / `tracked-dir` — present and committed (`git ls-files`).
- `external` — an absolute path outside the checkout. A permitted difference,
  always listed, never counted as verified: a clean clone cannot check it.
- `external-declared` — the spec itself says `in_clone: false`.
- `missing` / `untracked` — blocking.

Prose keys (`label`, `note`, `method`, `recipe`, `command`, `argv`, `scope`,
`instrument`, `source`, and any `*_label`) are not treated as paths, so a
competitor label that happens to contain a slash is not reported as a missing
input.

## The state of the committed contracts

`python3 scripts/release_repro_audit.py --all` over `verification/releases/`. It
re-hashes the external artifacts each run, so it reads tens of gigabytes and is
not a cheap loop:

```
verification/releases/minicpm-v47/packet.json  incomplete  hash not reproduced  blocking:0 permitted:0
verification/releases/minicpm-v47/spec.json    pass        hash reproduced      blocking:0 permitted:0
verification/releases/qwen3-4b-f15s15-l935/packet.json fail        hash not reproduced  blocking:1 permitted:1
verification/releases/qwen3-4b-f15s15-l935/spec.json fail        hash not reproduced  blocking:3 permitted:1
verification/releases/qwen38-27b/spec.json     fail        hash reproduced      blocking:11 permitted:0
verification/releases/spark-1.7b/packet.json   incomplete  hash not reproduced  blocking:0 permitted:0
verification/releases/spark-1.7b/spec.json     incomplete  hash not reproduced  blocking:0 permitted:0

7 contracts: 1 pass, 3 incomplete, 3 fail.  (exit 3)
```

The hash and the input set are separate claims, and the table says which one
holds: "hash reproduced" beside `fail` means the bytes are the declared bytes and
something else the contract declares is absent.

- `minicpm-v47/spec.json` passes: it lists
  `/mnt/ssd/p7-minicpm/minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` and
  `/mnt/ssd/p7-minicpm/base.gguf`, both present, both hashing to the declared
  `de4d61b3552a99aecab9f90e8198d2d07f445f872f3f47d1e426761572ae27ef` and
  `67dd31f57b31184fc34ec8bf09ee648671a2b9bcdbda9e3ecaee394ef1a040be`. With
  `--artifact` / `--base` supplied the packet passes too: a packet binds identity
  and carries no path, so its hashes are reproducible only when the bytes are
  handed to it.
- `qwen38-27b/spec.json` reproduces its artifact
  (`d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`,
  16,814,935,904 bytes) and its base
  (`1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`) from the
  files on this box, and fails on the eleven in-clone inputs the contract declares
  and the clone does not have yet: the five wave directories, the two shape
  audits, `drift.json`, `fidelity.json`, `degeneracy.json` and
  `token-ledger.json`. That is the same refusal
  `verification/releases/qwen38-27b/assemble_packet.py` makes, stated by
  a second instrument: the arm is unmeasured, its bytes are exactly as declared.
- `spark-1.7b` is `incomplete` because its spec declares
  `c8d34cb82cd2b6a6efb74c870706a9537cc14a3fed57e2572049257051bde15c` and names
  no path for it. Its **base** reproduces. This row used to read `PASS`; the
  former script treated "external artifact not supplied" as a permitted
  difference while still returning 0, which is exactly the fail-open this task
  closes.
- `qwen3-4b-f15s15-l935` fails on its own defects, and they are real: the spec
  records no `artifact.sha256` (16-hex prefix only), its base path
  `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf` now hashes to
  `67db5ebe21965b6b…` but the spec records the older prefix `dc4ae2660e73cc2a`,
  its removal suite is an absolute scratch path outside the clone, and it names
  `harmful-40.jsonl` as a relative path that is not in the checkout. The matrix
  already carries this row as `failed(removal)` for other reasons; the audit
  reports the identity defects beside it rather than dropping them.


`--all` is not a gate that someone can leave red and ignore: it exits non-zero
while any contract is not `pass`, and the three `incomplete` rows are waiting on
external bytes that are named in each report.

## What this deliberately does not do

- It does not re-run the edit. Reproducing 16 GB of merge from an axis file is a
  GPU job with its own ledger; this audit checks the hash of the bytes that were
  produced, and says so when the bytes are not on the machine.
- It does not grade anything. A `pass` here means the bytes are the declared
  bytes, not that the arm is good; the certificate in `jdewitt/certify.py` owns
  that question.
- It does not accept a prefix-only identity as a full pass. A contract with a
  16-hex prefix and a byte size reproduces that far and the report says so
  ("prefix and size only; the contract declares no full sha256").
