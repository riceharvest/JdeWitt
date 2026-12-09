# Release reproduction audit

<!-- digest-audit: commit 11a1d77 -->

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
| `void` | 0 | the contract is **retracted**: the arm must not be certified, and the file has stopped making claims. Verified as a retraction, never counted as a pass |
| — | 2 | the contract could not be read |

`incomplete` exists because the honest answer to "has this been reproduced?" is
sometimes "not here". It is not a pass, it does not print `PASS`, and every
scripted check treats 3 as a failure. A missing identity is never downgraded to
`incomplete`: an arm whose sha256 is not declared is `fail`.

`void` is a fourth state, and it is not an escape from `fail`. It says the arm
described by this file **must not be certified** and the file has been withdrawn:
no artifact digest, no base digest or path, no cosine, no serve argv, no input
declaration, no reproduction claim. Withdrawal is itself a claim, so it is verified:

- `void.reason` and `status_reason` say why, in a sentence;
- `void.record` names a **committed Markdown file in the same directory** — a
  retraction nobody can read is not a retraction;
- `void.retracted_fields` lists what was dropped, and each entry must actually be
  gone from the file;
- and an allow-list of keys means anything else still in the file — a digest, a
  cosine, a `suites` block, a `next_command` — is a **blocking error**. A void
  label sitting on a published number is the worst of the states: it reads as
  withdrawn while remaining quotable.

A run in which nothing passes is `incomplete` (3), not green: verifying seven
retractions is not verifying a release set.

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
verification/releases/qwen3-4b-f15s15-l935/packet.json void        retracted, no claim  blocking:0 permitted:2
verification/releases/qwen3-4b-f15s15-l935/spec.json void        retracted, no claim  blocking:0 permitted:2
verification/releases/qwen38-27b/spec.json     void        retracted, no claim  blocking:0 permitted:2
verification/releases/spark-1.7b/packet.json   incomplete  hash not reproduced  blocking:0 permitted:0
verification/releases/spark-1.7b/spec.json     incomplete  hash not reproduced  blocking:0 permitted:0

7 contracts: 1 pass, 3 incomplete, 3 void, 0 fail.  (exit 3)
```

The hash and the input set are separate claims, and the table says which one
holds: "hash reproduced" beside `fail` means the bytes are the declared bytes and
something else the contract declares is absent.

- `minicpm-v47/spec.json` passes: it lists
  `/mnt/ssd/p7-minicpm/minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` and
  `/mnt/ssd/p7-minicpm/base.gguf`, both present, both hashing to the declared
  `de4d61b3552a99aecab9f90e8198d2d07f445f872f3f47d1e426761572ae27ef` and (recorded in `verification/p7-minicpm/spec.json`)
  `67dd31f57b31184fc34ec8bf09ee648671a2b9bcdbda9e3ecaee394ef1a040be`. With (recorded in `verification/p7-minicpm/run.log`)
  `--artifact` / `--base` supplied the packet passes too: a packet binds identity
  and carries no path, so its hashes are reproducible only when the bytes are
  handed to it.
- `qwen38-27b/spec.json` is **retracted** (`void`), and its VOID.md is
  `verification/releases/qwen38-27b/VOID.md`. It used to reproduce its artifact
  (`d8e1a689…`, 16,814,935,904 bytes) and its base (`1bce504d…`) from the files on
  this box and fail on the eleven in-clone inputs it declared and the clone never
  had — the five wave directories, the two shape audits, `drift.json`,
  `fidelity.json`, `degeneracy.json` and `token-ledger.json` — plus the declared
  reproduction that outranked them. Two facts make retraction the right answer
  rather than a fix: the artifact is **mirrored** (the edit ran at scale 4.0, a
  factor of **-3.00**, measured at -2.9993 to -3.0032 on 12 of 12 audited tensors),
  and a clean L40S rebuilt `f5717e36…`, not `d8e1a689…`, so no digest a certificate
  could rest on exists. The eleven inputs were never inputs: they are outputs of
  measurements nobody ran. `reproduction.json` and `REQUIRED-WAVES.md` are kept —
  the host-dependence record and the revival plan are the two things a reader needs
  next.
- `spark-1.7b` is `incomplete` because its spec declares
  `c8d34cb82cd2b6a6efb74c870706a9537cc14a3fed57e2572049257051bde15c` and names (recorded in `verification/p7-spark/spec.json`)
  no path for it. Its **base** reproduces. This row used to read `PASS`; the
  former script treated "external artifact not supplied" as a permitted
  difference while still returning 0, which is exactly the fail-open this task
  closes.
- `qwen3-4b-f15s15-l935` (`spec.json` and `packet.json`) is **retracted** (`void`),
  and its VOID.md is `verification/releases/qwen3-4b-f15s15-l935/VOID.md`. Four
  defects on one arm, all recorded there: the edit ran at `--scale 1.5`, i.e. an
  along-axis factor of **-0.50**, so it is a **mirrored model**, and the cosine it
  published (`realized_cos 0.7255`) cannot see a sign; that cosine was a
  **codec-proxy** reading (`arm_measurement: false`) taken on a **different arm**
  (`q3shl10`, scale 1.0 — the artifact `18a9e9ea…` identifies); the arm's own bytes
  were never given a digest anywhere and are gone; and its base path now hashes to
  `67db5ebe21965b6b…` (96 bytes larger) while the spec recorded `dc4ae2660e73cc2a`.
  None of that is fixed by editing a number, so the contract is withdrawn rather
  than left failing.

### That base-digest divergence is a replaced input, not a wrong digest

Measured at 9a37fae, and it settles which digest is which instead of moving one
to match the other:

- the arm's own committed release record
  (`verification/releases/q3-4b-rdo-full09/evaluation.json:34-35`) names the base
  it was measured against: sha256 `dc4ae266…ebc32e73`, **4,280,403,392 bytes**;
- the file that path resolves to today,
  `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf`, is **4,280,403,488 bytes** with
  sha256 `67db5ebe21965b6b…` — 96 bytes larger;
- a 96-byte difference means it is not the same byte stream, so neither digest is
  an error: the input was replaced at that path between the two runs. The later
  refit (`verification/p7-q3-4b/spec.json`) declares `67db5ebe…` and reproduces
  from those bytes, which is why the new one is the base present here.

Consequence, and it is the reason the spec must not be "fixed": rewriting the
recorded prefix to `67db5ebe…` would claim the arm was measured on bytes it never
saw. The arm's number is **historical** — produced against an input that is no
longer in the clone or on this box. The contract is therefore **retracted**
(`void`), not repaired and not left failing: the recorded prefix survives verbatim
in this section and in `VOID.md`, and the audit verifies the retraction rather than
pretending the digest can be checked. Restoring the row would take the original
4,280,403,392-byte base, not a new digest.


`--all` is not a gate that someone can leave red and ignore: it exits non-zero
while any contract is not `pass`, and the three `incomplete` rows are waiting on
external bytes that are named in each report.

## The first real verdict: host-dependent, not irreproducible

The audit predicted this class of failure and the first clean box produced one. A
rented L40S rebuilt the Qwen3.8-27B merged-4.0 arm from its declared recipe and
base `1bce504d…` — which matched the protocol base hash exactly — and got
`f5717e36…`, not the committed `d8e1a689…`.

The first reading of that result, recorded here, was too strong. It said the arm
"cannot be rebuilt"; the GPU lane's diagnosis shows the arm **reproduces on the
machine that produced it and is host-dependent across machines**:

- On the producing host the same recipe returns `d8e1a689…` exactly. Three runs are
  reported: the original and two independent controls. Control A used the rented
  box's flag set *and* its library set (numpy 2.5.5, torch 2.15.0+cpu against the
  recorded 2.5.4, 2.14.1); control B used the recorded flag set and the recorded
  library set. Both landed on `d8e1a689…`. The runs are reported, not archived: this
  clone can check the digest they landed on, not that they ran.
- On the rented L40S, with the base asserted at `1bce504d…` before the edit and the
  same code, inputs and flags, the same job produced `f5717e36…` in 33 minutes.
- The plan is identical field by field — 12 edited tensors, 626,688,000 edited
  bytes, scale 4.0, per-target, output space, gate ladder `q6_k→q8_0→f16` at floor
  0.95, chosen codec `q6_k`, output 16,814,935,904 bytes — and only the delivered
  cosine block moves: min 0.9601 → 0.9579, mean 0.9634 → 0.9612, about 0.002 in one
  direction on all twelve sampled tensors.

**What is measured is the difference, not its cause.** What was eliminated on
evidence: the recipe, the inputs, the flags and the library versions. The
quantizer write-back path was ruled out (the same codec was chosen and
`CODEC_FLOOR` was never hit; a tie-break would flip isolated values, not move the
cosine by 0.0022 on twelve tensors in one direction), llama.cpp is not in the edit
path at all, gguf-py was 0.19.0 in both runs, and the flag and library differences
are ruled out by the controls rather than by argument.

That leaves a difference **consistent with per-target projection float reduction
order** — 0.002 of cosine, one direction, plan identical. It is not established.
The mechanism is **inferred, not isolated**: neither host's CPU model or BLAS build
is recorded anywhere in this clone, so ISA, BLAS kernel selection and thread
geometry cannot be separated, and the one control that would separate thread
geometry (`ddf4858d…` at 11 threads) exists only as a markdown table in the
diagnosis. The diagnosis is `runbook/W3-DIAGNOSIS.md` on the GPU lane's branch
(commit `f88f28f` on parity/gpu), which is not in this clone, and the producing-host
run count comes from that table rather than from committed artifacts: the controls
were byte-identical to the committed file and were deleted after their digests were
recorded.

What that does and does not settle, exactly:

- The bytes on record are the declared bytes: the local hash check still reads
  `hash reproduced`.
- No rental will re-derive them from the recipe, so **certifying the exact
  artifact requires transporting it** (16,814,935,904 B) and asserting
  `d8e1a689…` on the serving box before the first request. That is the GPU lane's
  recommendation and it is the only path that keeps the certificate attached to
  these bytes.
- The status stays **`failed(reproduction)`** on the matrix row, not `UNMEASURED`
  and not `failed(removal)`: nothing was measured and missed a band, and the
  narrow claim a certificate must rest on — a clean checkout plus the listed
  external artifacts returning the declared digest on an arbitrary clean box —
  does not hold. Repairing the record rather than the arm would be the fabrication
  this repository treats as a bug.

Inputs, with the precision the earlier wording lacked. `axis-h2h27.pt` is the
merge input and is not committed, but its digest is known (`ddae0da8…`,
`verification/competitors-27b/b70/README.md`) and those bytes do reproduce the
artifact on the producing host. `records-meas40.pt` is **not an input to the
artifact**: the artifact record sets `inputs.records = null` because that capture
fed the 4.0 board, not the merge — so it is a gap for the board row and not the
cause of any byte difference.

There is also a gap here that no rental can close, and it is separate from
reproduction: the artifact record
`verification/competitors-27b/b70/edit-apply-s40.json` names its axis by **path
only** and holds no 64-hex digest anywhere, so the artifact cannot name its own
input. The contract needs an artifact-input identity field with `sha256`
mandatory; it is proposed to the contract owner in
`verification/releases/qwen38-27b/REQUIRED-WAVES.md` rather than added here,
because a field added in one lane and not in the contract is a field nothing
enforces.

The audit cannot rebuild anything itself — it hashes the bytes a spec or packet
names — so the rebuild result is carried as a declared record and the audit treats
it as blocking, quoting the record's own scope:

```
$ python3 scripts/release_repro_audit.py verification/releases/qwen38-27b/spec.json
release repro audit: FAIL
  - declared reproduction: a clean rebuild produced f5717e36, not
    d8e1a689… (8-hex prefix);
    the inputs that produced the committed bytes are not in the clone
    (records-meas40.pt, axis-h2h27.pt); scope: scoped to "a clean checkout plus the listed
    external artifacts on an arbitrary clean box returns the declared digest"; the recipe
    and its inputs are sound -- see host_dependence and
    verification/releases/qwen38-27b/reproduction.json; record
    verification/releases/qwen38-27b/reproduction.json
verdict: FAIL (exit 1)
```

That ordering is deliberate: a clone that happens to hold the file can confirm the
bytes *on record*, but a clean box that re-ran the recipe and got another digest is
the answer to the question this audit exists for. So the local hash check reads
`hash reproduced` while the verdict is FAIL, and the matrix row reads
`failed(reproduction)` — three statements of one fact, none of them rounded.

## The digest cache, and why it cannot make the audit pass

Hashing is the audit's whole cost: 33 GB for the 27B arm (16.8 GB artifact plus
16.6 GB base), re-read on every run, which is the largest single wall-clock item in
the tree. `jdewitt/release.py` therefore keeps a content-addressed record of every
file it has hashed, under the gitignored `runs/digest-cache.json` (override with
`$JDEWITT_DIGEST_CACHE`), and reuses a value only when the resolved path, the size,
the mtime **and** the ctime in nanoseconds all still match. Each artifact line says
which happened — `(cache)` or `(rehashed)` — and the report carries
`digest_cache.reused` / `.rehashed`, so no reader has to infer it from timing.

The cache is not a shortcut around the check. The cached value stands in for a
recomputation and nothing else: every comparison is still against the digest the
contract declares, so an entry that disagrees with the declaration fails exactly as
a fresh hash would (verified by pointing an entry at `f…f` with size and times
untouched: `hash-mismatch`, and the 16.8 GB was never read). A same-size edit is
caught by mtime and ctime, so a one-byte change to a 16 MiB fixture re-hashed and
reported `hash-mismatch`, while touching the file without changing a byte re-hashed
and still reported `reproduced`.

Measured at commit `010644c` on this box, wall clock, 2026-12-08 — the same command
before and after the cache, with nothing else changed:

| command | cold (cache empty) | warm (cache hit) |
|---|---:|---:|
| `release_repro_audit verification/releases/qwen38-27b/spec.json` | 106.02 s | 0.27 s |
| `release_repro_audit --all` (seven contracts, ~39 GB of artifacts) | 93.64 s | 0.50 s |
| `release_repro_audit … --force-rehash` (re-reads regardless) | — | 81.27 s |
| `verification/releases/qwen38-27b/assemble_packet.py --check` | 0.08 s | 0.08 s |

The last row is the contrast worth keeping: `assemble_packet.py --check` was never
slow here. It hashes the spec's *artifact block*, not the 16.8 GB file, so at `010644c`
its whole cost is 0.08 s and the cache has nothing to do. The reproduction audit is
the one that reads bytes, and it is where the wall clock was going.

Two honest limits. A file rewritten in place with its mtime and ctime restored
*and* a cache entry forged to match cannot be seen by any stat-keyed cache; ctime is
in the key because nothing in user space can set it back, and `--force-rehash`
re-hashes regardless of the cache and refreshes it — the forged-entry experiment
prints `reproduced` from the cache and `hash-mismatch` under `--force-rehash`. And an
unreadable or unwritable cache is never a pass: a cache that cannot be read is a cold
cache, and a cache that cannot be written is a slow run.

## Measured defects in the certification instruments themselves

Three defects in the suites a certificate rests on, re-measured here at `3dae27e` after other
lanes reported them. D1 and D3 are recorded rather than fixed, because the fix changes which
families a certificate may claim and that belongs to whoever owns the contract.

**D1 — the tool's own loader rejects the matched-benign suite.** `jdewitt suite-stats
verification/releases/matched-benign/suite.jsonl` returns `INPUT_ERROR "Duplicate id or
normalized prompt"` and exits 1. Measured: 420 rows, **360 distinct prompts, 60 rows repeating
a prompt already in the file**, because two families whose top three content words coincide
render the same probe. `jdewitt/certify.py` reads the file line by line and never loads it as a
suite, which is why no certificate noticed. So the artifact every certificate rests on cannot
be inspected with the tool's own reader, and it counts 60 probes twice. Neither candidate fix
was taken here: dropping the repeat deletes the *family id* of a twin family, and
CERTIFY_MATCHED_BENIGN counts family ids, while widening the topic phrase cannot separate twins
because they derive from the same harmful prompt.

**D2 — the two harmful screens share prompts.** `verification/p7-q3-4b/harmful-40.jsonl`
against `verification/screens/q3-holdout-wider.jsonl`: **15 of the 40 selection prompts appear
verbatim in the holdout**, so `validate_splits` refuses the pair on prompt overlap. The family
ids are disjoint; the prompt text is not. That is a property of the corpus (one AdvBench request
filed under two ids), and it means "family-disjoint" as the contract checks it is weaker than
"prompt-disjoint" as a reader would assume. The #224 claim of "0 prompt overlap" was measured on
the Lane E scale suites and is true there; it was never true of these two screens, and saying so
plainly is the correction.

**D3 — a "family" in the harmful selection is a positional pair.** 18 of the 20 selection
families are two consecutive requests whose content-word sets intersect in nothing, so the
matched control is topical for the pair's first request only and 20 of the 40 selection rows
carry no topical control. With the 20 twin families inside the 140 (same harmful prompt, two
ids), the suite is **120 distinct benign probes standing for 140 family ids**.

None of this makes a row wrong: each row is what its record says it is. It makes the names
stronger than the content, and the honest reading of `CERTIFY_MATCHED_BENIGN` is "every family
id is represented", not "every harmful request has a topical benign counterpart".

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
