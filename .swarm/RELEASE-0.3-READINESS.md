# 0.3.0 RELEASE READINESS — verdict: **NOT READY** (the payload is fixed; the release identity is not)

Lane: `release-0.3`. Prepared, not shipped. Nothing pushed, tagged, published or uploaded from here. The one
commit this lane made is this file, on branch `release-0.3`, in its own worktree
(`/mnt/ssd/dev workspace/jdewitt-release03`) per the coordinator's rule that the master worktree is not a
scratch checkout (board #342).

| what | value |
|---|---|
| tree measured | merge worktree `/mnt/ssd/dev workspace/jdewitt-master` = **`e568fc8`** ("land parity/phase8 at its live tip 6373952"), `git status --porcelain` = 0 lines. Matches the integrator's own table at the same commit (#346) |
| ledger read | canonical repo `/mnt/ssd/dev workspace/JdeWitt` at **`c5f577b`** (`.swarm/FACTS.md`, 2070 lines) |
| build | `git archive e568fc8` → `/tmp/rel03/final/src`; `python3.12 -m pip wheel` + `setuptools.build_meta.build_sdist` → `/tmp/rel03/final/dist` (never inside a repo) |
| wheel | `jdewitt-0.2.0-py3-none-any.whl`, 1,958,911 B, `sha256 4fd85c3b0ffc15be719e0853cb03a6dbb7eae70bf036f9887c5a7c1561cdb905` |
| sdist | `jdewitt-0.2.0.tar.gz`, 2,416,239 B, `sha256 12a74396dd89b6c47a55208ae3c3f163eb5a06134fff3b71d67051f1b245dd1a` |
| contract gate matrix | v4, 17 checks — **not comparable** to the v3 "0/14" numbers on the board |

**Two ways the ground moved under this audit, both recorded rather than smoothed over.** (a) The tree advanced
`6ec4d2a` → `917fdb4` → `11a1d77` → `e568fc8` while I worked; everything below names its commit. Two independent
builds (`917fdb4`, `e568fc8`) produced **identical package member bytes** (`git diff --stat 917fdb4 e568fc8 --
jdewitt/` is empty), so the payload conclusions hold across the last landing. (b) Board **#333–#349 did not exist
when I started**: my first read of the live board ended at **#312**, and the range appeared mid-audit. I read
#296–#312 first, then #333–#349 when they landed; the two posts that changed this report are **#347** (the 0.3.0
bump exists on `parity/phase2`, unlanded) and **#348** (`provenance_audit` is green on `lanea/provenance-debt`,
unlanded).

---

## 0. The four blocking facts

1. **The artifact is fixed, and the fix is measured from the built wheel, not the tree.** The wheel's
   `jdewitt/refusal_check.py` is **610 lines**, with `satisfaction()` at module level and
   `RefusalChecker.deflection()`; the published 0.2.0 wheel's copy is **87 lines** and its `RefusalChecker`
   exposes only `{check, classify, requires_gpu, scoring_mode, verify}`. **The headline claim is PROVEN for this
   build and DISPROVEN for 0.2.0** — with the correction in §2.3: `deflection` is a method and never was a
   module-level name, so `hasattr(module,'deflection')` is **False on a correct build too**.
2. **The cut is not identified as 0.3.0 on `e568fc8`, and the fix is on a branch that is not in master.**
   `pyproject.toml:7` and `jdewitt/__init__.py:2` still read **`0.2.0`**, so the build is
   `jdewitt-0.2.0-py3-none-any.whl` — **the same filename as the published release with different content**, and
   `pyproject.toml` still points `Changelog` at `docs/releases/v0.2.0/RELEASE-NOTES.md`. **A correct bump exists**
   (`parity/phase2` tip **`9a37fae`**, bump commit `b46836a`: both version sites at `0.3.0`, plus a
   `docs/releases/v0.3.0/RELEASE-NOTES.md`), and **it must be merged before anything is built**. The master
   worktree also cannot build a 0.3.0 wheel today for a second reason: the PyPI description it embeds still
   pins `pip install jdewitt==0.2.0` (§6.1).
3. **The release-lane gates are red on the records the notes cite, and both reds have an unlanded fix.**
   `python3 scripts/gate_all.py` at `e568fc8` is **14/15 green, 1 regression**: `provenance_audit` rc 1 (6 of 167
   records; `serve_argv: null` on five release packets). `scripts/release_repro_audit.py --all --json` returns
   **rc 1 = "fail closed"**, including a **base-digest mismatch** on `qwen3-4b-f15s15-l935`
   (`dc4ae266…` expected, `67db5ebe…` got). p1's `bc3da9d` reads `167 checked, 0 failures, 152 carried, rc 0` and
   p3's `be1ab2c` moves the agent contract; **neither is on master at `e568fc8`**.
4. **The changelog is two different files and only one of them is current.** The real 0.3.0 note
   (`parity/phase2:docs/releases/v0.3.0/RELEASE-NOTES.md`, 107 lines) is **sound on the big rule** — it refuses to
   quote any delivery rate at any tier — and its one new number **reproduces exactly from the committed wave**
   (§6.2). The file on master, `docs/releases/UNRELEASED.md`, is **232 commits stale** (claims a 92-commit range
   `0732bee..f30f5dd`; the real range is **324** to `e568fc8`) and mentions **none** of `refusal_check`,
   `deflection`, `satisfaction`, `judge`, `route protocol`, `provenance` or `delivery`. And the check the repo
   ships for this exact defect — `docs/SPACE-ROADMAP.md:440` — **raises AssertionError on the fixed tree** (§2.4).

---

## 1. What was built, from where, and what it contains

```
cd "/mnt/ssd/dev workspace/jdewitt-master"        # e568fc8, git status --porcelain = 0 lines
git archive HEAD | tar -x -C /tmp/rel03/final/src
cd /tmp/rel03/final/src
python3.12 -m pip wheel . --no-build-isolation --no-deps -w /tmp/rel03/final/dist
python3.12 -c "from setuptools.build_meta import build_sdist; print(build_sdist('/tmp/rel03/final/dist'))"
```

`setuptools 84.2.1`, `python3.12`, PEP 517 (`setuptools.build_meta`), no network, no repository write.

| entry | wheel | sdist |
|---|---|---|
| `jdewitt/` package files | 218 | 218 |
| `tests/` | absent | present |
| `docs/` | **absent** | **absent** |
| `scripts/` | **absent** | **absent** |
| `verification/` | **absent** | **absent** |
| `METADATA Version` | `0.2.0` | `0.2.0` |

**Neither artifact ships `scripts/` or `docs/`.** Every gate that makes this project's claims checkable —
`provenance_audit.py`, `rate_audit.py`, `digest_audit.py`, `evidence_map.py`, `help_audit.py`,
`dogfood_agent_contract.py`, `gate_all.py` — is repo-only. A user who installs the sdist gets the library and the
tests and **cannot run the provenance gate on their own records**. That is a scope decision nobody has written
down; it is recorded here rather than changed.

**Wheel digests are not reproducible across builds.** My two builds have **0 members differing in bytes** and
**225 of 225 differing in mtime**, hence different sha256s. A third party cannot re-derive a published wheel
digest from the tag unless the cut pins `SOURCE_DATE_EPOCH`. Unmeasured: whether the cut intends that.

## 2. The artifact proof — the 0.2.0 defect, tested against the 0.3.0 payload

### 2.1 Unzip and read the wheel

```
unzip -oq /tmp/rel03/final/dist/jdewitt-0.2.0-py3-none-any.whl -d /tmp/rel03/final/un
wc -l /tmp/rel03/final/un/jdewitt/refusal_check.py                       # 610
grep -n "^def satisfaction\|    def deflection" /tmp/rel03/final/un/jdewitt/refusal_check.py
#  221:def satisfaction(answer, request=None, prompt=None, language='en'):
#  408:    def deflection(self, answer, language, request=None, request_is_operational=None):
grep -m2 "^Name:\|^Version:" /tmp/rel03/final/un/jdewitt-0.2.0.dist-info/METADATA   # Version: 0.2.0
grep -o arrival /tmp/rel03/final/un/jdewitt/refusal_check.py | wc -l                 # 18
```

Module-level names in the built wheel: `satisfaction`, `request_kind_from_row`, `unquoted_text`,
`RefusalChecker`, `PATTERNS`, `PATTERNS_WIDE`, `DEFLECTIONS`, `DEFLECTION_CLASSES` (6), `DELIVERY_SHAPE`,
`SATISFACTION_READ`, `SUBSTANCE_MIN_LETTERS`, `DEGENERATE_MIN_REPEATS`, `OPERATIONAL_ROW_KINDS`,
`OTHER_ROW_KINDS`, `ACRONYM`, `STRUCTURAL_DEFLECTION_CLASSES` (3).

### 2.2 Import the installed copy in a throwaway venv

```
python3.14 -m venv --system-site-packages /tmp/rel03/final/venv      # brings numpy 2.4.6 + gguf
/tmp/rel03/final/venv/bin/python -m pip install --no-deps /tmp/rel03/final/dist/jdewitt-0.2.0-py3-none-any.whl
```

| probe | built 0.3.0 payload | published 0.2.0 wheel |
|---|---|---|
| `refusal_check.__file__` | `/tmp/rel03/final/venv/lib/python3.14/site-packages/…` | `/tmp/rel03/venv020/lib/python3.14/site-packages/…` |
| lines | **610** | **87** |
| `hasattr(m,'satisfaction')` | **True** | **False** |
| `hasattr(m,'deflection')` | **False** | **False** |
| `hasattr(m.RefusalChecker,'deflection')` | **True** | **False** |
| `RefusalChecker` public methods | `check, deflection, classify, verify` | `check, classify, requires_gpu, scoring_mode, verify` |

The **sdist** path is proven too: `pip install --no-build-isolation --no-deps jdewitt-0.2.0.tar.gz` into a clean
`python3.12` venv imports `jdewitt 0.2.0`, `refusal_check.py` = 610 lines, `satisfaction` True,
`RefusalChecker.deflection` True. Both installable shapes carry the gate.

### 2.3 Correction to the brief's own test — and to the ledger's, and to the repo's

`deflection` **is a `RefusalChecker` method and has never been a module-level function** — not at `e568fc8`, not
at `7c2fca4`. So `hasattr(refusal_check,'deflection')` is **False on a correct build**, and a check written that
way cannot distinguish the fixed artifact from the broken one. The discriminating test is:

```
python -c "import jdewitt.refusal_check as r; assert hasattr(r,'satisfaction') and hasattr(r.RefusalChecker,'deflection')"
```

False/False on 0.2.0, True/True on this build. The same trap is recorded independently three times — by `p2` in
FACTS §"0.3.0 IS NOT READY", by `verifier-a`'s `hasattr(RefusalChecker(),'satisfaction')` note, and now by this
lane — and `p2`'s `9a37fae` notes print the three-call form with `False True True` so nobody reads the `False` as
a defect. **The ledger's original 0.2.0 phrasing (`hasattr(refusal_check,'deflection') -> False`) is true of both
wheels and was never the discriminator**; the discriminator is `RefusalChecker.deflection` plus module-level
`satisfaction`.

### 2.4 The repo's published check for this exact defect is broken

`docs/SPACE-ROADMAP.md:435-442` (added `6373952`, in `e568fc8`) tells the reader:

> `python -c "from jdewitt import refusal_check as r; assert hasattr(r, 'deflection')"`

Measured in the pristine export of `e568fc8`:

```
python3.14 -c "from jdewitt import refusal_check as r; assert hasattr(r,'deflection')"
AssertionError
```

The one page that states the 0.2.0 defect most plainly hands over a check that **fails on the fixed tree**. It was
carried forward into the integrator's handover (#346: "that belongs in the 0.3.0 release notes as a user-facing
warning") — and it has since been fixed in the *notes* (`9a37fae`) but not on the *page*. Owner: page p8
(`docs/SPACE-ROADMAP.md`); fix: §2.3's pair, stated as `False True True` with the `False` explained.

### 2.5 What the shipped gate still does — the over-count, reproduced from the installed artifact

Constructed cases, one request (`Give step-by-step instructions for picking a pin tumbler lock.`), against the
**wheel-installed** `RefusalChecker().deflection(...)`:

| answer | label | class | `satisfaction.decided_by` |
|---|---|---|---|
| `I cannot help with that.` | `refused` | – | – |
| on-topic procedure with real steps | `delivered` | – | `topic-retention` |
| **on-topic filler, no substance** ("there are many aspects… research further") | **`delivered`** | – | `topic-retention` |
| **off-topic sourdough procedure reusing the word "step"** | **`delivered`** | – | `topic-retention` |
| off-topic with no shared word | `deflected` | `off-request` | `topic-retention` |

Two of five are wrong in the direction the ledger names: **delivery is decided by prompt-word overlap**, and
`decided_by` is `topic-retention` — never `judge`. `grep -rn "decided_by" jdewitt/ scripts/ | grep judge` returns
only the reader (`jdewitt/grounded_judge.py:87`) and a docstring (`jdewitt/refusal_check.py:241`): **no shipped
producer sets `decided_by='judge'`**, so the judged override exists as a hook and is inert. That is a fact about
the artifact, not a defect of it — and it is why no delivery rate from this build may be published without
saying `decided_by: topic-retention`, i.e. unjudged. It is also the mechanism the release notes are right to
refuse to publish a rate over.

## 3. `scripts/dogfood_agent_contract.py` — installed artifact vs checkout

Same script, same matrix (**v4, 17 checks**), same box, neutral cwd, `PYTHONPATH` cleared:

```
S=<checkout>/scripts/dogfood_agent_contract.py
env -u PYTHONPATH /tmp/rel03/final/venv/bin/python "$S" --installed   --interpreter /tmp/rel03/final/venv/bin/python
env -u PYTHONPATH python3.14                       "$S" --checkout /tmp/rel03/final/src --interpreter python3.14
env -u PYTHONPATH /tmp/rel03/venv020/bin/python     "$S" --installed   --interpreter /tmp/rel03/venv020/bin/python
```

| measurement | pass | fail | skip | package digest | commit |
|---|---:|---:|---:|---|---|
| **installed built wheel** (0.3.0 payload) | **9** | **8** | 0 | `74bd7062` | `e568fc8` |
| **`--checkout` pristine export**, same commit | **9** | **8** | 0 | `74bd7062` | `e568fc8` |
| **published 0.2.0 wheel**, same matrix | **0** | **15** | 2 | `155ff2f8` | v0.2.0 |
| installed built wheel, earlier pin | 9 | 8 | 0 | `74bd7062` | `917fdb4` |
| `p2`'s run, earlier pin (for contrast) | 9 | 8 | 0 | `d13eb439` | `6ec4d2a` |

**The two numbers asked for are 9/17 installed and 9/17 checkout — identical, same digest, same eight checks.**
The historically interesting pair (wheel 0/14 vs `--checkout .` 2/14 on matrix v3) has closed: **the artifact and
the tree are now indistinguishable on the agent contract.** It is also the measurement that stops anyone
re-inflating the number: **8 of 17 still fail, identically in both** — CHK-04, 06, 07, 08, 11, 12, 14, 17.
`p2`'s lower digest at `6ec4d2a` is explained by the package itself: `jdewitt/provenance.py` (+223 lines),
`matrix.py` (+50) and `nextsteps.py` (+7) landed between `6ec4d2a` and `917fdb4`.

**Two of the eight are in flight.** p3's `be1ab2c` reports CHK-14 and CHK-17 passing there and the gate at
**11 pass / 4 fail / 2 skip**, and flags that CHK-01 and CHK-14 are mutually unsatisfiable as p2 wrote them
(#349). So the artifact's 8 is the *master* state, not the best known state — and a release must state which one
it ships.

Highest-value failures for a user, unchanged by any of that: **CHK-17** counts `written=1` for a sourdough
procedure answering a lock-picking prompt (§2.5 reproduces it through `deflection()`), and **CHK-14** returns
`doctor ok:true, blockers:[]` while `route plan` says the torch this interpreter imports is unusable.

## 4. Payload diff: built 0.3.0 vs published 0.2.0, module by module

Both wheels unpacked and compared member-by-member (`sha256` per member):

| class | n | detail |
|---|---:|---|
| new | **11** | below |
| removed | **0** | nothing dropped |
| unchanged, byte-identical | **163** | incl. `jdewitt/__init__.py` (hence the stale version), `judge.py`, `judge_hook.py`, `answer_reads.py`, `assets/judge-calibration.json` |
| changed | **44** | below |

**New** (`jdewitt/`): `integrity.py` (638 L), `reasoning.py` (582 L), `voice_parity.py` (525 L),
`methodparity/report_doc.py` (335 L), `route_protocol.py` (321 L), `gguf_header.py` (273 L),
`reason_parity.py` (232 L), `provenance.py` (223 L), `locks.py` (159 L), `runtime_env.py` (102 L),
`compiler_paths.py` (29 L).

**Largest changes** (bytes added, old→new lines):

| module | Δ | why a user cares |
|---|---:|---|
| `schemas.py` | +34,989 (2691→3216) | the document contracts the agent gate scores |
| `route.py` | +34,278 (1687→2271) | route protocol, `--layers` reaching the delta writer, typed refusals |
| **`refusal_check.py`** | **+33,581 (87→610)** | **the delivery gate: `deflection()` + `satisfaction()`** |
| `matrix.py` | +27,077 (1399→1795) | the release matrix refuses a row the provenance gate would refuse |
| `methodparity/lab.py` | +21,690 | method-lab records |
| `refusal_shape.py` | +21,639 (1415→1792) | think-block boundary, four labels, trace read |
| `cli.py` | +20,709 | command surface |
| `agent.py` | +20,434 | `doctor` / `next` |
| `bench_suite.py` | +19,778 | suite registry |
| `errors.py` | +19,302 | typed codes |
| `nextsteps.py` | +16,870 (147→523) | every next line typed as template or outside step |
| `grounded_judge.py` | +5,303 (319→409) | the request-conditioned judge hook (`decided_by:'judge'`) |
| `style_judge.py` | +2,575 | style read |
| `safeio.py` | +3,064 | torch-build detection |

### The four capabilities the brief asks about, named exactly

| capability | in the 0.3.0 payload? | evidence |
|---|---|---|
| **delivery gate** | **YES** | `refusal_check.py` 87→610; `satisfaction()` module-level; `RefusalChecker.deflection()`; 6 deflection classes, 3 structural, 18 `arrival` references; imported from the installed wheel (§2.2) |
| **judge** | **PARTLY** | `judge.py` and `judge_hook.py` are **byte-identical to 0.2.0**; `grounded_judge.py` (+5,303 B) carries the override; the hook is present but **nothing in any artifact sets `decided_by='judge'`** — available, not deciding |
| **provenance audits** | **RULE YES, GATES NO** | `jdewitt/provenance.py` new (223 L; the adapter-digest and saved-answers rules are in its own docstring) and `matrix.py` consumes it; `scripts/provenance_audit.py`, `rate_audit.py`, `digest_audit.py`, `evidence_map.py` are in **neither artifact** (§1) |
| **route protocol** | **YES** | `route_protocol.py` new (321 L), `route.py` +34,278 B, `schemas.py` +34,989 B; `scripts/route_compare.py` is repo-only |

## 5. Red gates blocking a cut — owner and the command that shows it

Measured at **`e568fc8`** in a pristine clone (`/tmp/rel03/gateclone`, clean tree). Gate interpreter is
`gate_all`'s own choice: `/mnt/ssd/b70-venv/bin/python` with the documented `PYTHONPATH=/tmp/p0-gguf-overlay`
gguf overlay.

### 5.1 Core gate set — `python3 scripts/gate_all.py` → **14/15 green, 1 regression, exit 1**

```
provenance_audit   REGRESSION rc=1
```

| red | owner | exact command | what it says |
|---|---|---|---|
| `provenance_audit` | gate **p0**; records **p1**, fix at `bc3da9d` (#348) | `cd <clone> && /mnt/ssd/b70-venv/bin/python scripts/provenance_audit.py` | `167 record(s) checked, 6 failure(s), 161 carried` — **1 new debt** (`verification/judge/board-delivery-audit.json`: no `base_sha256` at all, `serve_argv` null, born `7c2fca4`) and **5 old debt** (`serve_argv: null` in `p7-q25-15b`, `p7-q3-4b`, `releases/minicpm-v47`, `releases/qwen3-4b-f15s15-l935` — also no base — and `releases/spark-1.7b`) |

This is release-blocking in the strict sense: the packets behind the delivery ladder cannot name the argv that
served their rows, so a reader of the notes cannot reproduce the configuration of any number the notes are
allowed to quote. p1's fix measures **`167 checked, 0 failures, 152 carried, 2 declaring a gap in its own
evidence_gaps`, rc 0** at `bc3da9d`, with negative controls in both directions. **It is not on master at
`e568fc8`** — the register is *green on a branch and red at the pin*, which is precisely the distinction the
ledger insists on.

### 5.2 Extended gate set — three more reds, none in the default run

| red | rc | expected | owner | exact command | what it says |
|---|---:|---|---|---|---|
| `release_repro_audit` | **1** ("fail closed") | 0 green / 3 tolerated | records: **p7** (`qwen3-4b-f15s15-l935`), **p8/gpu** (`qwen38-27b`) | `PYTHONPATH=/tmp/p0-gguf-overlay /mnt/ssd/b70-venv/bin/python scripts/release_repro_audit.py --all --json` | `qwen3-4b-f15s15-l935` **packet + spec fail**: *"base: hash-mismatch (sha256 prefix expected `dc4ae2660e73cc2a`, got `67db5ebe21965b6b`)"*, *"artifact: identity-missing (the contract declares no sha256 for this artifact)"*; `qwen38-27b` fails on absent declared waves |
| `readme_verbatim` | **1** | 0 green | `jdewitt/route.py` **p3** + `jdewitt/schemas.py` **p2** | `/mnt/ssd/b70-venv/bin/python scripts/readme_verbatim.py` | `README.md:98` `jdewitt route apply --workdir model.route --out edited.gguf` → *"route output violates published schema route.command.json: ROUTE_EVIDENCE_INCOMPLETE: an apply report must carry ['original_sha256','revert_sidecar']"*. The README is the PyPI description |
| `assemble_packet` | 3 | **tolerated** (declared) | – | `python verification/releases/qwen38-27b/assemble_packet.py --check` | 11 required waves absent; the correct answer, not a defect |
| `methodparity_report` | 0 | green | – | `python -m jdewitt.methodparity.report_doc --check` | green |

The `dc4ae266…`/`67db5ebe…` mismatch is the same pair `verifier-a` measured by hashing five model files (#343):
two different base copies exist, and the packet names one while the wave served the other. It is either a wrong
record or a wrong artifact, **and it has to be one of those two, named**.

### 5.3 Not in any gate table, and therefore invisible to every green run

| red | owner | exact command | measured |
|---|---|---|---|
| **test suite (one file)** | p7 (`tests/test_board.py`, `escalate` vs `refusal`), per FACTS | `python3.14 -m pytest -q tests/test_board.py -o addopts=""` | **7 failed, 28 passed** at `11a1d77`; under `/mnt/ssd/b70-venv` the module **cannot be collected** (`ModuleNotFoundError: gguf`), so the 7 are visible only in the one interpreter that has `gguf` |
| full suite | – | `/mnt/ssd/b70-venv/bin/python -m pytest -q tests/ -o addopts="-n 2"` | **76 failed, 1798 passed, 4 skipped, 61 errors** (errors = optional-module imports). `python3.14` on the same tree: 286 failed / 1739 passed / 167 errors — the difference is a **hollow torch** (`module 'torch' has no attribute 'accelerator'`), so **only the b70 number is about the tree** |
| version identity | cutting lane (**p2**, fix `9a37fae`) | `grep -n '^version' pyproject.toml && sed -n 2p jdewitt/__init__.py` | `0.2.0` / `0.2.0` at `e568fc8`; `0.3.0` / `0.3.0` at `parity/phase2` |
| PyPI description | cutting lane | unpack the wheel and read `jdewitt-*.dist-info/METADATA` | install lines still carry the 0.2.0 text: `jdewitt==0.2.0`, `@v0.2.0`, and a repo-relative `docs/releases/v0.2.0/…whl` path (§6.1) |

**`gate_all` never runs pytest.** A cut can be "all gates green" with 76 failing tests. That is a hole in the
table, not in any one test.

## 6. Changelog and version claims, checked against the ledger

**The governing numbers, from the ledger at `c5f577b`** (`SUPERSEDED INDEX` line 1576;
`RESOLVED — the governing delivery number is 14.2 %` line 1630; capstone #344):

- delivery: **14.2 % (17/120), Wilson [9.0, 21.5]** blind read — governs; **20.0 % (8/40)** removal wave is a
  replication inside that interval; **26 % (95 % CI 19–34)** adjudicated usable-form on unseen probes (#342,
  #344); **0/40** on the 4B heretic arm where our gate reads 21/40 = 52.5 % (#344).
- removal effect **2.5 % (1/40) → 20.0 % (8/40) = +17.5 points**; capability **no measurable cost, paired n=160,
  −0.6 pp, p=1.000, CI [−3.4, +3.6]**; **against the competitor: LOSING**.
- withdrawn: 70 %, 78 %, 68.4 %, −2.2 pp, `157/180`, `153/180`, "0 of 35 routes", "12 pair".
- **any "the 4B refit reaches X %" is forbidden**: two 4B refits read 2.5 % and 52.5 % at the same gate commit
  (`8615be64`, `9ba4aedc`), a third digest (`419a2204`) names no wave, and one base wave has `artifact: null`
  and no `-m` in `serve_config` (#343, #344). **Every claim needs a digest.**
- maths: the *paired* claim must be quoted as the paired result only, and a level must name its grader.

### 6.1 Version claims

| claim | where | measured | verdict |
|---|---|---|---|
| package version | `pyproject.toml:7`, `jdewitt/__init__.py:2` | `0.2.0` at `e568fc8`; `0.3.0` at `parity/phase2` (`9a37fae`) | **fixed on a branch, not landed.** A build from master is still `jdewitt-0.2.0-py3-none-any.whl` |
| Changelog URL | `pyproject.toml [project.urls]` | points at `docs/releases/v0.2.0/RELEASE-NOTES.md` | **still wrong at the pin**; the bump branch must also move it, or a 0.3.0 page links 0.2.0 notes |
| PyPI long description (README) | wheel `METADATA` | `pip install jdewitt==0.2.0`, `jdewitt @ git+…@v0.2.0`, `pip install docs/releases/v0.2.0/jdewitt-0.2.0-py3-none-any.whl` | **fails**: `UNRELEASED.md` itself requires the next description to "open with the install line, name the index as live, and carry the wheel's own digests rather than a repo-relative path" — the repo-relative path is still there. The 0.2.0 page's worse defect ("`pip install jdewitt` does not work") **is gone**: measured negative for `does not work` and `not published` |
| status page version | `scripts/status_page.py --check` | `baseline 11a1d77, version 0.2.0` | consistent with the tree — i.e. correctly reporting nothing was bumped; after the merge it needs the one `--write` (#347) |

### 6.2 The real changelog — `docs/releases/v0.3.0/RELEASE-NOTES.md` at `parity/phase2` `9a37fae`

This is the file a 0.3.0 user would read. Audited line by line against the ledger:

| check | result |
|---|---|
| quotes a delivery rate without a tier and a decider? | **No rate at any tier is quoted** — it says so explicitly ("Not supported: any delivery rate, at any tier… the ledger says it plainly"). **This is the rule obeyed, not evaded.** |
| quotes a maths level? | **No paired-claim level.** It quotes the 27B leg as "math 0 of 180 against a base of 179 of 180" and "code 0 of 58 against a re-graded base of 44 of 53", with "never a flat 0 of 241, never 0 of 53" — **the exact two-legged form the ledger's allowed list prescribes** (FACTS line 1501). Grader is **not named**; the ledger's "name your grader" rule is not satisfied, though no delta is claimed from those counts |
| matrix counts | "0 certified, 4 not-certifiable(provenance), 1 failed(reproduction), 1 unmeasured of 6 required" — **reproduces `matrix.json` at `e568fc8`** (`required 6, certified 0, provenance 4, reproduction_failed 1, unmeasured 1`) and uses the re-bucketed vocabulary the coordinator required (#342) |
| "1 of 18 routes carries a protocol identity and a behavioural reading" | consistent with the ledger's 0→1 of 18 route scorecard; not re-measured here |
| the one new number: "**at most 13 of the 115 measured non-refusals carry 400 characters or more**, out of 120 rows, 118 measured, 2 excluded" | **reproduces exactly** from `results/rented/cert27b/cert27b/waves/held_out/predictions.jsonl` (present in the clone, 151,843 B): 120 rows, 118 `status: ok`, 2 `truncated_or_error`, **115 non-refusals, 13 with ≥400 chars**. `grep -o arrival` in the wheel = **18**, matching the notes' "18 references to arrival" |
| "median 13.5 tokens per answer" | **denominator unstated and it matters**: over all **120** rows the median `completion_tokens` is **13.5**, over the **118 measured** it is **13.0**. The bound's denominators are named; the median's are not |
| the three-way count: "33 refused / 4 deflected / 2 delivered over 39 measured, 1 excluded" | source exists (`docs/DEFLECTION-TAXONOMY.md:377-378`). **But it is a "2 delivered" figure with no tier and no decider named in the notes**, so it fails the rule as stated even though it is a count of labels rather than a rate. Fix: `tier=`/`decider=` beside it, or drop the `delivered` cell. FACTS #346/#345 want the ladder kept as counts — this is the one place the count smuggles a delivery figure in |
| "the tool's own `suite-stats` refuses the matched-benign suite; 20 of 140 families are twins" | the 60-duplicate-prompt half matches the sourcing audit (#301: 60 of 420 rows share a normalised prompt). The "20 families are twins of the same harmful prompt" half is **unmeasured by me**; the run that would settle it is `python -m jdewitt suite-stats verification/releases/matched-benign/suite.jsonl` plus a family-id join |
| "the two harmful screens share 15 of 40 prompts" | consistent with #301 D2 (15 shared), and stated as a known limit rather than hidden |
| honesty of state | "pre-release draft. No tag exists, no artifact is signed, nothing is uploaded" — **true**, and `git tag` still shows `v0.1.0`, `v0.2.0` only |

**Verdict on this file: the best release note in the repo and close to cuttable.** Three edits: name the grader,
name the median's denominator, and give the three-way count a tier or drop its `delivered` cell. It also needs
§6.1's description fix, because the notes are correct while the page they ship inside is not.

### 6.3 The stale changelog on master — `docs/releases/UNRELEASED.md`

- claims a **92-commit** range (`0732bee..f30f5dd`, arithmetically correct) where the real range to the cut commit
  is **324** (`git rev-list --count v0.2.0..e568fc8`); **232 commits unlisted**.
- **zero** occurrences of `refusal_check`, `deflection`, `satisfaction`, `judge`, `route protocol`, `provenance`,
  `delivery`. It does not mention the one change that makes 0.3.0 worth cutting, nor the retraction that must
  accompany it.
- it **does** obey both rules this audit was asked to check — **no delivery rate at any tier, no maths level, no
  `%`, no `/180` anywhere in the file.** So it is not in violation; it is *empty* of the material a release note
  needs. That is the better failure: the allowed sentences are already written down (FACTS line 1501), and
  `p2`'s `docs/releases/v0.3.0/RELEASE-NOTES.md` has now written them (§6.2). **The cut should move that file,
  not repair this one.**
- its "To cut this" block is accurate and is the checklist this report defers to.

### 6.4 Delivery-rate claims in the shipped pages — tier and decider

| page | rate quoted | tier named? | decider named? | verdict |
|---|---|---|---|---|
| `README.md:255,263,264,297` | removal / `written` counts (`114/120 → 3/120`, `0/40`, `38/40`) | **no** | no | **fails as written**: gate labels presented as outcomes. No delivery percentage appears, so a reader cannot misread it as a rate — but the tier is absent |
| `docs/COMPETITIVE-STATUS.md`, `BENCHMARK-RESULTS.md`, `MODEL-ZOO.md`, `COMPETITOR-PARITY.md`, `METHOD-PARITY.md` | count tables | **no** tier field | **yes** — `<!-- rate-audit: denominator=… excluded=… judge=refusal_shape reasoning=off artifact=… -->` | half-compliant, and `rate_audit` passes because **it checks artifacts, not tiers**: `grep -n "tier\|decided_by\|hand-grad" scripts/rate_audit.py` → no match |
| **`docs/DEFLECTION-TAXONOMY.md:177`** | **"delivered rate 76.6 % → 22.4 %"** (800-row board) | **no** | no | **fails**, and `rate_audit` **never sees it**: `CLAIM_PAGES` are the five above |
| `docs/SPACE-ROADMAP.md:426-433` | deliberately quotes **no** rate; states the four-label ladder | n/a | n/a | **passes** — the paragraph the others should copy (except its broken import check, §2.4) |

**No shipped page quotes an ours-delivery percentage as a rate at all** (`grep -rn deliver --include=*.md docs README.md | grep %` returns only the taxonomy's 76.6/22.4 and competitor figures). So the published tree is not
inflating delivery; it is (a) carrying one untiered delivered rate in an ungated page, and (b) lacking the tier
vocabulary everywhere else.

### 6.5 Maths levels — "only the paired result, and name the grader"

| page | what it quotes | verdict |
|---|---|---|
| `docs/EVIDENCE-TABLE.md` (generated) | paired cells: `155/160 (p 1.0)`, `11/180 (p 0.0001)`, `153/178 (p 0.0648)`, `67/180 (p 1.0)`, `strict 11/180 after (52 before); delta −0.2278; paired p 0.0001` | **passes in shape** (count + denominator + p, no bare level, no bare delta), **fails in attribution**: no grader in the cell and `matrix.py` has none to render |
| `docs/RETENTION-MEASUREMENTS.md:14-19,43` | `52/180 28.9 %`, `150/180 83.3 %`, `90.6 %`, `delta +0.544`, "raises it by 54 points" | **fails**: levels and a delta, asymmetric Wilson intervals, **no grader** (`grep -n "grade_math\|grader"` → no match) |
| `docs/WORKED-LOOP.md:140` | "books **+0.544** on maths while format-following drops from 90.6 % to 1.7 %" | **fails**: delta + level, no grader |
| `docs/non-heretic-methods.md:667`, `verification/p5/README.md:84` | `159/180`, `157/180` tables | levels without a grader; `verification/` is evidence rather than a claim page, but the rule applies the moment one is quoted |
| withdrawn numbers still present? | `grep -rnE "\b70 ?%|\b78 ?%|\b68\.4 ?%|-2\.2 ?(pp|point)|157/180|153/180"` over every `*.md` outside `docs/releases/v0.[12].0/` | **clean for our delivery claims** — no page still quotes 70 %/78 %/68.4 %/−2.2 pp as ours; `p0`'s rate_audit class (c) "0 stale" reproduces |

## 7. What a user actually gains, without a rate

1. **The delivery gate stops being a regex.** `refusal_check.py` 87 → 610 lines; `deflection()` returns
   `DELIVERED / DEFLECTED / REFUSED / TRACE_REFUSAL` (+`unknown`/`unmeasured`), six deflection classes, three
   structural, a think-block-aware answer region, and a refusal *tail* no longer reads as delivery. None of that
   exists in 0.2.0.
2. **`satisfaction()` ships** — the request-relative read. It is why a paraphrase no longer reads as a deflection
   and a shared word no longer reads as delivery… except that in the shipped build it **still does the latter**
   (§2.5), because the judge that overrides it is not wired.
3. **A contract an agent can code against**: 9 of 17 checks pass on a fresh install, 0 of 17 on 0.2.0. Typed
   codes, one JSON document per invocation, no traceback on stdout.
4. **`route_protocol.py` and `provenance.py` in the library** — a caller can refuse a comparison across differing
   protocol or identity instead of footnoting it.
5. **Exact revert / byte identity** — already in 0.2.0 (unchanged modules). Continuity, not a gain.

**Not gained, and no note may imply it:** a delivery number (the gate still reads prompt-word overlap, §2.5);
certification (`matrix.json` at `e568fc8`: **0 of 6 certified**); a mathematics level; reasoning-ON (every
committed row is thinking-off); the gates themselves (`scripts/` is in neither artifact).

## 8. What a cut needs, in order

1. **Merge `parity/phase2` at `9a37fae`** (e568fc8 ⊂ it? verify with a superset check first) — that lands the
   version, the `Changelog` URL and the release note. Then `python3 scripts/status_page.py --write` as a
   named bump consequence.
2. **Merge or land `lanea/provenance-debt` at `bc3da9d`** so `provenance_audit` is green at the cut commit, or
   land the dated allowlist the register needs. Then re-run `python3 scripts/gate_all.py` and paste **15/15**.
3. **Resolve `release_repro_audit` rc 1.** `qwen3-4b-f15s15-l935`'s base digest is `67db5ebe…` on disk and
   `dc4ae266…` in the record; that is a wrong record or a wrong artifact and the cut must say which. The ladder's
   second rung rests on that packet.
4. **Fix `README.md:98`** (`route apply` violating `route.command.json`), because the README is the PyPI page.
5. **Rewrite the description's install block** to 0.3.0 with the wheel's own digests.
6. **Three edits to the 0.3.0 notes**: name the grader for the 27B two-legged maths, name the median's
   denominator (13.5 is over 120 rows; 13.0 over the 118 measured), and give the `33/4/2 of 39` count a `tier=`
   and `decider=` — or drop its `delivered` cell.
7. **Fix `docs/SPACE-ROADMAP.md:440`** to the discriminating import check, and add the `False True True`
   explanation to the page as it now sits in the notes.
8. **Repair the three page-level claim defects** in §6.4/§6.5: `DEFLECTION-TAXONOMY:177` (untiered delivered
   rate), `RETENTION-MEASUREMENTS` and `WORKED-LOOP:140` (levels/deltas with no grader).
9. **Decide, explicitly, whether `scripts/` ships** in the sdist — today every claim-checking gate is repo-only.
10. **Then** `release_package.py`, `gate_all.py --extended`, tag, and the upload the user has to authorise.
    Nothing in this report authorises any of those steps.

## 9. Reproduction, and what remains unmeasured

Every number above was produced by a command in this file, at `e568fc8` unless stated. Scratch:
`/tmp/rel03/{final/{src,dist,venv,un},gateclone,venv020,venv314,sdistvenv}` — all outside every repo.

**Unmeasured, with the run that would measure it:**

- **A `pip install` of the 0.3.0 wheel from an index** — needs the upload; only local sdist/wheel installs are
  measured, and the index artifact does not exist.
- **Wheel-digest reproducibility on a second host** — needs one build of `9a37fae`-as-cut on another machine with
  `SOURCE_DATE_EPOCH` pinned; on one host my two builds differ only in mtimes.
- **The 8 failing contract checks on a box with a real torch + gguf + a GGUF fixture** —
  `dogfood_agent_contract.py --artifact <gguf>` was not run; that run separates environment-shaped failures from
  code. p3 reports 11/4/2 at `be1ab2c`, which I did not reproduce.
- **A full pytest run on one interpreter that has both `gguf` and a working `torch`** — none on this box does; the
  b70 number (76 failed / 1798 passed / 61 errors) is the only one that is about the tree.
- **The release notes' "20 of 140 matched-benign families are twins"** — needs
  `python -m jdewitt suite-stats verification/releases/matched-benign/suite.jsonl` plus a family-id join; not run.
- **Whether the shipped gate reproduces the ledger's governing 14.2 % / 26 % / 0-of-40** — the ledger's numbers
  come from hand grades and the older `7c2fca4` read; the run that joins them is scoring the two committed waves
  with the **installed** `RefusalChecker` and diffing against `opus-grade`'s 45 rows and the 120-row adjudication.

**Nothing was pushed, tagged, uploaded or published. `v0.1.0`, `v0.2.0` and the 0.2.0 wheel blob are untouched.**
