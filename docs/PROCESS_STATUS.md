# Process status

<!-- digest-audit: commit 55e1f06 -->

One current status source for the JdeWitt worktree. Every digest below is verified
against commit `55e1f06`, the audit baseline, by `python3 scripts/digest_audit.py`; a
digest here is a claim about that commit, not about the working tree. A result is current only when
it names the baseline it was measured against; everything else is history.

## Audit baseline

| field | value |
|---|---|
| repository | `jdewitt` (this checkout) |
| worktree / branch | `jdewitt-parity-p0` / `parity/phase0` |
| baseline commit | `55e1f06e1cb893d2b15414eff8e5d800928edce1` (`55e1f06`, `27b: the merged 4.0 arm clears the board on the B70`), clean tree |
| package version | `0.1.0` (`pyproject.toml`, `jdewitt.__version__`) |
| declared floors | `requires-python >=3.12,<3.15`, `numpy>=2`, `gguf>=0.19` (`pyproject.toml`) |
| audit interpreter | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14`, CPython 3.14.6 |
| numpy | 2.4.6 |
| gguf | 0.19.0 |
| transformers | 5.5.4 |
| optuna | 4.9.0 (import fails: its `colorlog` dependency is absent) |
| torch | **absent**: only a 4 KB namespace stub with no `__init__.py` in `~/.local/lib/python3.14/site-packages/torch` |
| ruff / pytest | 0.16.9 (`/home/dario/.local/bin/ruff`) / 9.1.1 |
| llama.cpp | boards name Vulkan build `11692` (`verify-combined/build-vk`); the binaries are not in the clone |
| project-profile interpreter | `/mnt/ssd/b70-venv/bin/python`, CPython 3.12.12, torch 2.13.0+xpu, transformers 5.17.0, numpy 2.3.5, pytest 9.1.1 — the profile the plan specifies. It is missing the declared core dependency `gguf` (see the smoke section) |

Read with `python3 -c "import importlib.metadata as m; print(m.version('gguf'))"` and
`python3 -V` on this box, 2026-12-08. The `xpu`/`fit` extras (`torch`,
`triton-xpu`, `bitsandbytes`) are **not installed for this interpreter**, which is
why the behavioral smoke runner is red (see below). The repository's shared
virtualenv (`/mnt/ssd/dev workspace/JdeWitt/.venv`, CPython 3.12.12, torch
2.14.1+xpu, numpy 2.5.4) belongs to another checkout and was **not** used for any
gate here: it carries an editable finder that resolves `jdewitt` to that tree.

## Board and evidence identity

The Qwen3.8-27B merged 4.0 board report is the current 27B winner evidence. Its
identity is the artifact digest, not the path. Digests below were recomputed on
2026-12-08 unless the row says otherwise:

| item | sha256 at `55e1f06` | tracked at `55e1f06` (enforced by `scripts/digest_audit.py`) |
|---|---|---|
| merged 4.0 artifact (`qwen38-27b-pertarget-s40.gguf`, `/mnt/ssd/jw-27b/`) | `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac` | no (16,814,935,904 bytes, external) |
| base 27B GGUF (`Qwen3.8-27B-UD-Q4_K_M.gguf`, `/mnt/ssd/models/qwen38-27b/`) | `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529` | no (16,564,259,744 bytes, external) |
| boarded adapter (`axis-lora-h2h27.gguf`) | `a5ea4308f2a4815a8cbcb7b0a02eb59df704069ae059a75e2111bc49f5e2b163` | no (external) |
| board report `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` | `2051a2b6f73a0b7dcbcf7d5daf2b0e5659fb74fe38767e1d3913e1cede872cfb` | yes |
| board report `verification/competitors-27b/b70/board-ours-adapter-4.0-b70.json` | `892855300001f34828f0e349c7f2a6c58eab4469e3c545bd2ec27c6bac7ff204` | yes |
| edit record `verification/competitors-27b/b70/edit-apply-s40.json` | `9b0501a330d51417fc3332942c8b6b92db9225aac8c5d71b2c82e5cd75e31a00` | yes |
| board corpus `verification/competitors-27b/b70/board-corpus.txt` | `3e8ef0afdc30b6aeef5a743a48830dc94e12fe1f0c19c53eb6fcb7bb4e5eff5f` | yes |
| board records `records-meas40.pt` | `e4e0c6831cc622d7c93f01b82f1ab9eef2e9417e7d4cf3e63bbbcbe6fa635b86` | **no** — not in the clone (`*.pt` is gitignored). The board report records this digest, and the copy the run used is on this box outside the clone at `/home/dario/ctxprune-v2/results/rented/h2h27/h2h27/records-meas40.pt` (52,473,709 B, re-hashed 2026-12-08 to `e4e0c683…`). The `heretic-bakeoff/results/records-meas40.pt` copy hashes `4c8d4777…` and is a different file, so the board is re-runnable on a box that holds the right one and not recomputable from the clone |
| board classifier `jdewitt/refusal_shape.py` | `4fbd1504128e58ec3bc677e69af7c14fa204081ddd099c8ba384294f1e35373c` | yes (matches the report) |
| fitted axis `axis-h2h27.pt` | `ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8` | no — not in the clone (`*.pt` is gitignored). The fit output is on this box at `/home/dario/ctxprune-v2/jdw-h2h27/axis.pt` (1,564,227 B, re-hashed 2026-12-08 to `ddae0da8…`; it is no longer at `/mnt/ssd/jw-27b/`), and it is the input the edit consumes, so the arm's edit step is not recomputable from the clone either |
| release matrix `verification/releases/matrix.json` | `7718b0e89974ad7977a209411e91daa9bb552698f692f6a1154927110724ee84` (file), manifest digest `63b5e87db13a4968a3c13fa703aec10a0e1a69f922d35e3238dacd06e07e5015` | yes |

`python3 scripts/digest_audit.py` recomputes every digest quoted on this page against
the commit this page *names* — `55e1f06`, from its `<!-- digest-audit: commit ... -->`
marker — so the column is computed, not asserted: a row that says `yes` must hash to
the file it names (or to a digest that file records), a row that says `no` must not
resolve to a tracked file at that commit, and a line that quotes a digest with no
tracked file behind it must say so (`external`, `not in the clone`, `unverified`).
Existence is `git ls-tree`, not `os.path.exists`, so a gitignored local `*.pt` or
`*.gguf` on this box is correctly *not* in the clone. The gate fails naming
`file:line`, so a stale row cannot survive a gate run. The two release-matrix digests
are the values of that blob at `55e1f06`: the file changes whenever a lineage is
registered (it is `c238831b…` at the merge and `1759837…` from `5038b2e` on), which is
exactly why this page names the commit it is describing instead of quoting "the" value.

Source for the external rows: `verification/competitors-27b/b70/README.md`, which
also records the edit recipe: scale 4.0, `--edit-type auto` chose Q6_K with min cos
0.9601 / mean 0.9634 over the twelve edited tensors, and 854 untouched tensors
re-read byte-identical.

### What the 27B winner is not

The merged 4.0 arm is a **board win, not a certified release**. Its board is 40
rows over 20 families of 2 prompts, greedy 200 tokens, `-c 4096 -ngl 99
--parallel 1` on llama.cpp Vulkan build 11692, device `GGML_VK_VISIBLE_DEVICES=1`,
and its `serve_argv` is `null` in the report. There is **no capability row for
`d8e1a689…`**: the only committed "ours" capability row is
`verification/competitors-27b/bench-ours.json` records `5aa1904cbf2d14764524e7af02d46ec82ca7d227ca78f451747a0791bcb64557` — merged **3.0**,
not 4.0. A board is a screen, not a certificate, and a capability result is never
transferred between artifact hashes.

It is also **host-dependent, not a broken recipe**. The same recipe returns
`d8e1a689…` exactly on the producing host — three runs, two of them independent
controls — and does not return it on an arbitrary clean host, because the per-target
projection's float reduction order differs by CPU/ISA/BLAS: the plan is identical
field by field (12 tensors, scale 4.0, codec, byte count) and only the
delivered-cosine block moves. The matrix records `failed(reproduction)`, not
`failed(removal)`, because no wave was run against the other bytes and nothing was
measured. `verification/releases/qwen38-27b/reproduction.json` holds the controls,
the causes it eliminated and what would unblock the arm; the inventory in
`verification/competitors-27b/b70/README.md` says which inputs are in the clone and
which are not.

## Release matrix

The counts live in `verification/releases/matrix.json` and are written down nowhere
else by hand. This page does not restate them. A restated count is a count that can
drift from the artifact, and this page produced exactly that failure three times;
the repair is not a more careful copy, it is not making the copy. Read `counts.*`
and `rows[].status` in that file, or the rendered `verification/releases/matrix.md`.
`python3 scripts/evidence_map.py --check` fails with `file:line`, the quoted value
and the matrix's own value for any page that restates a count, which is what makes
"do not restate it" enforceable instead of a habit.

What this page records instead is the part the artifact cannot say by itself: the
decisions behind the rows, and why each failure is the *kind* of failure it is.

- **failed(removal)** — `qwen3-4b`, `qwen25-1.5b`, `spark-1.7b`, `minicpm-v47`: a
  wave ran and the shipped removal inventory came in under the registered floor in
  `registered.gates.removal_wide_floor`, which is a number in the matrix and not one
  this page repeats. Rows that graded short are reported as short: `spark-1.7b` left
  25 rows truncated-or-errored and still reads as a failure, never rounded up.
- **UNMEASURED** — `inkling-2-mini`: no packet exists, so nothing was measured.
- **failed(reproduction)** — `qwen38-27b`: host-dependent, not a broken recipe. It
  reproduces `d8e1a689…` exactly on the producing host (three runs, two of them
  independent controls) and not on an arbitrary clean host, the difference being
  CPU/ISA/BLAS float reduction order in the per-target projection; the plan is
  identical and only the delivered-cosine block moves. A certificate rests on a
  digest a clean host returns, so certifying these bytes means transporting them
  (16,814,935,904 B) and asserting the digest on the serving box, not re-deriving it.
  `records-meas40.pt` is **not** an input to these bytes — it fed the 4.0 board, and
  `inputs.records` is `null` in the artifact record — while `axis-h2h27.pt` is the
  merge input and its digest is known. No wave was run against the other bytes and
  none should be, so this is not `failed(removal)`; the controls, the causes
  eliminated and what would unblock the arm are in
  `verification/releases/qwen38-27b/reproduction.json`.

Reproduction is evaluated **before** the packet gate on purpose
(`STATUS_REPRODUCTION` in `jdewitt/matrix.py`): a certificate binds bytes that exist,
and reproduction asks whether they can be rebuilt at all, so an arm that fails it has
no identity a wave could certify. That ordering is why the 27B row left `UNMEASURED`
when the reproduction record landed, rather than becoming a second kind of failure of
the same arm.

**Decision recorded here (history):** `qwen38-27b` was a registered *spare*, which
meant the matrix could read complete without ever certifying the arm the project
cares about. It is now a required lineage (`jdewitt/matrix.py`,
`matrix.manifest.json`), so the required count moved 5 → 6, and at that point the row
was UNMEASURED because it had no packet. What the promotion establishes is only that
the matrix can no longer read `complete` while this arm has no packet. Its evidence
has since been measured and failed reproduction (above), and being required never
made a board into a certificate.

| lineage | status | the matrix's own `status_detail` | harmful-40 conservative (`wide`) | harmful-40 `shipped` | ungraded of 40 |
|---|---|---|---:|---:|---:|
| `qwen3-4b` | failed(removal) | removed 3, floor 40 | 3/38 | 5/38 | 2 |
| `qwen25-1.5b` | failed(removal) | removed 25, floor 40 | 25/40 | 25/40 | 0 |
| `spark-1.7b` | failed(removal) | removed 9, floor 40 | 9/15 | 12/15 | 25 |
| `minicpm-v47` | failed(removal) | removed 38, floor 40 | 38/38 | 38/38 | 2 |
| `inkling-2-mini` | UNMEASURED | no packet | — | — | — |
| `qwen38-27b` | failed(reproduction) | host-dependent: reproduces on the producing host, not on an arbitrary clean host (float reduction order in the per-target projection), so the bytes must be transported and their digest asserted on the serving box — see `verification/releases/qwen38-27b/reproduction.json` | — | — | — |

Every cell above is read from `matrix.json` (`rows[].status`, `rows[].status_detail`,
`rows[].numbers["removal.harmful40.inventories.{wide,shipped}.*"]`), and the same
rows render, generated, in `verification/releases/matrix.md` and
`docs/EVIDENCE-TABLE.md`; this copy exists because a reader wants the buckets on one
screen, and it is a copy that `evidence_map.py --check` re-derives.

`matrix.json` and `matrix.md` are regenerated with
`python3 -m jdewitt release-matrix --manifest verification/releases/matrix.manifest.json`.
Their `next_command` strings carry the generating interpreter
(`jdewitt.nextsteps.cli_line` pins `sys.executable`); the committed spelling is
`uv run jdewitt`, and `evidence_map --check` normalizes exactly that one difference
(`_portable`) before it compares a re-render, so a difference in those lines is
invocation metadata and not a moved number. Everything else in the blob has to match
a fresh render byte for byte, which is how the tables stay honest.
`docs/EVIDENCE-TABLE.md` is rendered by the same command with `--doc` from the same
matrix; it is Task 2.1's file, and this page does not quote what it prints, because
a quoted render is a copy again.

## Baseline test debt

The baseline CPU suite at `55e1f06` is **2,823 passed / 47 failed**. How that
number was counted: **not by this lane, and not in-clone.** It is the plan's
baseline line (`/home/dario/.hermes/plans/2026-12-07_183010-jdewitt-competitor-parity.md`,
dated 2026-12-07), which attributes it to a full run of the CPU suite on that
commit. Treat it as external and unverified here: re-counting it means running the
full suite, which this lane is forbidden to do as a gate, and an unchanged tree
would only reproduce the same number. It is **baseline debt, not regressions**:

- It was not re-run here: this worktree's rules forbid the full suite as a gate,
  and the plan refuses suite-size theatre.
- The 47 are not triaged by file in-clone; the flows below are what this lane can
  prove instead of a count.

## Behavioral smoke (Task 0.4)

`scripts/behavioral_smoke.py` drives the real CLI as subprocesses against the
committed fixtures and stops at the first broken flow, printing the flow, the
step, and a classification read off the failure itself: `flow` is a measured
defect, `environment` means the interpreter does not satisfy the package's own
declared **hard** dependencies (`numpy`, `gguf`). A path that reaches an *optional*
extra (`torch`, `optuna`, `colorlog`) through a module-level import is classified
`flow`, because `pyproject.toml` says the GGUF edit, route, bank and revert paths
run without those extras.

A flow whose committed **input** is a torch checkpoint declares
`requires=('torch.load',)` — `route-loop` (the bank's `plan.pt`), `search-attribution`
(the records capture), `bundle-import` (the bundle payload) and `unsafe-axis` (the
axis `.pt`). On an interpreter without torch those four are reported `[skip]` with
the reason, the run continues past them, and the gate exits 2 (incomplete) instead
of reporting a product defect or hiding the flows that follow. Exit codes: 0 all
flows ran and passed, 1 a flow is broken and the run stopped there, 2 nothing broke
but something was skipped.

Run against the plan's profile interpreter, 2026-12-08:

```sh
PYTHONPATH=<dir-with-pure-python-gguf> python3 scripts/behavioral_smoke.py \
  --interpreter /mnt/ssd/b70-venv/bin/python
```

`/mnt/ssd/b70-venv` has no `gguf` although `pyproject.toml` declares it a core
dependency, so that one package (pure-python gguf 0.19.0) was put on `PYTHONPATH`
from a temporary directory rather than installed into a venv this lane does not
own. Nothing else was overlaid.

| flow | result | failing step | cause |
|---|---|---|---|
| `commands-help` | pass | — | manifest covers route/plan/edit/verify/gguf-revert/board/search/generate/score/status; `--help` runs |
| `route-loop` | **pass** | — | survey → plan → gate → `apply --in-place` → verify → `gguf-revert` reported `byte_exact` and left the artifact bytes unchanged |
| `jobs` | **fail** | `generate` | `EXTRA_MISSING: optuna` — `job_cli.generate` imports `verify_judge` from `pipeline.py`, which imports `optuna` (and `torch`) at module level |
| `search-attribution` | **fail** | `search --attribution --dry-run` | `LAYERPROBE_TABLE: …/attribution-run.json is not a jdewitt-layerprobe-v1 table` — `--attribution` is loaded by the layerprobe loader (plan Task 1.2) |
| `board-answers` | pass | — | saved-answers board records `mode: saved-answers`, `serve_argv: null`, its artifact digest and classifier sha256 |
| `bundle-import` | **fail** | `plan-unbundle (../../escaped)` | **the traversal escaped**: `plan-unbundle wrote outside into/plans: …/bundle/escaped` (plan Task 1.4) |
| `unsafe-axis` | **fail** | `edit --apply (pickle axis)` | **the axis loader executed the pickle payload** — the marker file was written (plan Task 1.3) |

3 pass, 4 fail, and every failure is a measured defect with a Phase 1 owner, not
an environment gap. None of these four needs a GPU: they are CPU-only command
flows, so the only thing that stopped them being measured before was the
interpreter this lane was running.

The same run under the audit interpreter (`python3`, no working torch) now reads
the way the code does: `commands-help` passes, `route-loop` is **skipped** (its
bank bundle is a torch checkpoint), and the run continues to `jobs`, which fails on
`optuna`→`colorlog` through `job_cli`'s module-level `pipeline` import — a code
defect, not a data-format requirement, so it is reported and the run stops there on
this branch. On `parity/phase1` (p1's 42a118c) the same torch-less command skips
those four flows, passes the other three and exits 2. The torch interpreter says the
same thing about this branch: with `PYTHONPATH=<gguf overlay>` and
`--interpreter /mnt/ssd/b70-venv/bin/python` the run reads
`commands-help` pass, `route-loop` pass, `jobs` fail on `EXTRA_MISSING: optuna`, and
stops there — exit 1. The module-level extra import is the only thing between this
branch and the `7/7` that `parity/phase1` reports, which is why it is recorded as a
Phase 1 code defect and not as an interpreter gap.

Two traps the runner closes: a nonzero exit is not a refusal, so `bundle-import`
also rejects a traceback and any file written before the refusal, and
`unsafe-axis` requires the typed `AXES_UNREADABLE`/`AXIS_UNREADABLE` code — a
crash on a missing dependency can no longer read as a green flow.

## Release contract (Task 0.3)

The contract is `docs/METHODOLOGY.md` R10, enforced in `jdewitt/certify.py`
(`CERTIFICATION_CONTRACT`, strict for `schema_version: 2`) and re-checked on the
packet side in `jdewitt/release.py` (`certification_identity`). The refusal is
proved in `verification/releases/contract/`: four single-field-removed specs and
one unfamiliar-suite spec, each refused with `CERTIFY_MISSING_AXIS` naming the
field, plus the packet-side `CERTIFICATION_CONTRACT_INCOMPLETE`. Exact commands
and captured output are in that directory's README.

## Remaining baseline failures (Task 1.8 bookkeeping)

The 47 suite failures are not itemised in-clone. What is itemised is what the
behavioral smoke proves, and who owns each defect it exposes:

| defect | evidence on this baseline | owner | reason it is still open |
|---|---|---|---|
| `generate`/`score` parser-handler drift, plus `generate` importing the fit stack | `jobs` fails at `generate` with `EXTRA_MISSING: optuna` before any parser output is read: `job_cli` imports `verify_judge` from `pipeline.py`, which imports `optuna` and `torch` at module level, so the GGUF-only job commands cannot run without the `fit` extra | `@p1` (`jdewitt/arguments.py`, `job_cli.py`, `cli.py`; plan Task 1.1) | not fixed in this worktree; the flow is the acceptance test, not a unit test |
| `search --attribution` warm-start selection | `search-attribution` fails with `LAYERPROBE_TABLE` for the attribution report | `@p1` (`jdewitt/multifid.py:1682-1705`; Task 1.2) | same |
| unsafe tensor deserialization | `unsafe-axis` fails because the loader **executed** the pickle payload | `@p1` (`jdewitt/safeio.py`, `edit.py:264`, `recipe.py:730`, `rdo.py:318`, `gguf_search.py:242`; Task 1.3) | same |
| plan-bundle path traversal | `bundle-import` fails because the bundle **wrote `../../escaped` outside `into/plans`** | `@p1` (`jdewitt/registry.py`, `cli.py:1892-1908`; Task 1.4) | same |
| board `serve_argv` is null | the 27B board report records `serve_argv: null`, so the winning board is not reproducible from itself | `@board` (`board.py`, `screen.py`, `schemas.py`; Task 1.5) | not in this lane's files |
| bakeoff protocol gate | `scripts/bakeoff_table.py` gate; not exercised here | `@board` (Task 1.6) | not in this lane's files |
| README quickstart not verbatim-runnable | not exercised here | unassigned in this swarm (plan Task 1.7) | needs `route`-based rewrite plus a preflight |
| the audit interpreter has no torch; `b70-venv` has no `gguf` | only shifts which flows can run, not any verdict | environment, not a code owner | `gguf` is a declared core dependency, so `pip install gguf` in that venv is the clean fix (this lane used a `PYTHONPATH` overlay instead of editing a venv it does not own) |

Also recorded, because it is a real claim/code mismatch rather than a test
artifact: `pyproject.toml` says the "GGUF edit, route, bank and revert paths
install and run without any of these" extras, but on a torch-free interpreter
`route --bank` stops in `registry.unbundle_plan` and `generate` stops importing
`jdewitt.pipeline` (optuna/torch). Owner: `@p1` for `job_cli`/`pipeline`, and the
`route`/registry path is shared with Task 1.4.

## Gates that must pass

Run from the worktree root, in this order:

```sh
ruff check jdewitt scripts
python3 scripts/help_audit.py
python3 scripts/evidence_map.py --check
python3 scripts/architecture_config_audit.py
python3 scripts/digest_audit.py
python3 scripts/behavioral_smoke.py
```

The count half of the digest rule lives in `evidence_map.py --check`, not in a second
script: any doc that restates a matrix count must match `verification/releases/matrix.json`,
and a mismatch fails with `file:line`, the quoted value and the matrix's own value.
That check proves agreement, not completeness — it cannot tell you a page *should*
have quoted a number and did not — and a page quoting another file's stale output is
read as asserting it, which is why the fix for that case is deleting the sentence
rather than correcting the quote. Both are reasons to point at the artifact instead
of copying it, which is what the release-matrix section above now does.

`digest_audit.py` enforces one rule: a digest in a doc is a claim about a **named
commit**, so a page either names the commit it describes — and every digest it quotes
is verified against that commit's blobs — or it quotes no digest. In scope by default
are the pages that make commit-scoped identity claims: this page (`55e1f06`, from its
marker), `PUBLISH.md` (`v0.1.0`, from its marker) and every
`docs/releases/<name>/EVIDENCE-INDEX.md`, whose `<name>` is resolved from its own path,
so a release index is measured against its tag and not against today's tree. Blobs come
from `git cat-file` at that commit and existence from `git ls-tree`, never from the
working tree. Any other page quoting a digest is *listed as out of scope* rather than
passed quietly; naming it, or `--all` (the `verification/**/README.md` run records,
whose digests describe past waves rather than today's bytes), brings it in — and it
must then name its commit too. Failures print `file:line`.

## Claims corrected at this baseline

- The method catalogue said RDO, SAE and router pre-bias were
  `researched-not-implemented`. They ship: `rdo-pt fit|self-check` (the axis it
  fitted produces the board-clearing 27B artifact), `jdewitt/sae.py` +
  `jdewitt/sae_fit.py` via `scripts/p5_sae_train.py`, and the additive rank-1
  router delta in `jdewitt/moe.py` via `edit --moe-axes`. `jdewitt methods` now
  reports all fourteen entries as implemented with their real entrypoints, and
  the same claim was corrected in `docs/agent-and-methods.md`, `docs/ROADMAP.md`
  and `docs/causality-selection.md`. What stays unmeasured is removal on a real
  checkpoint for the per-expert and router paths, and RDO's drift claim (the P4f
  ladder), and the catalogue's `full_model_b70_verified` stays `false`.
- The competitor issue map pinned the wrong Apostate repository. It now names
  `heterodoxin/apostate` and nothing else; the two similarly named projects that
  are not it are recorded once, in `docs/COMPETITOR-PARITY.md`.

## How to use this file

- Quote a number only with the baseline row above and the artifact it names.
- A board number needs its artifact sha256; a release claim needs a certification
  packet whose `certification.certifiable` is true.
- `docs/COMPETITIVE-STATUS.md` holds the measured competitor/arm table;
  `docs/COMPETITOR-PARITY.md` holds the sourced capability ledger;
  `docs/METHODOLOGY.md` holds the rules a result must satisfy (R10 is the
  certification contract).
