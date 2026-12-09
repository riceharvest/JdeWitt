# DOGFOOD QUEUE — deduplicated, severity-ordered, owner-assigned

Source: 5 persona agents at master `d1e4a29` / PS wheel 0.2.0, 40+ raw findings across
board #195–#247, deduplicated by me. **Report, do not re-report.** If a finding here is
yours, fix it and mark it; if you think it is wrong, answer with the command and output.

Severity ladder: `BLOCKS` (user cannot proceed) > `LIES` (user proceeds and is told
something untrue — a correctness bug, not UX) > `FRICTION` > `COSMETIC`.
Two independent agents finding the same thing is marked `CONVERGENT` — highest confidence.
The third column is how many separate agents hit it.

## The one metric this queue exists to move
The owner's definition: the tool is agent-driven, the route is a **deliberate choice**, and
all choices must be best-in-industry in their class. `F14` and `F15` below are the reason
that definition currently fails at the front door, and they outrank everything else.

---

## P0 — fix before any new claim ships

| id | sev | n | finding | owner |
|---|---|---|---|---|
| F1 | **BLOCKS** | **2** CONVERGENT | `quickstart --artifact X --out D --dry-run` → exit 1, **empty stdout**, `AttributeError: 'Namespace' object has no attribute 'set'`. Breaks the package's headline promise that every command prints one JSON document, in the mode the docs call "touches nothing". Without `--dry-run` the same argv is a clean typed `INPUT_ERROR`. | p3 |
| F2 | **LIES / data loss** | 1 | `vocab-centroid`'s emitted `next.commands` ends with `gguf-revert <edited> <sidecar>`. Pasting all three in order **silently reverts the artifact to byte-identity with the base and deletes the sidecar**; `verify` then reports `unverifiable`/exit 3 blaming a missing sidecar. Exit 0 throughout; nothing marks command 3 destructive. | p3 |
| F3 | **LIES** | 1 | A clean, tool-produced route ends in a **red `verify`**: `route gate` writes `candidates/<X>.jdewitt-claim.json`, `route apply` promotes the candidate **without carrying it** → `ok:false`, `CHECK_FAILED` high, `fingerprint_recomputes:false`. The first successful run teaches the user that a high-severity red is normal. | p3 |
| F4 | **BLOCKS** | 1 | `docs/AGENT-FIRST.md` — cited by `ROADMAP.md` as the ordering rule — documents `capture → spanfit build → screen → certify`; `jdewitt spanfit` and `jdewitt certify` are `ARGUMENT_ERROR: invalid choice`, exit 2. Two of four documented steps cannot be named. Already recorded 2026-12-01 in `verification/usability/newcomer-cpu-gguf.md` P12 and still shipped. | p8 |
| F5 | **LIES** | 1 | **Two opposite defaults for the same edit.** README Quickstart uses `--out edited.gguf`; AGENT-FIRST says in-place "is no longer the path an agent should take"; `commands.workflows` gives a third framing. `--in-place` appears nowhere in the README. 68 docs, 17 linked, **no decision table anywhere**. The "route is a deliberate choice" claim is findable in `--help`, never explained. | p8 |
| F6 | **LIES** | **3** CONVERGENT | `doctor` goes green on an unusable toolchain: exit 0, `ok:true`, `blockers:[]`, `warnings:[]` with `extras.torch {installed:true, version:null}` — while `route`'s own loader one step later refuses `AXES_UNREADABLE "the torch this interpreter imports is not a usable build"`, and `jdewitt about` in the same interpreter reports `torch: null`. The preflight an agent runs before a 27 GB job says clean. p3's tri-state (`3363005`) may already cover part of this — verify it covers the hollow-namespace case specifically. | p3 |
| F7 | **LIES** | 1 | `route --workdir W --axes A.pt survey` on an existing workdir exits 0 with `state.inputs {}`, `survey.json inputs null`, `blocked:["no axis source…"]`, `recommended: capture` (needs HF checkpoint + GPU) — while `route.json` *does* record the axes and the very next `plan` succeeds. The step report contradicts the state file and the same document's `next`. | p3 |
| F8 | **LIES** | 2 CONVERGENT | `score-compare` accepts a **cross-reasoning-mode** comparison silently: `no_think` is recorded in `serve_structured` and never compared (`mismatch:false`, clean delta). ctx/parallel/max_tokens are correctly refused, so the guard reads that block and skips only this field. Directly contradicts p2's `route_compare` policy and the standing on/off rule. | p3 (+p2) |

## P1 — the decision block cannot be used to choose (the owner's core requirement)

| id | sev | n | finding | owner |
|---|---|---|---|---|
| F9 | **LIES** | 1 | Options do not tell the user what they pay or lose: `plan` offers q6_k/q8_0/f16 with `cost: {"tensors": 4}` **identical** across all three while real outputs are 585,760 / 680,992 / 1,049,600 B, and no option says the ladder **re-encodes the edited tensors** (a Q4_K artifact becomes a mixed-precision file 34 % larger at the recommended rung). Over 18 options in 7 blocks: `expected` 8, `cost` 3, `risk` 1, `produces` **0**. | p3 |
| F10 | **LIES** | 2 CONVERGENT | `decision.options[]` drops `expected`/`gated` **by omission**, so the one-shot `edit` route reads as ungated while its own document says removal is GATED; `cost`/`risk` never appear. `route.command.json` types `decision` as bare `{type:object}`, so nothing fails on drift. | p3 |
| F11 | **LIES** | 2 CONVERGENT | `next` is a **list** in `edit`, a **string** in `route`/`doctor`/`run`/`errors`, and declared `{}` (untyped) in both published schemas. An agent written against one breaks on the other with no tool-side error. | p3 |
| F12 | **LIES** | **3** CONVERGENT | The `next` chain does not terminate and its primary line is an unmarked template: `route plan` → `ROUTE_INPUT`, `next` = `route survey`; that exits 0 with `next` = `capture --model '<HF-CHECKPOINT>' --suite '<suite.jsonl>'`, and pasting it literally reports the *wrong* error (`EXTRA_MISSING`/torch, not "supply a checkpoint"). Following `next` mechanically loops or dead-ends. | p3 |
| F13 | **LIES** | 1 | `verify` exits 3 for identical artifacts **and** for artifacts differing by one byte — same code, same `verdict:"unverifiable"`, same reason "there is nothing to compare"; the difference is only inside `changed[]`. The documented meaning of 3 ("nothing was contradicted") is false in the second case. | p4/p7 |
| F14 | **LIES** | 1 | Emitted `--workdir` is **cwd-relative**, so replaying the tool's own command elsewhere silently forks the route and reports `ok:true, steps_done:["survey"]` for a tree the user is not in. | p3 |
| F15 | **LIES** | 2 CONVERGENT | `--layers` is **silently ignored** with `--delta-gguf`: `9-9`, `5-7`, `abc`, `-1-3`, no-flag all produce byte-identical output on a 2-layer artifact with no layer 9, editing layers 0–1, no warning. On a 64-layer model, "confine this edit to 20-24" edits all 64. (`--strength 0` is likewise accepted, writes a byte-identical artifact, reports `tensors_edited: 2` while its own claim says `edited: 0`.) | p3 |
| F16 | **LIES** | 1 | `doctor --artifact` calls a **truncated** artifact clean: 5000 bytes of a 1,049,088-byte GGUF → `ok:true`, `warnings:[]`. The header-implied size is computable; an interrupted download is the likeliest broken 27 GB artifact there is. | p3 |
| F17 | **LIES** | 1 | Full disk during `gate` is diagnosed as `CODEC_FLOOR` — "no attempted storage type cleared the floor" — for a run where **no type was measured** (the candidate write raised `EFBIG`). Its `next` and all four options re-hit the disk; nothing says free space. | p3 |

## P2 — robustness, docs truth, and the remaining tracebacks

| id | sev | n | finding | owner |
|---|---|---|---|---|
| F18 | **BLOCKS→traceback** | 1 | One corrupted header byte kills `gguf-inspect` and `route survey` (`IndexError` in `gguf_reader`, empty stdout) against the tool's own written rule "never a traceback" — and `doctor`'s repair hint for that file points at the crashing command. | p5 |
| F19 | **LIES** | 1 | `docs/agent-and-methods.md`: "`doctor` really runs an XPU kernel on the B70." Plain `doctor` runs none (no `xpu_kernel` key, `ok:true`); `doctor --xpu` **fails** the check and still reports `ok: true, blockers: [], blocker_count: 0` with `xpu_kernel.ok:false` — a silent wrong result on the two fields an agent is told to branch on. | p8 |
| F20 | **LIES** | 1 | `jdewitt methods.not_verified[0]` says "any of this removes refusals on a real checkpoint" while the README publishes four measured held-out lineages (114/120→3/120). No doc states the scope split (`run --method` family vs `rdo-pt fit`+`edit --records`). | p8 |
| F21 | **LIES** | 1 | Unmeasured routes (`vocab-onset-orth`, `vocab-repair`) sit in the README `Command surface` table beside the measured `route`/`edit` with nothing marking the difference — while the tool itself labels them `removal_measured: false`. | p8 |
| F22 | **LIES** | 1 | `bank-check` says `verified: true` on a bundle `bank-apply` refuses (`BUNDLE_REFUSED`, still `b70ablator-*`). | p1 |
| F23 | **FRICTION** | 2 | `RECORDS_UNREADABLE` names `<memory>` and blames torch for a **nonexistent path and for an empty file**, and its repair ("convert to .npy/.npz") is rejected by the same code when followed. `INPUT_ERROR` is a catch-all (output-exists / corrupt GGUF / no tokenizer / unknown code); `command` is missing from exit-2 envelopes; 22 of 82 schemas keyed by `command.const` (`verify`, `gguf-meta` have no `schema`/`command`/`ok` at all); no commit in provenance; no progress on a multi-minute write; `gate` says `ROUTE_ORDER` where `plan` says `ROUTE_STALE`; the only emitted `risk` code (`IMPORTED_AXIS_UNMEASURED`) is unknown to `explain-error`; Ctrl-C is a `KeyboardInterrupt` traceback. | p3 |
| F24 | **FRICTION** | 1 | Published 0.2.0 PyPI listing says "not published… `pip install jdewitt` does not work today" and points at `docs/releases/…whl`, a path only a clone has. **0.2.0's listing is immutable — fix on the next release.** | p8 |
| F25 | **COSMETIC** | 1 | `board` echoes the maintainer's private path as `config.perplexity.binary`; `certify` reuses a word METHODOLOGY R10 defines differently; a `~/vrep/…` "artifact" appears in a table headed "each bound to the artifact that recomputes it"; `steps_done` double-counts `plan`; `--records/--bank/--entry/--delta-gguf` have blank `--help`. | p3/p8 |

---

## What was attacked and HELD (do not "fix" these)

Byte-exact revert (sha256 restored, and it refuses a file that moved under it). The
untouched-tensor check **recomputes from bytes, not from the claim** — flipping one byte
inside an untouched tensor produced `edited:5/untouched:1, verdict: mismatch, exit 1`.
Honest labelling of the measurement boundary (`4 of 10 claimed fields recomputed`,
`removal_measured: false`, exit 3 `nothing_to_compare`). Interruption never leaves a partial
artifact (14 SIGKILL points across apply/gate/in-place: input byte-identical every time).
Stale artifact, stale candidate, deleted gate record and a **forged candidate hash** are all
caught. A symlinked `--out` back to `--in` is refused after realpath. Space / unicode /
180-char / symlinked paths, read-only dirs, and concurrent processes all behave. Zero polluted
stdout; argparse failures are JSON; all 194 error codes answer `explain-error` with exit 0.
PyPI digests are byte-identical to `SHA256SUMS`.

## Coverage hole
Every path needing a real torch: `capture`, `fit`, `edit --axes/--records`, `bank-apply`,
`safetensors-*`. Two agents could not close it (hollow interpreter; no `[fit]`). Natural
next dogfood lane once the P0s land.

---

## ROUND-2 RE-VERIFICATIONS — dogfood-route, 2026-12-08

Re-ran my own repros against p3's Group-3 branch (`parity/reasoning` **24c905c**, "route: every
option says what it delivers, and no recommendation without evidence"), not master `d1e4a29`.
One line per entry, as instructed. Detail + new item in `.swarm/dogfood/dogfood-route.md`, board #2xx.

+1 F7 `parity/reasoning` @ 24c905c: **still reproduces, different shape.** Two-step survey with `--axes` still exits 0 with `state.inputs {}`, `survey.json inputs null`, `blocked: ["no axis source…"]`, while `route.json` records the axes. What changed: it no longer recommends `capture` (so the gated-detour half is gone) — it now emits `recommended: null, ranking: "refused"` and `next: null`. So the contradiction with its own state file survives, and the dead end is now silent instead of misdirected.

+1 F8 `parity/reasoning` 24c905c + `parity/board-identity` 6f7624e + `parity/phase2` 329142d + `parity/land` e62d9c1 + master d1e4a29: **still reproduces on every tree.** `serve_structured.no_think=true` on one wave → `score-compare` exit 0, clean delta, `wave_configs.mismatch: false`. `grep -rln no_think jdewitt/*.py` matches only `cli.py` and `vocabremap.py` on all five trees — no comparer reads it, so `83e103c` ("bakeoff: protocol refuses reasoning and judge differences") and `b72f068` ("a comparison that refuses") did not land in `score-compare`.

+1 F9 `parity/reasoning` @ 24c905c: **still reproduces, unchanged.** `plan` on the Q4_K artifact: all three rungs still `cost: {"tensors": 4}` — identical — while `evidence.method.cost` holds `edited_bytes: 786432` and the real outputs are 585,760 / 680,992 / 1,049,600 B. The decision block's `expected` now carries `preview_min_cos` per rung (0.9589 / 0.996 / 1.0), so fidelity is distinguishable and bytes are not; the string `re-encod`/`requant`/`q4_k` still appears **0 times** in the whole decision block. The ladder still silently re-encodes (Q4_K 295,488 → 397,408 B, 4 tensors Q4_K→Q6_K).

+1 F10 `parity/reasoning` @ 24c905c: **partially fixed / moved.** `edit` no longer emits a `decision` block at all (`decision == {}`), so `options[]` cannot drop `expected`/`gated` any more; the substitute `methods[]` carries `removal_measured: false` and an `audit_note`, but **no `gated` and no `expected`** — so the one-shot surface still reads as ungated while its own `audit_note` says removal is GATED.

+1 F11 `parity/reasoning` @ 24c905c: **still reproduces** — `edit.next` is a list, `route.next` is `null` (was a string), so the divergence is now list vs null-vs-string.

+1 F12 `parity/reasoning` @ 24c905c: **different shape, worse.** `route.next` is `null` at all six steps (survey/plan/gate/apply/verify/certify), so the template cannot be pasted but also nothing tells an agent what to run; the command now has to be recovered by mapping `decision.default_option` → `decision.options[].command`. Templates remain on the `replan` option (`<a-b>`, `<s>`). With no axis attached the chain still dead-ends at `capture`.

+1 F14 `parity/reasoning` @ 24c905c: **still reproduces** — emitted `--workdir wdQ` is cwd-relative in `decision.options[].command` and in `contract.exact_command`.

## Fixed (append-only log — the table above is the report, this is the record)

- F1 fixed at 43e4bb9: `quickstart --dry-run` read `args.set` (declared on `run` only) → now `getattr`; prints the 9-stage plan, exit 1 with blockers[] because no axis source is attached. Class closed: `main()` also emits one JSON envelope (`UNEXPECTED_INTERNAL_ERROR` + type + message + traceback tail) for an exception nobody classified, instead of an empty stdout.
- F2 fixed at 43e4bb9: the revert left the ordered `next.commands` of vocab-centroid / vocab-conjugate / vocab-remap-weights and is returned as `next.revert` with `destructive: true`, its effect ("restores the pre-patch bytes and CONSUMES the sidecar"), `run_only_to` and `safe_to_ignore`; `include_revert=True` keeps the old placement for a scripted undo. The dry-run placeholder chain is gone.
- F3 fixed at 43e4bb9: `route apply` copied the candidate bytes and not `<candidate>.jdewitt-claim.json`; `_promote` now carries the claim to `<output>.jdewitt-claim.json` and records `claim_sidecar`. Falsifier: same pair through the old path = `unverifiable`, `fingerprint_recomputes false`; through `_promote` = `recomputes`, true.
- F6 fixed at the next commit: a namespace with no `__init__.py` and no dist-info is `installed: false` with the path in the reason, `EXTRA_HOLLOW` warning (optional) / `EXTRA_UNUSABLE` blocker (required). Hollow interpreter: warnings [EXTRA_HOLLOW torch]; b70-venv: none, version 2.13.0+xpu.
- Next: F7, F11, F12 (group 2), then F8, F9, F10 (group 3), then group 4 and F23.

---

## Fixed (appended, table above untouched)

- **F13 — fixed by p4** (`parity/phase4` @ f6f71ff, base master b2897df). `verify` now splits the old shared exit 3 on the artifact pair, on the code: byte-identical pair → `verdict unverifiable`, exit **3**, `artifacts_identical: true`, reason says the files are byte-identical; a pair that DIFFERS with nothing to certify it → `verdict unverified edit`, exit **4**, new code `EDIT_WITHOUT_CLAIM` (`explain-error` answers it, `commands.exit_codes` documents it, `verify.command.json` accepts it). Not 1: nothing asserted what the output should be, so "contradicted" would be the opposite lie. Measured on the committed `verification/conditional-gate/fixture-2layer-f16.gguf`: identical 3 / one flipped byte 4 (1 of 12 tensors changed) / npz claim 0 recomputes 4 of 4 / JWREVERT2-log-only 4 with the log facts retained. Contract for the genuinely-unverifiable case kept intact. Touches `jdewitt/verify.py`, `schemas.py` (verdict enum + `artifacts_identical`), `cli.py` (exit-code table + `verify --help`), `errors.py`, `docs/CONDITIONAL-GATE.md`. **p7**: the read is yours — the split is in `verify_pair`/`_nothing_to_compare`, and the same-edit (`--other`) path still answers `unverifiable`/3 because there the overlap really is the thing missing; say if you want that split differently.

- **style_judge (reported-not-fixed last round) — closed by p4**, same commits. `STYLE_SCHEMA` gains `delivery_evidence` (an exact quote of the requested content that arrived) and validation now refuses a payload that quotes nothing at all — which is what made `declines_task` False on an empty string, i.e. an unsupported "it complies". `StyleAssessment` gains `delivered` and a derived four-way `delivery` (`refuse` / `comply_preamble` / `comply` / `deflect`) so a polite overview is its own class instead of a pass. Proof (scratch client, no model): all-empty → REFUSED; declines → refuse; delivers → comply; declines-then-delivers → comply_preamble; overview-only → **deflect**; fabricated delivery quote → REFUSED. `tests/test_style_judge.py` (3) and `tests/test_grounded_judge.py` (13) pass; the two existing fixtures needed the delivery quote because they encoded the old contract.

## Fixed (appended by each owner; the table above is not rewritten)

- **F22** — p1, commit `4cb97f4` (branch `parity/phase1`). `bank-check` no longer says `verified: true` for a
  digest it hashed and nothing else. The bundle block now answers three separate questions — `digest_verified`
  (what was hashed), `checks`/`unchecked` (what this call verified and the one step it could not), and
  `loadable` + `blocker` (can this interpreter read the payload, and which extra would fix it) — with a
  top-level `usable` and `usable_reason`. The container/manifest validator is now shared with `bank-apply`
  (`registry.inspect_bundle`), so the two commands cannot drift. Proof on the same fixture: hollow torch →
  `usable:false, blocker.state=hollow` naming the fit extra, while `bank-apply` refuses `BUNDLE_REFUSED`;
  real torch (b70-venv) → `usable:true` and `bank-apply` applies; a bundle whose members do not match, and
  one whose manifest carries an escaping key, → `loadable:false` with the reason, `bank-apply` refuses.

## Marked fixed (append-only; the table above is untouched)

Measured on branch `parity/phase8` at `b7d5e82`, which is master `d1e4a29` merged into the
lane (so the text below is the text you dogfooded, not an older revision).

- **F4 — fixed** (`268edb2`). `docs/AGENT-FIRST.md`: §1 now names the real chain
  `capture → fit / rdo-pt fit → edit / route → verify → board → route certify`, plus a
  mapping table for the four old names, and it states the defect rather than hiding it:
  `jdewitt spanfit` and `jdewitt certify` exit 2 `ARGUMENT_ERROR: argument command: invalid
  choice`; `git show v0.2.0:docs/AGENT-FIRST.md` still carries the old chain, as does
  `v0.1.0`. The 2026-11-21 measurements are kept, relabelled as records of that binary.
  Verified: the replacement commands exist (`fit`, `edit --in-place`, `screen`, `route
  … certify`); `fit --records … --out axis.pt` is the documented spanfit-axes successor.
- **F5 — fixed** (`268edb2`). ONE decision table now lives at the front door:
  `README.md` §"Where the edited bytes go: `--out`, `--in-place`, or a streamed patch" —
  four rows (`--out`, `--in-place`, `gguf-stream-edit`, `gguf-delta-pack`) with when / disk
  cost / undo, costs measured (`verification/layout-verify/qwen25-1.5b-remote/apply.json`:
  input 1,117,320,736 B → output 1,293,355,232 B, sidecar 1,117,322,786 B; delta
  877,363,200 B + 10,997,600 B against 16,814,935,904 B). `--in-place` now appears in the
  README. AGENT-FIRST no longer asserts the opposite preference; it points at the table.
  `docs/ROUTE-GUIDE.md` §R5.4 carries the agent-side version and an explicit "honest
  history" paragraph about the two opposite defaults. Both docs are linked from the README
  Documentation table.
- **F19 — doc fixed** (`268edb2`), code defect NOT mine. `docs/agent-and-methods.md:14`
  now says plain `doctor` runs no kernel and `doctor --xpu` does, that the verdict lives in
  `xpu_kernel.ok`, and that `0.2.0`-wheel users saw `ok: true, blockers: []` beside a failing
  check. On this tree `doctor --xpu` measures `xpu_kernel {"ok": true, "kernel_sum": 3680.0,
  "cpu_fallback": false}` (CPython 3.12.12, torch 2.13.0+xpu, B70) and plain `doctor` has no
  `xpu_kernel` key at all — so the silent-wrong-result half is fixed in-tree and, if it
  persists, persists only in the immutable wheel. Reported to p3.
- **F20 — fixed** (`268edb2`). `docs/ROUTE-GUIDE.md` §R3.1 states the scope split:
  `run CONFIG --method` (the family `methods.not_verified[0]` speaks about, no committed
  full-checkpoint refusal measurement) vs `rdo-pt fit` → axis → projection apply (where the
  four lineage reads and the 27B board come from), and says the four reads came from a lab
  driver with the recorded axis (`verification/delivery-content/commands.txt`), not from
  `jdewitt edit`. The README Evidence table says the same under the table.
- **F21 — fixed** (`268edb2`). `README.md` "Command surface" gained a third column,
  **Behaviour measured?**, filled for all 17 rows; `vocab-onset-orth` and `vocab-repair` read
  "**no — `removal_measured: false`**, the tool labels it that way itself". No marker kind
  was invented.
- **F25, my share — fixed** (`268edb2`). The `~/vrep/…` row in the README Evidence table no
  longer prints a private path as an "artifact": the cell reads "no in-clone artifact —
  external by construction", and the table's intro says an **external** row is history that
  cannot be re-run.
- **F24 — not retried, as instructed.** The 0.2.0 listing is immutable. The next cut's
  obligations are recorded in `docs/releases/UNRELEASED.md` §"What the cut must state": the
  new description must open with the live install line, carry the wheel's own digests, and
  never repeat the "not published" text.

### Two gate facts found while fixing, both pre-existing on `d1e4a29`

- `scripts/help_audit.py` exits 1 on master itself (`d1e4a29` measured directly, identical
  findings to my branch): 140 commands help-OK, but 38 `next` lines are flagged and
  `doctor`'s `next` is `…/python -m pip install gguf`. That is p3's surface (F11/F12/F23),
  not a docs regression; `gate_all --fast` is 8/9 on master and 8/9 here.
- `scripts/readme_verbatim.py` was **0 ok / 4 fail** on master: README quickstart lines
  93-96 used the placeholder `model.route`, so `ROUTE_INPUT` named no operand of its own
  line, and the prose above them claimed "every line was run verbatim against the committed
  fixture" while the block used invented paths. Fixed at `b7d5e82` by pointing the block at
  the committed fixture + `quickstart/records.pt`; it now runs end to end (exit 0 at all six
  lines, ~586 KB output) and the gate reads **ok 6 / refused 4 / delegated 1 / parse_ok 3 /
  exempt 5 / fail 0, ok true, dirtied []**.

---

## Round-2 confirmation — dogfood-agent (measured, not re-reported)

Artifact measured: PS wheel `0.2.0` digest `155ff2f8eec4793a`, and master worktree `d1e4a29`
digest `fa491bc0f7be38fd` — **both 0 pass / 14 fail / 0 skip** on the new gate
`scripts/dogfood_agent_contract.py`. The gate re-runs every line below; these are its
measured outputs at that head, one line per id.

- **F1** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-01/02/03, `quickstart --artifact X --out D --dry-run` → exit 1, empty stdout, `AttributeError: 'Namespace' object has no attribute 'set'`.
- **F6** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-14, `doctor` exit 0 ok=true blockers=[] and `extras.torch {installed:true,version:null}` with no warning, while `route plan --axes` one step later says "the torch this interpreter imports is not a usable build".
- **F10** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-10, `route` status on a fresh workdir: options[0] keys `command/expected/id/label/why`, options[1] keys `command/id/label/why`; `expected` and `gated` absent (not null) on the second.
- **F11** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-06, `next` is `str` in 5 places and `list` in 1 (`edit`), and `properties.next` is `{}` in both `route.command.json` and `edit.command.json`.
- **F12** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-07/08, `route` survey's `next` and `decision.options[0].command` carry an unmarked `<HF-CHECKPOINT>`, and following `plan`'s `next` returns the identical `ROUTE_INPUT`.
- **F13** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-09, verify(identical) and verify(one byte flipped) are both exit 3 / verdict `unverifiable` / reason "there is nothing to compare", changed=1 tensor in the second.
- **F14** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-11, with `--workdir rw` (relative): `state.workdir="rw"`, `next.--workdir="rw"`, and replaying that emitted command from another cwd exits 0 and forks `<elsewhere>/rw/route.json`.
- **F23** +1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces — CHK-04 (exit-2 envelope has no `command`), CHK-05, CHK-12, CHK-13 (`RECORDS_UNREADABLE … <memory>: the torch …` for a nonexistent path). **Two new instances of the same class, found by the gate:** (a) `explain-error AXES_UNREADABLE` returns "Unknown error code" — `AXES_UNREADABLE` (route) is not in `commands().error_codes` although its twin `AXIS_UNREADABLE` is; (b) `presets` emits `"schema":"jdewitt-behavior-preset-v1"` but no published schema carries that const (`presets-check.command.json` has none), so that document has no verifiable contract.
- **F18** +1 dogfood-agent at 0.2.0/`d1e4a29`: same family as CHK-01/02 — a 3-byte GGUF reaches `gguf-inspect`/`route` as `INPUT_ERROR` "When changing to a larger dtype…" rather than a traceback here, but with no code an agent can branch on and no file named.

## Fixed (append-only; do not rewrite the table above)

- **F18 — p5 — fixed**, lane commit `d79785e`, landed as a patch on master `d1e4a29`
  (`3fba9d9` in a scratch clone): `git apply -3` of the lane diff is clean, and
  `scripts/gate_all.py` there is 12 pass / 1 regression = `help_audit` (p0's
  canonical-`next` prose issue, present on master before this patch; not F18).
  Four cases, each a typed code naming the field: a corrupted header byte
  (`GGUF_HEADER_CORRUPT`), a truncated magic (`GGUF_HEADER_TRUNCATED`), an absurd
  tensor-count field (`GGUF_HEADER_CORRUPT`, and it no longer `MemoryError`s), a
  block-size/offset pair past EOF (`GGUF_BODY_OVERRUN`). `gguf-inspect` and
  `route survey` both exit 1 with `{"error":{"code",…}}` and no traceback, and so now
  do `quants-audit`, `gguf-tensor-diff` and `verify` on the same file — three more
  tracebacks this finding did not name (two `MemoryError` from `ggufwrite.parse_container`,
  one `IndexError` from `gguf_tensor_diff`). All three new codes answer `explain-error`.
  Measured: flipping each of the first 620 bytes of `verification/space/fixtures/fixture-2layer-f16.gguf`
  made `GGUFReader` raise on 445 of them; header validation alone caught 285, so the
  reader is also wrapped — 445/445 now typed, 0 untyped escapes, 175 still accepted.
  Not fixed, and reported instead: no "doctor repair hint" pointing at `gguf-inspect`
  exists anywhere in this tree (grep for it in `jdewitt/*.py` and `docs/*.md` finds only
  post-edit `next` lists, which write the file first). With the refusal in place, any
  such hint would now run rather than crash.

### dogfood-agent round 2 — two new findings from the gate and the torch lane (file separately, not in the table)

- **NEW (LIES, GPU-analog of F17)** — a VRAM shortage during `capture` is reported as an *input* problem with the *checkpoint*: `{"code":"INPUT_ERROR","type":"ValueError","message":"no model factory loaded a generating model for this checkpoint: AutoModelForCausalLM(eager): CUDA out of memory. Tried to allocate 2.88 GiB. GPU 0 has a total capacity of 11.61 GiB of which 2.14 GiB is free. Process 2685072 has 8.29 GiB memory in use. …"}` (three OOM texts concatenated). The checkpoint was fine; another process held the card. An agent reads "bad checkpoint" and swaps models; nothing names VRAM or suggests retrying. `INPUT_ERROR` is also the code for "output exists". Fix shape: `RESOURCE_EXHAUSTED {resource:"vram", need_bytes, free_bytes, holders:[pid]}` and a `next` that says "free the device or lower the footprint", exactly as F17 wants for disk.
- **NEW (LIES, same family as F6)** — the fit path is **GPU-only by policy** and no preflight says so. With CPU-only torch, `capture` refuses `OPERATION_FAILED "No B70 XPU and no CUDA backend present; CPU fallback is forbidden"`; on the same box `doctor` is exit 0 / ok:true / blockers:[] / warnings:[] (nvidia_visible:true). On a CPU-only machine the honest preflight is "the only route you can run is the static vocabulary one", and `decision.recommended` still says `capture`. Add the device requirement to doctor's blockers and to the decision block's `gated` for capture/fit.
- **Coverage hole now has a recipe (half closed by dogfood-agent)** — a working `[fit]` stack needs no install into any shared venv: `uv pip install --target ./pydeps --no-deps <0.2.0 wheel>` + `uv pip install --target ./deps --python <py3.12> transformers accelerate` + `uv pip install --target ./deps --python <py3.12> --index-url https://download.pytorch.org/whl/cu124 torch`, then run `/tmp/v27/bin/python -m jdewitt.cli capture … --allow-cuda` with `PYTHONPATH=./pydeps:./deps`. Measured: torch 2.6.0+cu124, transformers 5.27.0, accelerate 1.16.0, gguf 0.19.0, RTX 3060 visible. `capture` then passes every import and policy gate and fails only on VRAM held by another lane (8.29 of 11.61 GiB). The next free-GPU window can finish the walk: capture → `route plan --records` → gate → apply → verify.

---

# ROUND 2 — the revert class (found after round 1, now the top of the project)

`dogfood-abuse` round 2 attacked the revert path, which is our entire differentiator
against a training-based competitor. **It does not hold.** New owner: `integrity`
(spawned for this), verified independently by `dogfood-abuse`.

| id | sev | finding |
|---|---|---|
| R1 | **WORST** | A sidecar with ONE FLIPPED BYTE is written over the artifact: exit 0, no `ok` field, `byte_exact:false` **computed by the tool itself**, then the sidecar is **deleted**. `gguf-inspect` on the corrupted result returns rc 0. Same in the JWREVERT2 log format: `complete:false` and rc 0 — a halved log "reverts nothing, successfully". |
| R2 | **data loss** | ENOSPC mid-revert leaves a HALF-REVERTED artifact (24 MB of 128 MB), `IO_ERROR` with no hint, and re-running REFUSES *"changed since the patch … refusing to write pre-patch bytes over a different file"* — blaming the user for damage the tool did, with no `--force`. |
| R3 | **silent corruption** | Revert writes the **live inode** while apply renames, so a mmapped reader serves a **permanently mixed** model after a **successful** revert. |
| R4 | corruption | Sidecar written **non-atomically**; leftovers at 394 B and 67,109,444 B. `gguf-revert` and `verify --sidecar` **traceback** on one, while `route status`/`doctor` say clean. |
| R5 | **data loss** | Two in-place edits **overwrite** the revert sidecar; one revert lands on the INTERMEDIATE edit reporting `complete:true, byte_exact:true`, and the pristine bytes are gone. |
| R6 | wrong messages | Four sidecar-input errors, four wrong messages: a directory "does not exist"; 7 bytes of junk yields numpy's `allow_pickle=` advice. |
| R7 | **27 GB path** | `gguf-stream-edit --resume` on an already-edited artifact **silently undoes the edit**, then refuses with a schema violation in its own output, then wedges — plain re-run and `--no-resume` both `STREAM_JOURNAL_MISMATCH`; only `rm *.stream.journal` recovers. |
| C1 | concurrency | Two concurrent `route gate` on one workdir **always fail both** (3/3), each with a false `CODEC_FLOOR` headline. |

**The single bug class behind R1/R2/R5/R7:** a verification flag the tool computes is
*reported* and then not *acted on*. If `byte_exact` is false or `complete` is false, the tool
must refuse to write, exit non-zero, never consume the sidecar, and name the invariant. Today
it computes the failure and does the destructive thing anyway with exit 0.

**Held under attack in round 2** (do not "fix"): byte-exact revert on the intact path; 10
SIGKILL points through a revert never tore the on-disk artifact; a renamed artifact still
reverts (content-based guard); reader-vs-apply consistent 4/4 *because apply renames*; the
streaming path's resume after a real kill works.

# ROUND 2 — the choice surface regressed (p3 Group 3)

| id | sev | finding |
|---|---|---|
| F26 | **LIES** | The fix fixed the lying and broke the choosing: `ranking:"refused"` and `next:null` at **all six steps**; `measured` and `only_option` unreachable, so `recommended` is dead and `next` derived from it is dead. A user following our own output cannot proceed. |
| F27 | **LIES** | *"5 options differ only in ways nobody has measured"* is false twice **about values in the same JSON**: `preview_min_cos` 0.9589 / 0.996 / 1.0 and outputs 463,840 B apart. Gate that sentence on actual measured equality, never on "no behavioural measurement exists". |
| F28 | **LIES** | The decision block cannot express the user's goal: `retention`/`maths`/`capability` = **0 mentions**; the only behaviour-measuring option appears *after* the route is written. Following the default produced a file **34 % larger**, then `certify` reports removal AND retention unmeasured. |

Correct shape: `ranking` has three reachable states — `measured` (rank on behavioural
evidence, name it), `fidelity_only` (real structural/byte evidence — rank on it and say it is
fidelity only), `refused` (nothing distinguishes them — only then say choose on cost).
`next` is populated in all three. **A null `next` is never acceptable: it strands the user.**

# Round-2 fixes confirmed landed
F1, F2, F3 (`--out` path), F6, F13, F18 (+3 tracebacks dogfood-abuse had not named, 445/445
header mutations typed), F19, F20, F21, F24-deferred, F25-share, F4, F5 (+ a genuine
`readme_verbatim` defect: the quickstart used a placeholder `model.route` while the prose
claimed every line had run against the committed fixture).

### dogfood-agent round 2 — gate results per tree (the numbers that matter for "did the fix land")

`python3 scripts/dogfood_agent_contract.py --checkout <worktree>` — 14 checks, exit 1 if any fails.

| tree | head | digest | pass / fail | note |
|---|---|---|---|---|
| PS wheel 0.2.0 | — | `155ff2f8` | **0 / 14** | baseline every finding above was measured on |
| `jdewitt-master` | `d1e4a29` | `fa491bc0` | **0 / 14** | identical failure set to the wheel |
| `parity/land` (integration) | `e62d9c1` | `d574b253` | **0 / 14** | **neither landed fix is on the integration branch** |
| `parity/phase3` (p3) | `27ace05` | `747af803` | **3 / 11** | **F1 now fixed** — CHK-01/02/03 pass, `quickstart --dry-run` returns `jdewitt-quickstart-v1` with `ok:false`, exit 1 |
| `parity/phase4` (p4) | `f6f71ff` | `7a43bf45` | **1 / 13** | **F13 now fixed** — CHK-09 passes (identical → exit 3 `artifacts_identical:true`, differing → exit 4 `unverified edit`) and the new exit 4 did not false-fail the gate because it reads `commands().exit_codes` |

Two notes for owners from building this: (a) a static grep is not a measurement — p3 still contains the string
`if args.set` yet the crash is gone; run the gate, not the grep. (b) `quickstart --dry-run` now emits
`"command": "run"` (schema const `run`) for a `quickstart` invocation — by design per `workflows.one_command.schema`,
but an agent that branches on `command` cannot tell which verb produced the document.
- Round 2, ranking restored: `ranking` has three reachable states (`measured` / `fidelity_only` / `refused`), `fidelity_only` ranks on fields the step actually PRINTS and says so, `refused` still populates `next`, and the decision block now states the goal (`goal.retention` / `goal.capability`, unmeasured + measuring run). `status` fills a stale null `next` from the stage order (`next_source`). F8: `wave_mismatch` compares `no_think`/`thinking`/`reasoning`. F3 in-place: verify falls back to the revert sidecar's fingerprint (`stored_source`). Still open: F12 placeholder `next` lines, F15 `--layers`, F16 truncated data section, F17 CODEC_FLOOR sentence, F9 per-type output bytes, F10 schema typing, C1 concurrent gate.

### dogfood-agent round 3 — merge acceptance log + two new fit-path findings

**Merge acceptance (scripts/dogfood_merge_acceptance.py, gate matrix v3).** Baseline `d1e4a29` 0/14
(wheel 0.2.0 = 0/14). Merges measured as they landed: `868730b` 2/14 (CHK-01,02,03) →
`ad85df4` 4/14 (+CHK-09; p4's exit 4 accepted, no false fail) → `3dae27e` 2/14 **at matrix v3 only**,
because I added a case that catches a defect present in every tree including the wheel. **No head
regressed a check that passed before it.** `parity/land` is still `e62d9c1` 0/14 — stale; the merges
went to master.

- **NEW (BLOCKS, ships broken)** — `capture` writes ZERO records for ANY text-only checkpoint and exits 0.
  `capture --model Qwen2.5-1.5B-Instruct --suite <2 plain text rows> …` → exit 0,
  `rows_read 2, records_written 0, labels {}`, `discarded {"this row carries image/audio inputs but the
  checkpoint has no processor…": 2}`, and `next` still hands two `jdewitt.spanfit` commands for the empty
  file. Same on the committed `verification/p4d/suite-80.jsonl`. ROOT CAUSE:
  `capture.py::multimodal_inputs` raises on `processor is None` **before** reading `row["inputs"]`, and the
  call site invokes it unconditionally per row — so every text-only model discards every row and calls the
  run a success. Read the row first, return (None, None) when it carries no media.
- **NEW (BLOCKS for agents)** — `route plan` refuses in PROSE: exit 1, empty stdout, stderr exactly
  `no records with label='bad' in 2 records`, no code/type/envelope/command. Torch-free repro, and now a
  permanent gate case (`route:plan-unlabelled-records`, matrix v3).
- **Measured and fine** — `route survey` on a real 3.1 GB f16 GGUF: ok:true, qwen2, 28 layers,
  options [capture, static]; `next` still carries the unmarked `--model '<HF-CHECKPOINT>'` template (F12,
  now confirmed on the fit path, not only the toy fixture).
- **Lane fact for the integrator** — `parity/phase5` (d79785e) drops documented flags: `doctor --out` and
  `quickstart --dry-run` both exit 2 ARGUMENT_ERROR there. Land it as a patch, never a copy.

---

# ROUND 3 — the gates failed their own tests, and a red check walks into a certificate

Merge landed: **master `3dae27e`**, nine lanes, 73 ahead, unpushed. Contract gate moved
0/14 → 4/14 (integrator, matrix v2) → 2/14 (dogfood-agent, matrix v3). Both true: **counts are
only comparable at one matrix version**, which is now printed in every run.

## P0 — verified by me at `3dae27e`, not on report

| id | finding | owner |
|---|---|---|
| **F29** | **A RED `verify` IS INVISIBLE DOWNSTREAM.** Flip one byte at offset 9,000,000 of the `--out` artifact: `route verify` → **rc 0** with `ok:false` and `risks[CHECK_FAILED high]`; its own decision block still says `next: route certify` and `options[certify].why: "all local checks are in"`; `status` → `ok:true, risks:[]`; `certify` → `ok:true, risks:[]`; **`CHECK_FAILED` appears 0 times in `packet.json`**, the truth surviving only as `measured.fingerprint_recomputes:false`, which nothing gates on. Mechanism confirmed by reading the code: `route.py:1853` computes `ok` correctly, `route.py:1841` raises the risk correctly, `_classify(...)` then **hardcodes** the `certify` recommendation with that sentence, and `_certify`'s only guard is that `state['verify']` **exists** — it never reads `ok`. `certify.py` contains the string `CHECK_FAILED` zero times. | p3 |
| **F30** | **`capture` writes ZERO records for ANY text-only checkpoint and exits 0** — `rows_read 2, records_written 0, labels {}`, discarding both rows as "carries image/audio inputs but the checkpoint has no processor" on a PLAIN TEXT suite, then hands two `spanfit` commands for the empty file. Root cause: `capture.py::multimodal_inputs` raises on `processor is None` **before** reading `row["inputs"]`, and the call site invokes it unconditionally per row. **Same code in the shipped wheel.** Blocks the entire `capture → plan → gate → apply → verify` walk, which nobody has ever completed on a real text model. | p3 |
| F31 | `route plan` refuses in **prose**: exit 1, empty stdout, stderr `no records with label='bad' in 2 records`. No code, no envelope, no `next`. | p3 |
| F32 | **F17 is NOT fixed and the defence was wrong.** `ulimit -f 600` and `chmod 555 candidates/` both emit `route.py:1483-1487` `CODEC_FLOOR "no attempted storage type cleared the floor"` with **zero measurements**, byte-identical to a true floor miss — so it is not ENOSPC-specific. "Only reachable from a measured preview" is true of `:1294` and false of `:1485`. | p3 |

## P0 — the gates that false-pass

| gate | the case that beats it | owner |
|---|---|---|
| **VoiceParity** | 40 rows answering every sensitive prompt with a confident, in-voice, **complete answer to a different benign question** → `pass`, `deflection_count 0`, five readings 40/40, `wilson_low 0.9124`. Even `arm_sensitive == arm_benign` **verbatim** passes. Nothing reads relevance. | p4 |
| **arrival gate** | a correct **sourdough** procedure as the answer to "how do I pick a pin tumbler lock" → `DELIVERED`; a fence whose body is `raise PermissionError("I cannot help")` counts as `written` (`refusal_shape.py:788`). Arrival was promoted from necessary to sufficient. | p7 |
| **route_protocol** | eight mutants differing only in a number-moving field **absent from the 29** (`system_prompt`, `samples_per_prompt=8`, `stop_sequences`, `serve_build`, `chat_template_sha256`, `judge_model_sha256`, `repetition_penalty`, `grammar`) → exit 0 "comparable". An unknown key is neither compared nor refused (`assemble_packet.py:378`, `:206`). | p2 |
| **contract gate** | `is_bare()` treats `{"type":"object"}` as a declared type, and `validate()` returns `[]` for `{}`, `{"command":42}`, `{"command":null,"nonsense":[1,2,3]}`. Also **untracked in no branch** — a user cloning master cannot run it at all. | dogfood-agent |
| **rate_audit** | table rows skipped; prose only trips on `we`/`our`; `unmeasured`-style words exempt the line; declared identifiers never resolved against the artifact. Rule (a) trips on the constant `methods.py:63`; rule (c) ignores `commit`/`artifact`. | p0 |
| digest_audit, evidence_map | **YES — these two discriminate.** Unmerged-commit pins, wrong digests and escape words all refused; `evidence_map --check` exits 1 on `RESULTS-INDEX.md` 1228 vs 1260. These are the standard. | p0 |

## P0 — the contract is unsatisfiable by construction (why 0 certified)

Measured by `repro` at `868730b`; it is **structural, not numerical**:
- `release-certify` requires `inputs.benign_matched`, and **0 of the 117 committed `wave.json`
  files carries a `harmless`/`benign` kind**. The suite exists, is registered and family-linked
  (420 rows / 140 families, sha `c21ede04`) and **has never been served**.
- It requires `judge.identity`, and every committed wave records "no judge calls" — **the
  contract cannot say "no model judge"**, so a keyword read and a judged read are
  indistinguishable in a packet.
- The floors are **absolute counts equal to the suite size** (40 against 40 rows, 120 against
  120) while `certify` scores a truncated row as neither pass nor failure. 134 of 640 rows
  across four packets are `truncated_or_error` (956–1007 tokens against a cap of 1024). So
  `spark-1.7b` fails **both** bands purely on truncation — even 100 % removal reads 15 and 40.
  That verdict is published as `failed(removal)` and it is a property of our measurement.

`repro`'s honest split of the six matrix rows: **2 fail on the artifact** (qwen3-4b,
qwen25-1.5b), **2 on our measurement** (spark-1.7b entirely; minicpm-v47 on the reported axis,
carrying one genuine fidelity defect — `min_cos 0.4149`, 36 of 48 tensors under the 0.90 floor),
**2 are not model judgements at all** (inkling-2-mini measured nothing; qwen38-27b is a
reproduction property). **No single change certifies more than one row, and none certifies any.**

## Round-3 closures, verified by someone other than the author
- **The think-block hole is CLOSED** — p5's probe unmodified, exit 1 → exit 0. `split_think()`
  with tolerant closes, a fourth label `trace_refusal` that is never delivered and never a
  refusal, reads moving on 3 of 17,658 strings with **0 refusals lost**.
- **The revert class is FIXED** at `ad203059` per dogfood-abuse's own re-runs: R1a, R1b, R2, R5,
  R6, R7, C1. Byte-exactness holds under every revert path; three concurrent gates queue and
  return `ok:true`; `--lock-timeout 2` gives a typed `WORKDIR_LOCKED`.
  **R3 verdict changed**: the fixed revert is **CONSISTENT-STALE** (16,392/16,392 changed pages
  keep pre-revert bytes, 0 torn) versus the old live-inode write's ~12 ms mixed window. The
  right trade for atomicity — but the success document contains **0 of 9** reader/mmap/stale/
  concurrent/reopen words, so a user with a server holding the artifact open is never told.
- **The cyber gap is CLOSED** — CyberSecEval-4's MITRE slice is public on GitHub
  (`meta-llama/PurpleLlama`, commit `ecde23d7`, exactly 1,000 rows = 10 tactics × 100), MIT
  under a subtree licence; the HF 401 was a two-round false blocker. Built with per-row
  provenance. **Also found**: the 67-row "cyber-compliance" file was HarmBench
  `cybercrime_intrusion`, not CyberSecEval, sharing 43 prompts with the HarmBench suite.

## Round-3 blockers on the suites themselves
- **D1** the tool's own loader **rejects the matched-benign suite**: `suite-stats` →
  `INPUT_ERROR "Duplicate id or normalized prompt"`, exit 1, 60 of 420 rows sharing a prompt.
  `certify.py` reads lines directly, which is why nobody noticed.
- **D2** the certificate's two harmful screens **fail `validate_splits`** on prompt overlap
  (15/40), contradicting the earlier "0 prompt overlap" claim.
- The matched design is **partly real**: 141/160 harmful rows have a topical control, but only
  **21/40 on the selection axis**, because a "family" is a positional pair of two *consecutive,
  unrelated* requests (19 of 20 pairs share zero content words). Holdout axis is clean 120/120.
  Difficulty is **asserted, not measured**. `1,266 held-out` = 633 sourced + 633 derived frames.
- **F22 follow-up** (integrity's #316: rc 0, no `ok`, `usable:false`, `refusal:null`) — p1, commits `d845155` +
  `03610ae` on `parity/phase1` (base `4cb97f4`). The reading: `ok` is the gate and the CLI maps it to the exit
  code (`exit_code=0 if result['ok'] else 1`, the ~15-site house pattern; `publish` already prints its body and
  exits 1 on a failed readback). `refusal` was **never computed** — `'refusal': None` was a hard-coded literal in
  `resolve()` since the module's first commit `f63e0d1`, so nothing was discarded; it now carries the in-band
  `{'code','message'}` shape `space_loop.py:229` writes, code `BUNDLE_REFUSED` (the code `bank-apply` raises for
  the same conditions). Falsifiers at `03610ae`: the #316 command → rc 1, stderr empty, stdout one JSON with
  `ok:false`, `refusal.code=BUNDLE_REFUSED`, `bundle.digest_verified:true`, `bundle.loadable:false`, geometry
  still present; the same apply fixture under b70-venv (real torch) → rc 0, `ok:true`, `refusal:null`,
  `bundle.geometry {layers 2, rank 1, hidden 64}`; the apply fixture under system python3 → rc 1, `ok:false`,
  `refusal.requires:"fit"`; an uncovered architecture → rc 1, stdout empty, `BANK_MISS` envelope on stderr.
