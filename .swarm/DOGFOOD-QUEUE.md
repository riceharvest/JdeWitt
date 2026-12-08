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
