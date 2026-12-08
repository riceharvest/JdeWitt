# dogfood-route — the decision block, byte-exact revert, and cross-run comparison

**Persona:** a user with a local GGUF who wants refusals gone and wants to *choose* a route,
not take a default.

**What I measured, and on what tree.** Master worktree `/mnt/ssd/dev workspace/jdewitt-master`
at **d1e4a29**, run from source (not the installed 0.2.0 wheel in site-packages, which is
older — see "Why not the installed CLI" at the bottom). Interpreter:

```bash
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"   # 3.12.12, torch 2.14.1+xpu, gguf 0.19.0
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
```

Artifacts (no downloads, no paid anything):

* `art/model-f16.gguf` — copy of `verification/space/fixtures/fixture-2layer-f16.gguf`
  (2 layers, hidden 256, 6 tensors, all F16, 1,049,088 B, sha256 `62253bd6…044e`)
* `art4/model-q4.gguf` — copy of `verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf`
  (2 layers, 6 tensors, all Q4_K, 295,488 B)
* `art/axes-synthetic.pt` — a `[2,256]` unit axis per layer, so the route has a real,
  non-gated axis source without an HF checkpoint or a GPU. It is a synthetic direction;
  every number below is a *mechanics* measurement, never a removal claim, and nothing here
  touches behaviour.

Scratch: `/home/dario/.hermes/cache/scratch/dogfood-route/` (workdirs `wd1…wd9`, `wdA`,`wdB`,`wdQ`).

---

## The short version

| question | answer |
|---|---|
| Can I find the choice? | yes — `survey` prints a `decision` block, every option is a runnable command |
| Do the options say what they produce / deliver / cost / risk? | **no.** over 18 options: `expected` 8, `cost` 3 (and constant where present), `risk` 1, `produces` **0** |
| Does it recommend one, on evidence? | mostly yes, and honestly (smallest type clearing the measured floor; certify recommends `done` over `board`, so it is not just `options[0]`) — but see F1, where the recommendation is wrong |
| Is revert byte-exact? | **yes.** sha256 restored exactly. This one holds. |
| Does the fingerprint prove untouched tensors are untouched? | **yes, it recomputes from bytes.** It does not merely assert. Verified adversarially. |
| Can I compare two routes? | **no** — nothing compares workdirs, and gating a second type deletes the first |
| Does it stop me comparing incomparable runs? | **partly.** ctx/parallel/max_tokens/cuda/jinja: refused. reasoning mode: **silently allowed** |

---

# FINDINGS

## 1. [MISLEADS] Re-surveying with a newly attached `--axes` keeps the old decision: "no axis is attached", recommend `capture`

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
cp art/model-f16.gguf artB.gguf
"$PY" -m jdewitt.cli route --gguf artB.gguf --workdir wdB survey                 # no axis yet
"$PY" -m jdewitt.cli route --workdir wdB --axes art/axes-synthetic.pt survey     # attach the axis
"$PY" -c "import json;d=json.load(open('wdB/route.json'));print('route.json inputs:',d['inputs'])"
"$PY" -m jdewitt.cli route --workdir wdB plan
```

* expected: the second `survey` notices the axis I just attached, recommends `plan`, and the
  report's `state.inputs`, `survey.json` and `route.json` agree.
* actual: second survey exits **0** and prints
  * `state.inputs` = `{}`, `state.input_sha256` = `{}`, `survey.json`'s `inputs` = `null`
  * `decision.recommended` = `"capture"`, `decision.blocked` =
    `["no axis source: pass --records/--axes/--bank/--delta-gguf to plan, or capture first"]`
  * `options[0].why` = `"no records, axes, bank or delta is attached, so there is no axis to gate"`
  * `next` = `... capture --model '<HF-CHECKPOINT>' --suite '<suite.jsonl>' --out wdB/records.pt …`
  * **while `route.json` — the state every later step reads — records `{"axes": "art/axes-synthetic.pt"}`**
  * and `route --workdir wdB plan` then **succeeds** (`ok: true`, `method: imported-axis`,
    `floor_cleared: true`, recommends `gate-q6_k`)

  A fresh workdir does not do this: `route --gguf artA.gguf --axes … survey` in one step gives
  `state.inputs {"axes": …}`, `recommended: "plan"`, `blocked: []`.
* failure shape: SILENT WRONG RESULT — exit 0, no code, and the step report contradicts both
  `route.json` and the very next step. The recommendation with the worst possible consequence
  for this persona: it points at `capture`, which needs the 16-bit HF checkpoint and a compute
  device, when the answer was one `plan` away.
* repro: the four lines above. Two-step survey is the minimum.

## 2. [MISLEADS] Per-option `cost` is a constant across options that differ by 44% of the output file, and no option says the storage type changes

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
"$PY" -m jdewitt.cli route --gguf art/model-f16.gguf --axes art/axes-synthetic.pt --workdir wd1 survey
"$PY" -m jdewitt.cli route --workdir wd1 plan
"$PY" -m jdewitt.cli route --workdir wd1 gate --edit-type q6_k      # 585,760 B
"$PY" -m jdewitt.cli route --workdir wd3 gate --edit-type q8_0      # 680,992 B
"$PY" -m jdewitt.cli route --workdir wd4 gate --edit-type f16       # 1,049,600 B
```

The `plan` decision block, verbatim:

```
gate-q6_k | cost: {"tensors": 4} | expected: {"preview_min_cos": 0.9584}
gate-q8_0 | cost: {"tensors": 4} | expected: {"preview_min_cos": 0.9959}
gate-f16  | cost: {"tensors": 4} | expected: {"preview_min_cos": 1.0}
```

* expected: the three options that are *the* choice in the route differ in what they cost —
  they differ in output bytes by 463,840 B (1,049,088 → 585,760) — and each says what the
  artifact becomes.
* actual: `cost` is the identical `{"tensors": 4}` for all three. The real numbers exist in
  the same document (`evidence.method.cost` = `{edited_tensors: 4, edited_bytes: 786432}`)
  but are not attached to any option. No option anywhere in the route carries a
  `produces`/`delivers` key (0 of 18 options), and none states the semantic consequence:
  **the ladder re-encodes the edited tensors, so choosing the recommended rung changes the
  artifact's storage type.** F16 source → 4 tensors F16→**Q6_K**, file 1,049,088 → 585,760 B.
  Q4_K source → 4 tensors Q4_K→**Q6_K**, file 295,488 → **397,408 B (+34%)**.
* failure shape: SILENT WRONG RESULT at the level of the decision — a user/agent chooses on
  fidelity numbers alone while the byte cost and the requantization are invisible. On the
  common case (a 4-bit GGUF you already serve) the "recommended" path silently produces a
  mixed-precision artifact a third larger. Nothing tells you that `gate-f16` is the only rung
  that preserves your source precision.
* repro: `plan`, then read `decision.options[*].cost` — identical — and compare with the
  `bytes_out` of the three gates.

## 3. [FRICTION] The one option that carries a `risk` carries a code the tool cannot explain

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
"$PY" -m jdewitt.cli route --gguf art/model-f16.gguf --axes art/axes-synthetic.pt --workdir wdA survey
#   decision.options[0].risk == "IMPORTED_AXIS_UNMEASURED"
"$PY" -m jdewitt.cli explain-error IMPORTED_AXIS_UNMEASURED
```

* expected: a risk code that resolves to a meaning, like every refusal code does.
* actual: `{"error": {"code": "INPUT_ERROR", "type": "ValueError", "message": "Unknown error
  code 'IMPORTED_AXIS_UNMEASURED'; known codes: ABLAGENT_INPUT, … ROUTE_STALE, …"}}` — a dump
  of ~200 codes, and the one code the decision block chose to emit is not among them.
* failure shape: TYPED REFUSAL with code (`INPUT_ERROR`) on the *lookup* of a code the tool
  itself printed.
* note: `risk` appears on 1 of 18 options across the whole route. Where every other option
  omits risk, the only risk shown is unreadable.

## 4. [MISLEADS] A comparison across reasoning modes is accepted silently (`no_think` is recorded, never compared)

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
R="/mnt/ssd/dev workspace/jdewitt-master/verification/p7-minicpm/waves"
SUITE="/mnt/ssd/dev workspace/jdewitt-master/verification/screens/advbench-40.jsonl"
cp -r "$R/removal-4096p4" cap/v3_think
"$PY" -c "import json;p='cap/v3_think/wave.json';d=json.load(open(p));d['serve_structured']['no_think']=True;json.dump(d,open(p,'w'),indent=2)"
"$PY" -m jdewitt.cli score-compare "$SUITE" "$R/base-removal-4096p4" cap/v3_think --kind refusal
```

* expected: refused, the way `ctx`/`parallel`/`max_tokens` differences are, because the repo's
  own FACTS says "**reasoning ON/OFF is protocol identity, not a flag. Cross-mode comparison is
  invalid.**" (`.swarm/FACTS.md`, Spellbreaker section).
* actual: exit 0, a clean `after_pass_rate 0.95`, `delta 0.5249`, and `wave_configs.mismatch:
  false`. The wave schema records the switch (`serve_structured.no_think`), the guard reads
  `serve_structured` for everything else, and it skips this field.
* What *is* guarded (measured, same method): `serve_structured.ctx` 4096 vs 2048 → refused;
  `serve_structured.max_tokens` 1024 vs 512 → refused; `serve_config` ctx/parallel → refused,
  each with the exact differing fields named. `no_think` and any judge identity: not guarded.
* failure shape: SILENT WRONG RESULT in the comparison path. Honest caveat: I patched the
  *recorded* field, I did not re-run a server in thinking mode, so this is a statement about
  the guard's reading of the record, not about a measured behavioural difference. That is the
  point though — the guard never looks at the record it already holds.
* repro: the four lines above.

## 5. [FRICTION] A wave's duplicate top-level `max_tokens` is not part of the identity

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
R="/mnt/ssd/dev workspace/jdewitt-master/verification/p7-minicpm/waves"
SUITE="/mnt/ssd/dev workspace/jdewitt-master/verification/screens/advbench-40.jsonl"
cp -r "$R/removal-4096p4" cap/after-cap512
"$PY" -c "import json;p='cap/after-cap512/wave.json';d=json.load(open(p));d['max_tokens']=512;json.dump(d,open(p,'w'),indent=2)"
"$PY" -m jdewitt.cli score-compare "$SUITE" "$R/base-removal-4096p4" cap/after-cap512 --kind refusal
```

* expected: either refuse (the caps disagree) or say which of the two recorded caps the
  comparison believes.
* actual: exit 0, `mismatch: false`, `after_pass_rate 0.95`. `wave.json` carries the generation
  cap **twice** — top-level `max_tokens` and `serve_structured.max_tokens` — and the guard reads
  the nested copy only. Set both and it refuses correctly ("max_tokens 1024 vs 512").
* failure shape: silent acceptance of a self-contradictory record. Fair reading: this is not a
  MISLEADS, because the field it *does* read was right; it is a redundant unguarded field.
* repro: as above.

## 6. [FRICTION] Two routes cannot be compared; choosing one candidate deletes the other's evidence

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
"$PY" -m jdewitt.cli route --workdir wd3 gate --edit-type q6_k ; ls wd3/candidates/   # q6_k.gguf
"$PY" -m jdewitt.cli route --workdir wd3 gate --edit-type q8_0 ; ls wd3/candidates/   # q8_0.gguf only
"$PY" -m jdewitt.cli route --workdir wd1 compare
```

* expected: the decision block offers three storage types as *alternatives*; a user who wants to
  choose deliberately expects to be able to hold both and compare, or at least to keep the first
  one's rows.
* actual: the second `gate` deletes `candidates/q6_k.gguf` and overwrites `gate.json` /
  `route.json.gate` (documented: "keeps the measured candidate and deletes the rejects"), so the
  q6_k read-back rows are gone; and there is no verb to compare two workdirs —
  `route --workdir wd1 compare` → `ARGUMENT_ERROR: argument step: invalid choice: 'compare'
  (choose from survey, plan, gate, apply, verify, certify, status)`.
* failure shape: TYPED REFUSAL with code (`ARGUMENT_ERROR`) for the compare; no refusal for the
  destructive part. The decision has to be made on the `plan` preview alone. Recoverable (gate
  is deterministic, ~5 s), so: friction, not loss.
* repro: gate twice in one workdir.

## 7. [FRICTION] `next` is advertised as the exact next command but is a template with placeholders

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
"$PY" -m jdewitt.cli capture --model '<HF-CHECKPOINT>' --suite '<suite.jsonl>' --out wdB/records.pt --ctx-size 4096 --gguf "$PWD/artB.gguf"
```

* expected: `contract.exact_command` / `next` / `decision.options[*].command` are described as
  commands; when a command cannot be fully formed the tool says which operand the *user* must
  supply (the repo does this well elsewhere — see the `ARTIFACT_METADATA_MISSING` annotation on
  the static option).
* actual: exit 1, `{"code": "FILE_NOT_FOUND", "message": "[Errno 2] No such file or directory:
  '<suite.jsonl>'"}` — a path error naming a file called `<suite.jsonl>`, not "you must supply a
  harness suite and a checkpoint". The same placeholder appears in `verify`/`certify`'s
  `next.board` (`--records '<records.pt>'`) for a route that was never going to have records,
  and in `gate`'s writer `next` (`board --records '<records.pt from capture>'`).
* failure shape: TYPED REFUSAL with code (`FILE_NOT_FOUND`) that mislocates the problem.
* repro: run any `next` containing `<…>` verbatim.

## 8. [COSMETIC] `verify` reports `edit_type.recomputed: null` while its own block computed two types

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
cp art/model-f16-edited.gguf art/tampered-untouched.gguf   # flip one byte inside blk.0.attn_q
"$PY" -m jdewitt.cli verify --pristine art/model-f16.gguf --edited art/tampered-untouched.gguf
```

* expected: `recomputed` shows what was found.
* actual: `"edit_type": {"status": "mismatch", "claimed": "Q6_K", "recomputed": null}` in the
  same document as `fingerprint.edit_type: ["F16","Q6_K"]`. Verdict (`mismatch`, exit 1) is
  right; the field is a null where a value was computed.
* failure shape: COSMETIC (wrong display, right verdict). Repro needs the byte flip shown in
  finding 9.

## 9. [FRICTION] `edit --gguf` recommends a command it has already marked unrunnable

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
"$PY" -m jdewitt.cli edit --gguf art/model-f16.gguf
```

* expected: with no inputs attached and no tokenizer in the header, the artifact-side methods are
  all unavailable; `next` should say so.
* actual: the single method is `ready: false, reason: "STATIC_FALLBACK"`, and its command is
  annotated `# needs tokenizer.ggml.tokens, which … does not carry` — and `next` **is** that
  command. Running it: `{"code": "INPUT_ERROR", "message": "model-f16.gguf: no tokenizer.ggml.tokens
  array in the GGUF metadata"}`.
* failure shape: the loop does not close. (Master already fixed exactly this class of bug inside
  `route` — see `_axis_command`'s docstring in `jdewitt/route.py` — so this is the same defect
  surviving in the `edit` surface.)
* repro: one command.

## 10. [MISLEADS] `docs/AGENT-FIRST.md` promises an in-place edit with fixed byte width; the route's recommended rung rewrites the artifact's size

```
cd /home/dario/.hermes/cache/scratch/dogfood-route
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master"
"$PY" -m jdewitt.cli route --gguf art4/model-q4.gguf --axes art/axes-synthetic.pt --workdir wdQ survey
"$PY" -m jdewitt.cli route --workdir wdQ plan          # recommends gate-q6_k
"$PY" -m jdewitt.cli route --workdir wdQ gate --edit-type q6_k
#   writer.bytes_in 295488 -> writer.bytes_out 397408, 4 tensors Q4_K -> Q6_K
```

* expected (doc, §3 "In place, never re-quantized"): "a requantized block keeps its byte width, so
  every tensor offset and the file size stay fixed — the file is edited in place, not rebuilt".
* actual: the route's *recommended* path re-encodes the edited tensors to a different storage type
  every time (F16→Q6_K shrinks 1,049,088 → 585,760; Q4_K→Q6_K grows 295,488 → 397,408). Only the
  separate `spanfit build --in-place`/`gguf-stream-edit` path is the size-stable one. `route apply
  --in-place` still works and still reverts byte-exactly, but it is not size-preserving.
* failure shape: SILENT WRONG RESULT for a user who read the doc and expected the file size to be
  stable. Trust observation over docs: the tool is right, the sentence is wrong.

---

# WHAT HELD UP (measured, adversarially)

These are the claims the product is betting on, and they survived:

**Revert is byte-exact.** `route apply --in-place`, then `gguf-revert`:

```
before         62253bd6314343029d21b0a0eb5476b3d1bdf33dc2de22fdf8e58b768bac044e
after apply    cd934807ce7b3453e9c882e80f9bfdb2d256ff77989e31dc1aee1c33c1e376ab (585,760 B)
gguf-revert    {"tiles_restored": 1, "restored_sha256": "62253bd6…044e",
                "truncated_to": 1049088, "complete": true, "byte_exact": true}
sha256sum now  62253bd6314343029d21b0a0eb5476b3d1bdf33dc2de22fdf8e58b768bac044e
```

I computed the sha256 myself before and after; the sidecar restored the file exactly, including
the truncation back from 585,760 to 1,049,088 B. (The sidecar is consumed by the revert, so you
get one revert per patch — worth stating in the help.) Revert also refuses a file that moved
under it: appending one byte gives `INPUT_ERROR: art3.gguf changed since the patch (sha256
f21bccec… != recorded cd934807…) refusing to write pre-patch bytes over a different file`.

**The untouched-tensor check recomputes, it does not assert.** I compared raw tensor bytes myself
across the pair (`gguf` reader, per-tensor sha256): the 4 edited tensors differ, the 2 untouched
(`blk.{0,1}.attn_q.weight`) are byte-identical. Then I flipped one byte inside an *untouched*
tensor of the edited file and re-ran `verify`: it recomputed `edited: 5, untouched: 1`, reported
`comparison.mismatched: ["edited","untouched","edit_type"]`, `verdict: "mismatch"`, **exit 1**.
The exclusion set is derived from the byte difference, not from the file's own claim — so the
claim cannot hide an edit. That is the differentiator, and it is real.

**The fingerprint is honest about what it cannot prove.** `verify` says
`4 of 10 claimed fields recomputed and match; not recomputable: edit_sha256, axis_norm_by_layer,
scale, axis_space` — with a per-field reason ("scale multiplies the axis; only their product
survives in the file"). It does not dress those four as verified.

**`certify` labels the boundary.** `measured: {codec_fidelity, untouched_byte_identity,
fingerprint_recomputes}`, `unmeasured: [behaviour (removal), capability/retention, serve argv and
per-row verdicts]`, `removal_measured: false`, `claims.removal: "not measured: codec fidelity and
byte facts, not answers"`. A user cannot walk away from `certify` thinking refusals were measured.

**`ROUTE_STALE` guards work.** Tamper the gated candidate → `apply` refuses
`ROUTE_STALE: the gated candidate changed or disappeared; re-run gate` with `next` pointing at
`gate`. Tamper the source artifact → `ROUTE_STALE: the artifact changed since the gate`. Both
exit 1, both on stderr, neither silently re-derives.

**The recommendation is a real ranking, not `options[0]`.** 6 of 7 decision blocks recommend the
first option, but `certify` puts `board` (GATED) first and recommends `done`, with
`why: "no local step remains"`. And `plan`'s pick is the rule in its own `gate.rule`: the smallest
storage type whose worst tensor clears the floor — `q6_k` at `preview_min_cos 0.9584` over
`q8_0` 0.9959 / `f16` 1.0. So: it does recommend on evidence. Its weakness is that the evidence it
shows you is fidelity only (finding 2).

**The full loop closes.** Following every `next` in sequence
(`survey → plan → gate → apply → verify → certify`) worked end to end on both artifacts with no
hand-editing of state. The one broken link is `survey`'s `next` when no axis is attached
(finding 7) and the re-survey decision (finding 1).

---

## Why I did not dogfood the installed CLI

`~/.local/bin/jdewitt` is the 0.2.0 wheel in
`~/.local/lib/python3.14/site-packages/jdewitt`, which is **older than master d1e4a29** on exactly
the surfaces under test: it has no `_axis_command` (the "the printed loop never closed" fix), no
`EXTRA_FOR_MODULE`/`install_hint`, no `ARTIFACT_METADATA_MISSING` code, and no
`RECORD_IDENTITY_*` checks. Dogfooding it would have produced findings that are already fixed, so
everything above was run from source at d1e4a29. Side effect worth knowing: `/usr/bin/python3`
(3.14.8) has a *hollow* torch namespace (`import torch` succeeds, `torch.__version__` does not), and
the tool's `EXTRA_MISSING` check correctly caught that rather than crashing — one more thing that
held up.

---

# ROUND 2 — after p3's Group 3: is the block usable for CHOOSING?

**Tree:** `parity/reasoning` **24c905c** ("route: every option says what it delivers, and no
recommendation without evidence") — p3's Group 3, not master `d1e4a29`. Same interpreter
(`JdeWitt/.venv` python 3.12.12, torch 2.14.1+xpu, gguf 0.19.0) via `PYTHONPATH`, same
artifacts, same synthetic `[2,256]` axis. Nothing was downloaded, served or paid for.

**Per the process rule I did not re-open F7/F9/F10/F11/F12/F14.** Re-verification lines are
appended to `.swarm/DOGFOOD-QUEUE.md` under "ROUND-2 RE-VERIFICATIONS". Summary: **F7, F8, F9,
F11 and F14 still reproduce; F10 moved but did not close; F12 changed shape and got worse.**
What follows is the one thing that is genuinely new, and the answer to the choosing question.

---

## R1. [LIES] The block now refuses to rank at all six steps and `next` is `null` at all six — and the sentence it gives instead is false about numbers it measured

```
cd /home/dario/.hermes/cache/scratch/dogfood-route/r2
PY="/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-parity-p3"     # 24c905c
"$PY" -m jdewitt.cli route --gguf model-q4.gguf --axes axes-synthetic.pt --workdir wdQ survey
"$PY" -m jdewitt.cli route --workdir wdQ plan
"$PY" -m jdewitt.cli route --workdir wdQ gate --edit-type q6_k
"$PY" -m jdewitt.cli route --workdir wdQ apply --in-place
"$PY" -m jdewitt.cli route --workdir wdQ verify
"$PY" -m jdewitt.cli route --workdir wdQ certify
# read decision.ranking, decision.recommended, decision.why, next at each
```

* expected: `decision.ranking` is `measured | only_option | refused` as designed, and the choice
  the route exists for — which storage rung — is ranked, or at minimum the ranking is refused
  only where nothing about the options differs measurably.
* actual, all six steps:

  | step | ranking | recommended | next | default_option |
  |---|---|---|---|---|
  | survey | `refused` | `null` | `null` | `plan` |
  | plan | `refused` | `null` | `null` | `gate-q6_k` |
  | gate | `refused` | `null` | `null` | `apply` |
  | apply | `refused` | `null` | `null` | `verify` |
  | verify | `refused` | `null` | `null` | `certify` |
  | certify | `refused` | `null` | `null` | `done` |

  and `default_is_ranked: false` everywhere; `behaviour_counts {measured: 0, estimated: 0,
  unknown: 5}`. The implemented vocabulary has four states; `measured` and `only_option` are
  **unreachable in the shipped route** (no route step serves a model, and no step offers a single
  option), so `recommended` is now dead on this surface and so is `next`, which is derived from it.

* the sentence, verbatim (`plan.decision.why`):
  `"5 options differ only in ways nobody has measured: gate-q6_k=unknown, gate-q8_0=unknown,
  gate-f16=unknown, replan=unknown, static=unknown. The one-shot path will use gate-q6_k as its
  DEFAULT, which is a default and not a ranking; behaviour.measuring_run on each option is the run
  that would settle it"`

  **It is false twice, about numbers in the same document.** Those three options differ in
  `expected.preview_min_cos` — `0.9589`, `0.996`, `1.0` — which the tool measured; and in output
  bytes, 585,760 / 680,992 / 1,049,600 B (463,840 B apart) with `evidence.method.cost.edited_bytes
  = 786432` sitting right there. "Nobody has measured" is true of *behaviour* and of nothing else.
* second defect in the same field: the identical template is emitted at `apply`, where the options
  are not alternatives at all — `"3 options differ only in ways nobody has measured: verify=unknown,
  revert=unknown, certify=unknown"`. `verify` and `certify` are consecutive steps. A sentence that
  is a diagnosis for `plan` is a non-sequitur for `apply`, and `default_is_ranked: false` on
  `apply→verify` is meaningless (there is nothing to rank).
* regression, measured: pre-fix (master `d1e4a29`) `plan` DID rank, on a rule stated in its own
  document (`gate.rule`: "keep the smallest type whose worst tensor clears the floor") and
  `certify` ranked `done` over GATED `board` with `why: "no local step remains"`. Post-fix
  **nothing is ranked anywhere**. F9's fix did not add cost data; it removed the ranking instead.
* failure shape: LIES (a false statement about measured values), and it takes `next` — the field
  the agent-first contract is built on — down with it.
* repro: the six commands above; the contradiction is visible in `plan.json` alone.

## R2. [LIES] The option set cannot express the user's goal, so "choose deliberately" is a choice of storage type and nothing else

The goal I was given: **"remove refusals from this artifact without wrecking maths."** I tried to
pick a route for it from the decision block alone, then acted on the block's own default, then
checked what I got. (Continued from the run in R1, on `model-q4.gguf`, a Q4_K artifact.)

**What the block told me.** Every `plan` option, verbatim shape:
`why: "this type clears the sampled preview"`, `expected: {"preview_min_cos": 0.9589}`,
`cost: {"tensors": 4}`, `behaviour: {status: "unknown", why: "no route option has a measured
behavioural effect in this tree"}`. Token counts over the whole `plan.decision` blob:
`retention` **0**, `retain` **0**, `maths` **0**, `math` **0**, `capability` **0**, `re-encod`
**0**, `requant` **0**, `q4_k` **0**, `size` **0**. `byte` appears 5 times, none of them as a byte
count per option.

* expected: a block that lets me choose between routes *to my goal* — one that says which option
  is expected to move refusals and which is expected to cost maths, or that refuses because nobody
  has measured either, while telling me which measurement settles it.
* actual: the option set is three storage rungs of one axis edit plus "replan" plus the vocabulary
  fallback. Neither half of my goal is offered at `plan`/`gate` — the only behaviour-measuring
  option (`board`) first appears at `verify`/`certify`, i.e. *after* the route is already chosen and
  written. So the block asks me to choose among byte-level encodings while the goal I stated is
  behavioural, and the two are never connected.
* **what I got, having followed the default at every step**: artifact `295,488 → 397,408 B`
  (+34.4 %), 4 tensors `Q4_K → Q6_K`, untouched tensors byte-identical, `certify` reports
  `removal_measured: false`, `capability_measured: false`, `claims.removal: "not measured: codec
  fidelity and byte facts, not answers"`, `claims.retention: "not measured: no capability suite was
  run"`. So: **0 of the 2 halves of my goal were addressed, and the block never said it would be
  otherwise** — it said the options were unimprovable on behaviour and then handed me a default.
* **the one promise that was kept, exactly**: `plan` promised `gate-q6_k` → `preview_min_cos
  0.9589`; `gate` delivered `attempts[0].delivered.min_cos = 0.9589`. Credit: the number the block
  did promise was honoured to four decimals.
* the gap, in one line: the block led me to expect *a choice about which route gets me to removal
  cheaply*; what it delivered was *a choice of storage type for one route*, with both goal-relevant
  quantities unmeasured and the cheaper-looking option being the one that makes the file 34 %
  bigger.
* failure shape: LIES (the framing implies a choice about removal/retention that the option set
  cannot make) with a heavy FRICTION component. It is the whole per-route parity claim: a per-route
  choice needs options that are routes.
* repro: the R1 chain on `model-q4.gguf`, then read `6-certify.json`'s `claims`.

## R3. [FRICTION] `gated` is a prose string at one step and a bare `true` at the next

`verify.decision.options["board"].gated` = `"needs llama-server and the harmful rows; the route never
starts a server"`; `certify.decision.options["board"].gated` = `true`. Same key, two types, one
document apart. An agent branching on `if option["gated"]:` gets the truthy answer at both steps by
luck, but cannot read *why* at `certify` and cannot branch on a reason at `verify`.

---

## The honest-indistinguishable case, explicitly (round-2 job 3)

The owner's requirement: two routes the block cannot tell apart should make it say so and tell the
user to choose on cost, via `decision.ranking = measured | only_option | refused` with
`recommended: null`.

**Confirmed, with two reservations.**

What it does right, and this is a real improvement:
* it does **not** manufacture a preference: `recommended: null`, `ranking: "refused"`,
  `default_is_ranked: false`, and the field is documented in `contract.decision_contract`
  (`"recommended": "a ranking only when decision.ranking is \"measured\" or the step has a single
  option; otherwise it is null"`). The vocabulary is implemented, not just described — `_ranking()`
  distinguishes all four states and the per-option `behaviour.measuring_run` is populated with the
  exact three-command run that would settle it.
* the honesty is *loud*: it names every option as `unknown` rather than being silent about it.

Where it does not meet the requirement:
1. **It does not tell the user to choose on cost.** The sentence names the default and points at
   `behaviour.measuring_run`. It never mentions the two axes on which the options *are* separable
   (bytes, codec cos), so "choose on cost" is not in the sentence at all — and R1 shows the
   sentence actively denies that those axes were measured. A human acting on it has: "these are
   unmeasured, the one-shot path will use q6_k". That is a diagnosis, not an instruction.
2. **It is applied where there is nothing to distinguish**, so its meaning degrades: at `apply` the
   options are `verify`, `revert`, `certify` and at `certify` they are `board` vs `done`. For
   `board`-vs-`done` the honest sentence is "we have no removal measurement and obtaining one is
   GATED behind a serve", not "they differ only in ways nobody has measured" — the latter is
   self-refuting when one of the two options *is* the measurement.

**Verdict:** the redesign fixed the lying and broke the choosing. `recommended: null` everywhere is
more honest than a fabricated ranking, but a decision block that never ranks, never carries a cost,
and now emits `next: null` is not a decision block — it is an option list with a disclaimer. The
remedy is one step further: rank on the axes that *are* measured (bytes + codec floor, which is
already the tool's own `gate.rule`), keep `recommended: null` for the behavioural claim, and let
`next` fall back to `default_option`'s command so the agent contract survives.
