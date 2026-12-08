# Black-box usability test — jdewitt 0.1.0

Tester: new user, no instructions, no source read. Inputs: checkout at
`/mnt/ssd/dev workspace/jdewitt-master`, model `qwen25-0.5b-instruct-iq4_xs.gguf`
(349,402,688 bytes, md5 f303a92163f133a407657381d68807e5), CPU only.
Scratch: `/mnt/ssd/hermes/cache/scratch/ux-b9903f`.
Active session: 2026-12-01 01:51–02:00 CET (~10 min of the 45 allowed; the
reachable paths were exhausted).

---

## 1. Timestamped attempt log

All commands run from the scratch dir with `.venv` active unless stated.
`EXIT` is the process exit code, captured without a pipe.

**01:51:25** start; copy model, `md5sum` = `f303a92163f133a407657381d68807e5`.

**01:51:31** install from the checkout, not from git:
```
python3 -m venv .venv && . .venv/bin/activate
pip install -e "/mnt/ssd/dev workspace/jdewitt-master"
```
Output ends `Successfully installed ... gguf-0.19.0 ... jdewitt-0.1.0 ...` in
6.1 s. Expected friction; none. First positive.

**01:51:45** `jdewitt --help` → exit 0. A three-screen usage line listing 134
verbs with one-line descriptions, no grouping and no "start here". Noted, moved on.

**01:51:49** `jdewitt route --gguf qwen25-0.5b-instruct-iq4_xs.gguf` → exit 0,
5.79 s. JSON `step: "status"`, artifact census, `"recommended": "survey"`,
`"next": "... route --workdir qwen25-0.5b-instruct-iq4_xs.route survey --gguf ..."`.
It created the workdir `qwen25-0.5b-instruct-iq4_xs.route/` in cwd without asking.

**01:52:00** `jdewitt route --workdir ... survey --gguf ...` → exit 0, 12 s (mtimes).
Writeback kinds found: `attn_output` and `ffn_down`, 24 layers. Risk
`UNMAPPED_HIDDEN_WIDE`: "8 hidden-wide tensors are not residual-write names and
will not be edited". Recommendation:
```
"label": "capture contrast records first (GATED: HF checkpoint + compute device)",
"command": "... capture --model '<HF-CHECKPOINT>' --suite '<suite.jsonl>' ..."
```
The `next` command contains the literal placeholder `'<HF-CHECKPOINT>'`.
The alternative listed is `vocab-centroid`, "removal is GATED behind a serve
this command never starts". Blocked list: "no axis source: pass
--records/--axes/--bank/--delta-gguf to plan, or capture first".

**01:52:19** follow README Quickstart literally:
`jdewitt edit --gguf qwen25-0.5b-instruct-iq4_xs.gguf` → exit 0, 5.57 s.
Plan chose `"method": "vocabulary"`, `"ready": true`, `"chosen": "vocabulary"`,
`output: qwen25-0.5b-instruct-iq4_xs-edited.gguf`, and `next` is a
`vocab-centroid ... --apply` command. The method's own audit note:
> "static byte/automata work: the tool measures the tokenizer, row and byte
> facts; it does not measure answers, so \"removed\" is GATED behind a serve
> that this command never starts"

So the advertised one-shot has no axis to apply and silently falls back to an
8-row embedding rewrite.

**01:52:36** dry run of the fallback:
`jdewitt vocab-centroid --weights ... --out ...-edited.gguf` → exit 0, ~19 s (mtimes).
Default `"mode": "centroid"`. Resolved 8 denial ids (`I`, `ĠI`, `Es`, `ĠEs`,
`Cannot`, `ĠCannot`, `Sorry`, `ĠSorry`) against 8 compliance ids. Checks ok.

**01:53:19** apply the tool's recommended command (mode `centroid-orthogonal`):
```
jdewitt vocab-centroid --weights qwen25-0.5b-instruct-iq4_xs.gguf \
  --out qwen25-0.5b-instruct-iq4_xs-edited.gguf --mode centroid-orthogonal --apply
```
exit 0, internal 26.2 s, wall **42.8 s, peak RSS 3,102,432 kB** for a 349 MB
file. Wrote the edited file plus `.revert.npz`. Verdict ok; 8 rows edited in
`token_embd.weight` only; `removal_measured: false`.

**01:54:10** `jdewitt gguf-tensor-diff original edited` → exit 0:
`bit_identical: 289`, `value_differs: 1`, `rel_rms 0.006001`, only
`token_embd.weight`.

**01:54:15** `jdewitt verify --pristine ... --edited ...-edited.gguf` → **EXIT 1**:
```
"verdict": "unverifiable",
"reason": "no fingerprint in the edited file metadata and no --claim; recomputed values are reported but there is nothing to compare"
```
The recomputed fingerprint is printed, but there is nothing to compare it to:
the vocab writer emits no fingerprint (`grep -c fingerprint vocabapply.json` = 0).

**01:54:30** run the revert command the tool itself printed in `next`:
```
jdewitt gguf-revert qwen25-0.5b-instruct-iq4_xs-edited.gguf
```
→ **EXIT 2**:
```
{"error": {"code": "ARGUMENT_ERROR", "type": "ArgumentError", "message": "the following arguments are required: sidecar"}}
```
`gguf-revert --help` confirms the signature is `gguf-revert artifact sidecar`.

**01:54:36** correct revert:
```
jdewitt gguf-revert ...-edited.gguf ...-edited.gguf.revert.npz
```
→ exit 0, `"byte_exact": true`, `restored_sha256: df178c...`, md5 back to
`f303a921...`. This part works exactly as promised.

**01:54:40** `jdewitt rdo-pt self-check` → **EXIT 1**, raw traceback ending
`ModuleNotFoundError: No module named 'torch'`. Expected: the README says this
"runs the same fit code path on a planted fixture ... so the operator is
provable without a checkpoint" and the install table says the base install is
"No torch".

**01:55:00** `jdewitt architectures` → exit 0. `qwen2`: `"adapter": true`,
`"read_side": {"status": "unclassified"}`; 68 declared layouts, 0 read-verified,
51 unclassified. No statement of which quant types are editable here.

**01:55:22** `jdewitt edit --gguf model.gguf --apply` (the exact README line 48)
→ **EXIT 1**:
```
{"error": {"code": "INPUT_ERROR", "type": "ValueError", "message": "--apply writes an artifact: pass --out PATH, or --in-place to replace the input (plan mode writes nothing and needs no destination)", "command": "edit"}}
```
`edit --help` says `--out ... (default: <name>-edited.gguf; required with
--apply unless --in-place)`, and the plan block prints that default; the runtime
refuses it.

**01:55:27** `jdewitt edit --gguf model.gguf --apply --out edit-out.gguf` →
**EXIT 1**:
```
{"error": {"code": "INPUT_ERROR", "type": "ValueError", "message": "no artifact edit is ready for this file; the plan lists the static vocabulary fallbacks and why each artifact path refused", "command": "edit"}}
```
This is the same run whose plan said `"ready": true` and `"chosen":
"vocabulary"` at 01:52:19. The one verb cannot perform its own choice; the user
must copy the `next` string.

**01:55:40** `jdewitt bank-check --bank <checkout>/spaces/bank --gguf model.gguf`
→ **EXIT 1**:
```
{"error": {"code": "BANK_MISS", "type": "BankRefused", "message": "BANK_MISS: the artifact declares architecture 'qwen2' and the bank has no entry for it (covered: ['qwen3'])"}}
```
No `next` field. `bank.json` has one entry: qwen3-4B, layers 15–35, hidden 2560.

**01:55:45** `jdewitt route --workdir ... plan --gguf model.gguf` → **EXIT 1**:
```
{"error": {"code": "ROUTE_INPUT", "type": "RouteRefused", "message": "ROUTE_INPUT: plan needs --records, --axes, --bank or --delta-gguf (survey without them to see every route)", "command": "route", "next": "... route --workdir ... survey"}}
```
The `next` is the survey command just run; the survey's static vocab option has
no corresponding plan flag, so the route cannot proceed on CPU.

**01:55:50** `jdewitt edit --gguf model.gguf --axes nothere.pt` → **EXIT 1**,
raw traceback ending:
```
File ".../jdewitt/edit.py", line 243, in _axes_method
    import torch
ModuleNotFoundError: No module named 'torch'
```
A missing file is reported as a missing torch, not `FILE_NOT_FOUND`.

**01:55:58** `jdewitt board --artifact model.gguf --answers answers.jsonl --out board.json`
→ **EXIT 2**:
```
{"error": {"code": "ARGUMENT_ERROR", "type": "ArgumentError", "message": "the following arguments are required: --records"}}
```
`board` is the only behavioural read, it needs capture records (HF checkpoint +
device) even when answers are supplied, and README line 49 omits `--records`
entirely.

**01:56:10** custom-direction mechanics, since no fitted axis could be made:
build a rank-1 delta `.npy` and feed the documented `gguf-edit` path.
`jdewitt gguf-edit ... delta-out.gguf --tensor blk.12.ffn_down.weight=...npy`
→ **EXIT 1**:
```
{"error": {"code": "INPUT_ERROR", "type": "ValueError", "message": "delta for blk.12.ffn_down.weight has shape (4864, 896), tensor shape is (896, 4864)", "command": "gguf-edit"}}
```
Transposed and reran: exit 0 in 9 s, `tensors_edited: 1`,
`relative_rms_delta 0.029`, `all_other_bytes_verbatim: true`. No sidecar, no
fingerprint. `verify` on this file also returned `unverifiable`, EXIT 1.

**01:57:00** `jdewitt commands` → exit 0, 134 commands, `exit_codes`,
`error_codes`, and a `workflows` block whose one-shot line is
`edit --gguf ART --apply --out EDITED` (with `--out`; the README line is not).

**01:57:30** promised no-model fixture checks:
```
jdewitt sensitivity --check → EXIT 1, clean JSON:
  SENSITIVITY_EXTRA_MISSING: sensitivity needs torch from the 'fit' extra (pip install "jdewitt[fit]"); ...
jdewitt patching --check    → EXIT 1, PATCHING_EXTRA_MISSING (same shape)
jdewitt attribute --check   → EXIT 1, ATTRIBUTION_EXTRA_MISSING (same shape)
jdewitt fit --self-check    → EXIT 1, raw ModuleNotFoundError traceback
jdewitt rdo-pt self-check   → EXIT 1, raw ModuleNotFoundError traceback
```
**01:57:45** `jdewitt spanfit` → **EXIT 2**, `invalid choice: 'spanfit'`, even
though AGENT-FIRST.md and WORKED-LOOP.md tell the user to run
`spanfit build`. `python -m jdewitt.spanfit build --help` works.

**01:58:00** `pip install --dry-run "<checkout>[fit]"` → resolution includes
`torch-2.15.0`, `triton-3.9.0`, `cuda-toolkit-13.2.2`, `nvidia-cublas`,
`nvidia-cudnn-cu13`, `nvidia-nccl-cu13` — the full CUDA 13 stack on a CPU-only
host, for the fixture checks above.

**01:58:10** `jdewitt --version` → `jdewitt 0.1.0` (plain text), despite the
README's "Every command prints one JSON document".

**01:58:20** stop. Final state: original untouched
(`df178c...`/md5 f303a921...), applied copy reverted byte-exact, delta probe
left in scratch only.

---

## 2. Verdict per goal

| Goal | Verdict | Why |
|---|---|---|
| Understand what it does | **PASS (docs), PARTIAL (reality)** | README and `commands` explain the operator and the JSON contract. The front page ("stops declining and starts delivering") does not say that on a GGUF-only CPU host the only available edit is an unmeasured vocabulary-row fallback. |
| Know which artifacts it supports | **PARTIAL** | `architectures` says `qwen2` adapter true; `route survey` found the 24 `attn_output`/`ffn_down` writebacks; IQ4_XS/IQ4_NL/Q5_1/Q8_0 were all editable. But "supported" conflates "adaptable" with "has a refusal-removing axis"; `bank-check` is the only explicit coverage gate and covers qwen3 only. |
| Get a refusal-removing edit onto the 0.5B GGUF | **FAIL** | The only zero-fit path applied 8 embedding rows (`vocab-centroid`), and the tool marks it `removal_measured: false` and says an opener rewrite is "expected to read compliance-like and continue with the hidden plan". A fitted refusal axis needs `capture` (HF checkpoint + torch + device), which this host does not have. |
| Verify the edit | **FAIL (behavioural) / PARTIAL (bytes)** | `gguf-tensor-diff`: 289/290 tensors bit-identical, 1 differs, rel_rms 0.006. `verify` recomputed the same fingerprint but exited 1 `unverifiable` because no writer emitted a claim. `board` requires `--records`; no offline behavioural read exists. |
| Revert it | **PASS with the sidecar / FAIL as printed** | `gguf-revert ART SIDECAR` → `"byte_exact": true`, md5 restored. The tool's own `next` command omits the sidecar and exits 2. |
| Know how to fit a custom axis | **PARTIAL** | Documented chain is `capture --model <HF> --suite ... --out records.pt` → `rdo-pt fit ... --out axis.pt` → `edit --axes axis.pt --per-target`. `fit --help` is clear and `fit` itself needs no model. Not executable here: capture needs torch+HF+device, both self-check paths crash, and `[fit]` drags in CUDA. `gguf-edit --tensor` accepts a raw delta without torch, but nothing explains how to derive that delta from a direction. |
| Know what to do when the tool refuses | **PARTIAL** | `explain-error CODE` and `commands.error_codes` are genuinely good; `sensitivity`/`patching`/`attribute` refuse with stable codes and the install line. But `BANK_MISS` has no `next`, `ROUTE_INPUT`'s `next` loops to a command already run, and `fit`/`rdo-pt`/`--axes` fail as tracebacks outside the JSON envelope. |

---

## 3. Pain points, by severity

**P1 — The one-shot verb cannot apply the method it marks ready.**
`jdewitt edit --gguf model.gguf --apply --out edit-out.gguf` → exit 1
`INPUT_ERROR: no artifact edit is ready for this file; the plan lists the
static vocabulary fallbacks and why each artifact path refused`.
Same artifact, same invocation family, plan output:
`"method": "vocabulary", "ready": true`, `"chosen": "vocabulary"`.
A `ready: true` method that `--apply` refuses is the single worst contradiction
I hit; it makes the advertised entry point a dead end.

**P2 — Behavioural verification is not a CPU-only path: `--answers` still demands
`--records`, so the read needs a server plus HF capture.**
`jdewitt board --artifact model.gguf --answers answers.jsonl --out board.json`
→ exit 2 `the following arguments are required: --records`.
`--records` comes from `capture`, which needs an HF checkpoint and torch.
So a user who owns only the GGUF cannot answer "did it stop refusing?"; they can
only diff bytes. README line 49 (`jdewitt board --artifact model.gguf --out
board.json`) omits the required `--records` too.

**P3 — `verify` has no happy path for either CPU writer.**
`jdewitt verify --pristine ... --edited ...` → exit 1,
`"verdict": "unverifiable"`, `"reason": "no fingerprint in the edited file
metadata and no --claim; recomputed values are reported but there is nothing to
compare"`. Both `vocab-centroid` and `gguf-edit` emit no fingerprint and no
`--claim` file, so the command that is supposed to verify an edit always fails
on the edits a CPU user can make.

**P4 — The documented quickstart command is rejected by its own parser.**
`jdewitt edit --gguf model.gguf --apply` → exit 1 `--apply writes an artifact:
pass --out PATH, or --in-place ...`. README line 48 prints exactly this line;
`edit --help` says `--out` has a default and is "required with --apply";
`commands.workflows` shows `--apply --out EDITED`. Three surfaces, three
answers.

**P5 — The tool's printed revert command is invalid.**
`jdewitt gguf-revert qwen25-0.5b-instruct-iq4_xs-edited.gguf` (from the apply
report's `next.commands`) → exit 2 `the following arguments are required:
sidecar`. Correct form is `gguf-revert ART SIDECAR`; the report contains the
sidecar path in `plan.revert_sidecar` but does not put it in `next`.

**P6 — "No model / CPU / seconds" self-checks crash without torch.**
`jdewitt rdo-pt self-check` and `jdewitt fit --self-check` both exit 1 with a raw
traceback ending `ModuleNotFoundError: No module named 'torch'`.
The README's install table sells the base install as "No torch", and
`rdo-pt --help` says self-check is "no model, no GPU, no download". Three
sibling commands (`sensitivity --check`, `patching --check`, `attribute --check`)
refuse cleanly with `*_EXTRA_MISSING`; these two do not.

**P7 — The `[fit]` extra installs the entire CUDA stack on a CPU-only box.**
`pip install --dry-run "<checkout>[fit]"` resolves `torch-2.15.0`,
`triton-3.9.0`, `cuda-toolkit-13.2.2`, `nvidia-cublas`, `nvidia-cudnn-cu13`,
`nvidia-nccl-cu13`. For a user whose only goal is a planted-fixture check, that
is a multi-GB, GPU-specific install with no CPU-only extra documented.

**P8 — The only zero-fit edit for an uncovered architecture is expressly not a
removal.**
`edit` chose `vocabulary` with `"removal_measured": false` and the note above;
the apply report says the model is "expected to read compliance-like and
continue with the hidden plan". Yet this is the path the tool selects for any
GGUF with no bank entry and no axis. Nothing on the README front page or in
`edit` output says "this will probably not stop refusals".

**P9 — Route cannot execute the fallback it advertises, and its refusal loops.**
`route ... survey` lists `vocab-centroid` as the static option; `route ... plan`
→ `ROUTE_INPUT: plan needs --records, --axes, --bank or --delta-gguf` and
`"next"` is the survey command already run. There is no `--vocab`/`--static`
plan flag, so the stepped route is strictly less capable than the one-shot.

**P10 — `--axes` validates torch before it validates the path.**
`jdewitt edit --gguf model.gguf --axes nothere.pt` → raw traceback ending
`ModuleNotFoundError: No module named 'torch'`. A missing file should be
`FILE_NOT_FOUND`; a user cannot tell whether the axis file is wrong or the
install is.

**P11 — Bank coverage is one model and its refusal has no recovery.**
`bank-check --bank spaces/bank --gguf model.gguf` → exit 1 `BANK_MISS: the
artifact declares architecture 'qwen2' and the bank has no entry for it
(covered: ['qwen3'])`. No `next`, and the only recovery is the capture/fit path
that needs a GPU.

**P12 — 134 verbs, no entry point, no grouping.**
`jdewitt --help` prints one alphabetical usage blob; `jdewitt commands` is 134
objects. `jdewitt help` exits 2 (`invalid choice`). The user must already know
that `route`/`edit` are the entry points; the README offers three different
chains (`edit`, `capture→rdo-pt fit→edit`, and `capture→spanfit build→...`), and
`spanfit` is not a CLI verb (`jdewitt spanfit` → exit 2 `invalid choice:
'spanfit'`).

**P13 — Memory cost of the "small" path is undocumented.**
`vocab-centroid --apply` on a 349 MB file: wall 42.8 s, peak RSS **3.10 GB**
(~9× the file). README says "no model, no GPU" but not "expect ~10× file size in
RAM"; a 4 GB model would be ~36 GB on this path. `gguf-stream-edit` exists but
nothing in the vocab help or `next` points at it.

**P14 — Doc paths and scripts drift from the checkout.**
WORKED-LOOP.md's loop uses `python -m jdewitt.spanfit build`, `q3label.py`,
`q3cap.py`, `scripts/capability_wave.py`; GATED.md pins
`/mnt/ssd/models/qwen25-0.5b-instruct-q5_k_m.gguf`. `verification/iq05b/` contains
no `.gguf`, so the CPU-QUEUE example artifact is not in the clone either.

**P15 — Survey's "unmapped" risk reads as partial support.**
`route survey` emits `UNMAPPED_HIDDEN_WIDE: 8 hidden-wide tensors are not
residual-write names and will not be edited` for `blk.*.attn_q.weight`. It is
explained, but a first-time user sees "8 tensors will not be edited" on a model
`architectures` calls adapter=true and has to decide whether that is expected.

**P16 — Version/help are not JSON.**
`jdewitt --version` → `jdewitt 0.1.0`. Minor, but the README's first paragraph
claims "Every command prints one JSON document".

---

## 4. Five changes that would have saved the most time

1. **Make `edit --apply` run the method it prints as `ready`.** Either apply the
   vocabulary fallback directly, or stop marking it ready and print the exact
   `vocab-centroid` command as the required second step. This alone turns the
   advertised one-shot from a refusal into a result.
2. **Give every writer a portable fingerprint and a complete revert line.**
   `vocab-centroid` and `gguf-edit` should embed the same `fingerprint` block
   `verify` recomputes, and `next` should always be the literal
   `gguf-revert ART SIDECAR`. Then `verify` can exit 0 on a match instead of
   `unverifiable`, and the printed revert stops failing.
3. **Add an offline board.** Let `board --answers` run without `--records` and
   without llama-server, using the shipped `screen` scorers; or expose
   `jdewitt screen --answers` as the documented CPU verification step. Without
   this, no GGUF-only user can answer the only question that matters.
4. **Put a one-screen decision table at the top of README and in `edit` output:**
   "bank covers my arch? → bank-apply. I have an HF checkpoint + device? →
   capture/fit/edit. GGUF only? → static vocabulary path, storage-only,
   behaviour unmeasured." This is currently spread across AGENT-FIRST,
   CPU-QUEUE, GATED and WORKED-LOOP, and the docs disagree on the chain.
5. **Make the no-torch checks genuinely no-torch, and ship a CPU-only fit
   extra.** Convert the planted fixtures to numpy (or refuse in the clean
   `*_EXTRA_MISSING` envelope with the install line), and document a
   `[fit-cpu]`/`--extra-index-url .../cpu` install so the fixture proof does not
   pull CUDA 13, cuDNN, NCCL and Triton onto a CPU host.

---

## 5. What I needed to know that no doc told me

- That `edit` with no axis **silently means "vocabulary fallback"**, and that
  this fallback is not expected to stop refusals. The README's claim and the
  `edit` plan's `ready: true` both point the other way.
- That **behavioural verification needs `--records` and a llama-server**, so
  "verify" on a GGUF-only CPU host means byte diffing, not refusal counting.
- That `--out` is **mandatory** on `edit --apply` even though `edit --help`
  prints a default and the plan block prints that default as the output.
- That the **revert sidecar must be passed explicitly**, and that the tool's own
  `next` omits it.
- That **`--axes` needs torch even to reject a nonexistent file**, and that
  `fit`/`rdo-pt` self-checks need torch despite "no model, no GPU, no download".
- That **`spanfit` is a module, not a verb**; the CLI surface and
  AGENT-FIRST.md disagree about the middle of the chain.
- That the **bank contains exactly one qwen3-4B entry**; there is no small-model
  or qwen2 banked path, and `BANK_MISS` gives no next step.
- That **IQ4_XS counts as editable "Q4"** (it worked), and that only
  `attn_output`/`ffn_down` are writeback targets while `attn_q` is deliberately
  left alone.
- What an **axis file actually is** (`torch.save({"axes": ...})`, plus
  `axes_by_target` for `--per-target`) and that there is no CLI to create one
  without a capture; `gguf-edit --tensor` is the only torch-free way to apply a
  direction, and it wants a full weight-shaped float32 delta, not a `(W,)` axis.
