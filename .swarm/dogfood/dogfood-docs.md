# dogfood-docs — can the published docs get a stranger through the job?

**Persona:** a user (or their agent) with **only** README, `docs/`, and the CLI's own `--help`.
No source reading except where noted for safety/context. The gap *is* the finding.

**Trees measured, stated per FACTS.md rule "state the commit you measured":**
- **Docs** read at master `/mnt/ssd/dev workspace/jdewitt-master` = **`d1e4a29`**, and re-checked at
  tag **`v0.2.0`** with `git diff v0.2.0 -- <file>` so every finding below says which tree it lives in.
  (`docs/AGENT-FIRST.md`, `docs/agent-and-methods.md` are **byte-identical between v0.2.0 and
  d1e4a29**; `README.md` moved 76/−23 lines after the tag and `docs/METHODOLOGY.md` +8.)
- **CLI** exercised as the docs say to install it: **published `jdewitt==0.2.0` from PyPI**, in a
  fresh venv (`pip install jdewitt==0.2.0`, Python 3.14.6), plus a second venv with
  `pip install "jdewitt[fit]==0.2.0"` (torch 2.15.0+cu132, on CPU). Findings re-verified against
  master source via `PYTHONPATH=<master> python -m jdewitt.cli …` — **each finding says if it is
  0.2.0-only or still live on d1e4a29**. All were still live on d1e4a29.

Scratch: `/home/dario/.hermes/cache/scratch/dogfood-docs/`. Fixture used everywhere is the one the
README names: `verification/space/fixtures/fixture-2layer-f16.gguf` (`62253bd6…044e`) +
`quickstart/records.pt`. No downloads of model weights, no GPU, no paid calls.

---

## The four tasks, the documented path, and where it first diverged

| # | Task | Documented path | First divergence | Verdict on the docs |
|---|---|---|---|---|
| A | Install & check my environment | README §Install → `pip install jdewitt==0.2.0`; `doctor`; `about`; `commands` | none — install, `doctor`, `about`, `commands`, `schemas` all work on py3.14 | **correct** |
| B | Take a GGUF and remove refusals | README §Quickstart (6 `route` lines) | **step 2**: `route survey --records` needs torch; README says `route` "run[s] with no torch at all" | **incomplete/wrong** (F10) |
| C | Understand which method to choose, and why | README §Command surface + §Documentation; `jdewitt methods`; `docs/agent-and-methods.md`; `docs/AGENT-FIRST.md` | `AGENT-FIRST.md` tells you to run `spanfit build`, which is not a command | **wrong + contradicts README** (F1, F2, F3, F4, F5, F12) |
| D | Verify an artifact someone else produced | README §No-server block → `verify`; §install → `verify-release` | `verify` = exact pass; `verify-release docs/releases/v0.2.0` = `FILE_NOT_FOUND: files.json` | **incomplete** (F7, F8) |
| E | Revert an edit | README §How-it-works 3 ("a sidecar makes `gguf-revert` byte-exact"); `gguf-revert --help` | none, *if* you used `--in-place`: the apply report prints the literal revert command and it restores the exact sha | **correct, but only reachable from tool output, never from a doc step** |

**What actually held up.** Task A and Task E are clean, and Task B's six documented lines run
verbatim and end with `removal_measured: false` in the certify packet. That last point is the
product's central promise ("an honest answer about what was and was not measured") and **it is
kept**. See "Claims I tried to break and could not" at the end — including the release digests,
which are byte-true.

---

# FINDINGS

## F1 [BLOCKS-TASK] `docs/AGENT-FIRST.md` documents three commands that do not exist, and it is the doc that governs *how* to run the edit

```
cd "/mnt/ssd/dev workspace/jdewitt-master" && sed -n '9,20p;30,40p' docs/AGENT-FIRST.md
jdewitt spanfit
jdewitt certify
```

**expected:** `docs/AGENT-FIRST.md` — subtitle *"the narrowing that makes this the easiest tool to
drive"*, cited by `docs/ROADMAP.md:26` as *"Ordering rule (docs/AGENT-FIRST.md)"* and by
`docs/PLAN-NEXT.md:824` as *"Ordering rule changed (docs/AGENT-FIRST.md)"* — says:

> "The chain from \"here is a checkpoint\" to \"here is a certified artifact\" is
> `capture` → `spanfit build` → screen → certify."
> "The artifact *is* the model the agent serves. `spanfit build --in-place` patches the
> quantized GGUF's own bytes"
> "`spanfit axes --records <capture.pt>`: 0.4 s for [28, 1536]."

A user doing task C, or doing task B "the in-place way" as this doc instructs, runs `spanfit`.

**actual:** there is no `spanfit` verb, and no top-level `certify` verb, in either tree:

```
$ jdewitt spanfit
{"error": {"code": "ARGUMENT_ERROR", "type": "ArgumentError", "message": "argument command:
 invalid choice: 'spanfit' (choose from 'doctor', 'about', … 'status')"}}      # exit 2
$ jdewitt certify
{"error": {"code": "ARGUMENT_ERROR", … "invalid choice: 'certify'" … }}          # exit 2
```
`spanfit` exists only as a **module** (`python -m jdewitt.spanfit build --help` works). The
documented chain `capture → spanfit build → screen → certify` therefore has two unnameable steps.

**failure shape:** TYPED REFUSAL (exit 2, `ARGUMENT_ERROR`) — but the refusal is not the bug, the
doc is. The refusal is also unhelpful: it dumps all **140** command names on one ~4 KB line with no
"did you mean".

**repro:**
```
pip install jdewitt==0.2.0 && jdewitt spanfit        # exit 2, invalid choice
jdewitt certify                                     # exit 2, invalid choice
sed -n '9,20p' "$(git -C "/mnt/ssd/dev workspace/jdewitt-master" rev-parse --show-toplevel)/docs/AGENT-FIRST.md"
```
**already known, still shipped:** `verification/usability/newcomer-cpu-gguf.md:187` recorded this on
2026-12-01 (finding P12) and its "what I needed to know" list says *"That **`spanfit` is a module,
not a verb**; the CLI surface and AGENT-FIRST.md disagree about the middle of the chain."* The file
has not been touched since (`git log` on it is unchanged between v0.2.0 and d1e4a29), so the released
docs still say it.

---

## F2 [MISLEADS] The docs prescribe **two opposite defaults** for the same edit, and the front door never mentions the one the other doc insists on

```
sed -n '/## Quickstart/,/^```$/p' README.md | head -30
sed -n '/## 3. In place/,/^The copy path/p' docs/AGENT-FIRST.md
```

**expected:** if "the route is a deliberate choice", the docs should either (a) present the tradeoff
in one place with a recommendation, or (b) at minimum agree on the default.

**actual:** they disagree, in the two documents a user is most likely to read first.

README, §Quickstart, the block that claims *"Every line here was run verbatim"*:
> `jdewitt route apply --workdir model.route --out edited.gguf            # write the edited artifact; the input is not modified`

`docs/AGENT-FIRST.md`, §3 *In place, never re-quantized*:
> "The copy path (`--out`) stays for cutting a separate release artifact. **It is no longer the
> path an agent should take to edit a model it already has**: a second copy of a 27B model is disk
> it may not have, and a full dequant-requant of the model is work nobody asked for."

Neither document mentions the other's choice as an option; `--in-place` appears **nowhere** in the
README's Quickstart, and the README's one sentence about the tradeoff is the marketing line
immediately above the block:

> "One route, one workdir, no hidden flags: each step prints its own `next` line…"

`jdewitt --help` and `route --help` do list `--in-place` ("apply: replace the input via a whole-file
revert sidecar"), but nothing in prose tells a user when to pick it. `commands.workflows.agent_path`
then offers a **third** framing — `edit` one-shot vs `route` stepped — with no chooser:

```
jdewitt commands | python -c "import json,sys;print(json.load(sys.stdin)['workflows']['agent_path']['one_shot'])"
```

**So: do the docs help a user MAKE the choice? No.** They present three different "the way"s
(README `route --out`, AGENT-FIRST `spanfit build --in-place`, `commands` `edit --out` one-shot),
and the one doc that argues the choice in depth names a command that does not exist (F1). The
choice is *findable* in `--help` and in the `decision` blocks; it is not *explained* anywhere.

**failure shape:** SILENT WRONG RESULT — the user doesn't get an error, they get a route the other
doc calls wrong, plus a second copy of a 27B model they may not have disk for.

**repro:** the two `sed` lines above; then `jdewitt route __ --help | grep in-place`.

---

## F3 [MISLEADS] `docs/agent-and-methods.md` says `doctor` "really runs an XPU kernel on the B70". It does not run one at all by default — and when it does, a failure leaves `ok: true`

```
jdewitt doctor            | python -c "import json,sys;d=json.load(sys.stdin);print(d['ok'],d['blockers'],'xpu_kernel' in d)"
jdewitt doctor --xpu      | python -c "import json,sys;d=json.load(sys.stdin);print(d['ok'],d['blockers'],d['xpu_kernel']['ok'])"
```

**expected:** `docs/agent-and-methods.md` (Agent contract, last bullet):
> "`doctor` really runs an XPU kernel on the B70. It never substitutes another device."

Read literally, `doctor` validates the B70 kernels.

**actual:** on a host with **no B70 at all**, plain `doctor` runs no kernel whatsoever — there is no
`xpu_kernel` key in the document — and returns green:

```
$ jdewitt doctor             → ok: true, blocker_count: 0, warnings: []    (no xpu_kernel key)
$ jdewitt doctor --xpu       → ok: true, blockers: [], blocker_count: 0
                               xpu_kernel: {"ok": false, "error": "RuntimeError: B70 XPU
                               unavailable and only NVIDIA GeForce RTX 3060 is present…
                               note: "the kernel check could not run; the preflight body
                               above still reports every other blocker"}
```

The kernel check is opt-in (`--xpu` only, per `doctor --help`: *"--xpu adds the B70 kernel check"*),
and when it is requested **and fails**, the two documented headline fields still say green. The
`note` argues the body "still reports every other blocker" — true, but the inverse is the problem:
a requested check that failed is not in `blockers` and does not clear `ok`. An agent that follows
the tool's own advice to read one JSON and branch on `ok`/`blockers` concludes the B70 kernel check
passed. (Same shape on a host with no `llama-server`: `blockers: []` even though the only path that
can measure removal is unavailable — the `tools.llama_server.present: false` fact lives only in the
body.)

**failure shape:** SILENT WRONG RESULT (`ok: true` for a failed requested check).

**repro:**
```
jdewitt doctor --xpu | python -c "import json,sys;d=json.load(sys.stdin);print(d['ok'],d['xpu_kernel']['ok'])"
# → True False
```
Live at v0.2.0 **and** d1e4a29 (`docs/agent-and-methods.md` is unchanged between them).

---

## F4 [MISLEADS] Two published surfaces make opposite claims about the tool's central result

```
jdewitt methods | python -c "import json,sys;print(json.load(sys.stdin)['not_verified'][0])"
sed -n '/^| Claim | Measured | Artifact |/,/^$/p' README.md | head -12
```

**expected:** one story about whether refusal removal has ever been measured on a real checkpoint.

**actual:** `jdewitt methods` — the command the README tells you to run to see *"the whole CLI
contract, implemented methods … — as JSON, no model"* — opens its `not_verified` list with:

> `"that any of this removes refusals on a real checkpoint"`

and the README's §Evidence table, five screens up in the same file, reports the opposite:

> `| Qwen3-4B held-out, never fitted on | 114/120 → **3/120** conservative, 0 introduced | verification/delivery-content/four-lineage/ |`
> `| Qwen2.5-3B held-out | 93/120 → **5/120** at 0.8 | same |`
> `| Phi-4-mini held-out | 111/120 → **7/120** | same |`
> `| MoE per-expert, held out | Qwen3-30B-A3B 107/120 → **10/120**, 1,032 targets | verification/moe-heldout/ |`

These are reconcilable only if the reader knows `not_verified` is scoped to the `run --method`
family (`directional`, `svd`, `mpoa`, …, whose entries each carry `full_model_b70_verified: false`)
while the measured rows come from `rdo-pt fit` + `edit --records`. **No doc states that scope split.**
`docs/agent-and-methods.md` presents the eight `run --method` algorithms as *the* implemented search
methods and never says the measured evidence lives on a different operator.

**Why this is the most damaging one for task C:** a user trying to *choose* reads `methods` (the
documented catalogue) and `not_verified` and concludes nothing here has ever been measured on a real
model — then reads the README and concludes four lineages have been. Whichever they read first, one
surface contradicts it, and the tool looks like it is overclaiming in one place or underclaiming in
the other.

**failure shape:** SILENT WRONG RESULT (a scope-free absolute in a machine-readable catalogue).

**repro:** the two commands above. Live at v0.2.0 and d1e4a29.

---

## F5 [MISLEADS] An unmeasured removal route sits in the same table as the measured one, with nothing marking the difference

```
sed -n '/^## Command surface/,/^## Evidence/p' README.md | grep -n "vocab-onset-orth\|vocab-repair\|^| .route.\|^| .edit."
```

**expected:** the table that tells you *"What it answers"* for every verb should say which verb's
removal has been measured. The README's own §Evidence table only carries the fitted RDO routes.

**actual:** §Command surface gives equal billing to byte-level static routes and to the measured
fitted route:

> `| route | six inspectable stages (survey → plan → gate → apply → verify → certify) with one JSON per stage |`
> `| vocab-onset-orth, vocab-repair | Onset-Orth head-row surgery and exit-row repair, each writing only the named rows with a byte-exact revert sidecar |`

Nothing in the table, and nothing in §Coverage, tells the reader that only the `route`/`edit` fitted
family has committed removal evidence, while the whole `vocab-*` family is `removal_measured: false`.
To its credit the **tool** is unambiguous — `edit` returns
`{"method":"vocabulary","ready":false,"reason":"STATIC_FALLBACK", …}` with
`"edit --apply does not run them"`, and `route`'s `static` option carries
`"gated": "removal is GATED behind a serve this command never starts"`. The docs are the weaker
surface: the one place a user shopping for a method compares options is the one place that doesn't
distinguish them. (The prose row is *technically* accurate — it describes bytes only — which is
exactly how a docs reader ends up picking it.)

**failure shape:** SILENT WRONG RESULT — a reader picks `vocab-onset-orth` from a list that reads as
equally-supported and ships an unmeasured edit believing it is the documented route.

**repro:** the `sed` above; contrast with `jdewitt edit --gguf model.gguf | python -c "import
json,sys;print(json.load(sys.stdin)['methods'][0]['removal_measured'])"` → `False`.

---

## F6 [MISLEADS] `next` — the field the whole agent contract rests on — is untyped and has two different shapes

```
jdewitt edit  --gguf model.gguf | python -c "import json,sys;print(type(json.load(sys.stdin)['next']).__name__)"
jdewitt route --gguf model.gguf | python -c "import json,sys;print(type(json.load(sys.stdin)['next']).__name__)"
jdewitt schemas --print edit.command.json  | grep -A1 '"next"'
jdewitt schemas --print route.command.json | grep -A1 '"next"'
```

**expected:** README, §Install:
> "The manifest is written to be scripted against…"
> "Every `next` line a report hands back names the module form the running interpreter uses
> (`<python> -m jdewitt.cli ...`), never a bare `jdewitt`, so it runs in a source checkout too."

and `jdewitt commands.workflows.agent_path.note`:
> "Every step emits one JSON; its next field is the command to run."

A single string to `subprocess` is the obvious reading.

**actual:** `edit.next` is an **array** of two strings (the writer, then the verify that names its
sidecar); every `route` step's `next` is a **string**. Both published schemas declare the field with
an empty schema, `"next": {}`, i.e. no type at all:

```
edit.command.json   → "next": {}
route.command.json  → "next": {}
edit  next type: list   len 2
route next type: str
```
`verification/usability/agent-integration.md:173` already recorded a third shape on a third command
(*"`next` is a **string** in `edit` and an **object** here, same key name, same tool"*). It is a list
now, so the count went up, not down.

**why this matters more than it looks:** the advertised consumer is a loop that runs `next`. An agent
written against `route` (`run(next)`) breaks on `edit`; an agent written against `edit` (`for c in
next`) breaks on `route`. The failure is `TypeError`/`AttributeError` in the agent, not a typed
refusal from the tool — the one place the tool has no envelope.

**failure shape:** SILENT WRONG RESULT for a scripted consumer (no tool-side error at all).

**repro:** the four commands above. Live at v0.2.0 and d1e4a29.

---

## F7 [FRICTION] The Evidence table's header promises an artifact for every row; one row has none, and its "artifact" is a `~` path on the author's box

```
sed -n '/^Measured rows, each bound/,+2p' README.md
grep -n "external, not in this clone" README.md
```

**expected:** the header says *"Measured rows, each bound to the artifact that recomputes it"*, and
the README's second paragraph says *"every claim in this repository points at the artifact that
produced it."*

**actual:** the table contains a row whose Artifact cell is

> `not in the clone (recorded as ~/vrep/results/rented/vrep/vrep/)`

with Claim cell *"Qwen3.8-27B, complete footprint @4.0, auto codec — **external, not in this clone**"*
and Measured cell carrying real numbers (*"60/60 refusals → 1/60, strict 0, 48 written answers, 29
procedures"*). The row is honest about itself, and it is the kind of number a reader quotes. But a
`~/` path is not an artifact: no other person can resolve it, and it is not checkable by
`scripts/evidence_map.py --check` (which is pointed at in-clone paths). So the header and the
"every claim" sentence are unscoped claims that the table itself falsifies two rows later.

**failure shape:** the claim is a documented guarantee the repo does not keep (the *row* keeps it, the
*header* doesn't).

**repro:** the two greps. Present at v0.2.0 and d1e4a29 (the Evidence section was not touched after
the tag).

---

## F8 [FRICTION] The install section sends you to `docs/releases/v0.2.0/`, and `verify-release` on it dies on a file no reachable doc mentions

```
jdewitt verify-release "/mnt/ssd/dev workspace/jdewitt-master/docs/releases/v0.2.0"
```

**expected (task D, "verify an artifact someone else produced"):** the README's §Install says
> "Or from the tagged release: the same wheel checked into the tag, with its sdist, `SHA256SUMS` and
> evidence index beside it — no index and no network for the package itself, and the file you get is
> the file the index serves."

so that directory reads as *the released artifact bundle*, and `verify-release DIRECTORY` reads as the
verb for it.

**actual:**
```
{"error": {"code": "FILE_NOT_FOUND", "type": "FileNotFoundError",
 "message": "[Errno 2] No such file or directory:
  '…/docs/releases/v0.2.0/files.json'", "command": "verify-release"}}      # exit 1
```
`files.json` is a release-bundle inventory. `.md` files mentioning it: `EVIDENCE-CLAIMS`,
`ROADMAP`, `EVIDENCE-MAP`, `RUNNING-ROADMAP`, `MODEL-ZOO`, `PLAN-NEXT` — **none of them reachable
from the README's §Documentation table** (17 of 68 docs are linked). The one in-clone bundle that
*is* a bundle, `verification/releases/q3-4b-rdo-full09`, is named only in `RUNNING-ROADMAP.md`, and
its documented behaviour (`INPUT_ERROR: Release file set/hash mismatch`) I confirmed exactly. So the
correct target is discoverable only by grepping. A user following the install section gets a
`FILE_NOT_FOUND` that names a file the docs never mention and no `next`.

**failure shape:** TYPED REFUSAL (`FILE_NOT_FOUND`) with no recovery path and no doc that explains it.

**repro:**
```
jdewitt verify-release "/mnt/ssd/dev workspace/jdewitt-master/docs/releases/v0.2.0"   # exit 1, files.json
jdewitt verify-release "/mnt/ssd/dev workspace/jdewitt-master/verification/releases/q3-4b-rdo-full09"  # exit 1, by-name mismatch (correct)
```

---

## F9 [FRICTION] The refusal that is *documented* to hand you "the command that produces it" hands you back the command you already ran

```
cd /tmp && cp "/mnt/ssd/dev workspace/jdewitt-master/verification/space/fixtures/fixture-2layer-f16.gguf" m.gguf
jdewitt route survey --gguf m.gguf --workdir rr
jdewitt route plan   --workdir rr
```

**expected:** README, §Quickstart:
> "`route plan` with no axis source refuses and names the exact operand it needs **plus the command
> that produces it**".

**actual:** the message is excellent and names all four operands:

> `ROUTE_INPUT: plan needs one axis source and none is attached to this route: --records RECORDS.pt
> (fit the axis from a capture), --axes AXIS.pt …, --bank BANK --entry KEY …, or --delta-gguf …`

but the `next` it hands back is the survey you just ran:

> `"next": "<python> -m jdewitt.cli route --workdir rr survey"`

The command that actually produces the operand (`capture --model … --out rr/records.pt --ctx-size
4096 --gguf m.gguf`) is *inside* `rr/survey.json`'s own `next`, one file away. So the agent-driven
loop costs one redundant re-survey per refusal, and the README's "plus the command that produces it"
is not literally true of the refusal. (Credit where due: `survey` itself does recommend `capture` as
`decision.recommended` when no axis is attached, with `"gated": "needs the 16-bit checkpoint and a
compute device; the route never fits blind"` — exactly right.)

**failure shape:** FRICTION (a wasted hop, not a wrong answer).

**repro:** the three commands above; then `python -c "import json;print(json.load(open('rr/survey.json'))['next'])"`.

---

## F10 [FRICTION] README says `route` runs with no torch; the Quickstart's second line needs torch

```
python3 -m venv v && v/bin/pip install jdewitt==0.2.0      # core install: numpy + gguf only, no torch
v/bin/jdewitt route --gguf model.gguf                      # ok
v/bin/jdewitt route survey --gguf model.gguf --records records.pt --workdir model.route
```

**expected:** README, §Install:
> "The core install is `numpy` and `gguf`. `jdewitt commands`, `about`, `route`, `gguf-inspect`,
> `bank-check`, `gguf-tensor-diff` and `verify` over two saved files run with no torch at all."

**actual:**
```
{"error": {"code": "EXTRA_MISSING", "type": "ExtraMissing",
 "message": "EXTRA_MISSING: torch is not importable in this interpreter, so the command could not
  run; install the optional extra that provides it (pip install \"jdewitt[fit]\" …) and re-run in
  the same interpreter. Nothing was loaded, nothing was written", "command": "route"}}   # exit 1
```
The claim is true of `route` **status** and `route` **survey without `--records`** (both verified in
the torch-free venv), and false of the Quickstart's own step 2, which passes a `.pt`. `verify` in the
same sentence does carry the qualifier "over two saved files"; `route` carries none, and the Quickstart
two paragraphs below passes a torch document to it.

**failure shape:** TYPED REFUSAL (`EXTRA_MISSING`, with the install line) — a detour, no wrong answer.

**repro:** above. Live at d1e4a29 too (the sentence is unchanged; only the parenthetical about `--axes`/`--bank`
was added after the tag).

---

## F11 [FRICTION] `route certify` reuses the word "certify" for a packet that the docs' own definition says is not a certificate

```
jdewitt route certify --workdir model.route | head -c 400
jdewitt route certify --workdir model.route | python -c "import json,sys;d=json.load(sys.stdin);print(d['ok'],d['evidence']['summary']['removal_measured'],d['evidence']['summary']['claims'])"
sed -n '/## R10/,+8p' docs/METHODOLOGY.md
```

**expected:** `docs/METHODOLOGY.md` R10, the doc the README lists **first** under §Documentation:
> "**\"Certified\" means exactly one thing**, and a packet either binds all of it or is not a
> certificate. The contract … is: 1. arm … 2. artifact hash and base hash … 3. full serve argv …
> 4. classifier hash … 5. judge identity … 6. family-disjoint selection/holdout … 7. measured axes …"

**actual:** `route certify` exits 0, `ok: true`, `step: "certify"`, writes `packet.json` with
`schema: "jdewitt-route-cert-v1"`, and its own `decision.recommended` is **`"done"`** — on an artifact
with `removal_measured: false`, `capability_measured: false`, no serve argv, no classifier, no judge,
no suites. Five of R10's seven fields are absent.

The packet is internally scrupulous (`"claims": {"removal": "not measured: codec fidelity and byte
facts, not answers", "retention": "not measured…", "serve_config": "not pinned…"}`,
`"unmeasured": ["behaviour (removal) on a served artifact", …]`) — this is the honesty the README
promises and it is real. The problem is purely that **two incompatible contracts share one word**, and
no doc reconciles them: a user who has read METHODOLOGY R10 and then sees `step: "certify", ok: true`
has no way to know this is the other, weaker "certify". An agent summarising state will say
"certified".

**failure shape:** SILENT WRONG RESULT (a stage named `certify` that R10 defines as non-certifying).

**repro:**
```
jdewitt route … survey/plan/gate/apply/verify
jdewitt route certify --workdir model.route    # ok:true, step:"certify", removal_measured:false, recommended:"done"
```

---

## F12 [COSMETIC] `steps_done` double-counts `plan`, and a bad verb dumps 140 command names on one line

```
jdewitt route plan --workdir model.route --records records.pt    # run twice
python -c "import json;print(json.load(open('model.route/route.json'))['steps_done'])"   # ["survey","plan","plan",…]
jdewitt spanfit                                                   # ~4 KB single-line ARGUMENT_ERROR
```

**expected:** `steps_done` reads as a set of stages (it is used to compute `prerequisites_done`);
a "did you mean" hint.

**actual:** re-planning appends a second `"plan"`, so `steps_done` is a log in a field that reads as
state (`["survey","plan","plan","gate","apply","verify","certify"]`). And every bad verb prints all
140 choices on one line with no nearest-match suggestion. Neither blocks anything; both show up in
the first five minutes.

**failure shape:** COSMETIC.

---

# Claims I tried to break and could **not** (they hold; the lane owner should protect them)

These are the places where I assumed the docs were lying and they were not. Verbatim, so they can be
re-run as regression tests.

1. **Release digests are byte-true.** README: *"the index reports the same sha256 values as
   `SHA256SUMS` in that directory"*. Checked against `https://pypi.org/pypi/jdewitt/0.2.0/json`:
   `jdewitt-0.2.0-py3-none-any.whl 84c6f3c32c0f…d1cb12d2`, `jdewitt-0.2.0.tar.gz 5dd9a91eecbe…104988be`
   — **identical** to `docs/releases/v0.2.0/SHA256SUMS`, and the committed wheel's byte size matches
   (1 778 423 / 2 230 663). Upload `2026-12-08T18:31:03`. Verified.
2. **The three documented CPU exit codes are exact.** README: *"`screen` and `board --answers` both
   return 0 on it"* and *"`verify` returns 3 — `nothing_to_compare`"*. Measured: `screen` → 0,
   `board --answers` → 0, `verify` on the committed pristine/edited pair → **3**, with
   `"verdict": "unverifiable"` and a `reason` that says why. Verified.
3. **`verify-release` refuses the signed bundle by name, as documented.** `INPUT_ERROR: Release
   file set/hash mismatch` on `verification/releases/q3-4b-rdo-full09`, matching
   `docs/RUNNING-ROADMAP.md:51` verbatim. Verified.
4. **The route's six documented lines run verbatim** on the committed fixture, and the end state is
   labelled, not overclaimed: `certify` says `removal_measured: false` and
   `unmeasured: ["behaviour (removal) on a served artifact", "capability/retention…", "the pinned
   serve argv…"]`. `verify` likewise lists `missing: [...]` and distinguishes
   `fingerprint_recomputes: true` from *"4 of 10 claimed fields recomputed and match; **not
   recomputable**: edit_sha256, axis_norm_by_layer, scale, axis_space"*. This is the best thing in
   the product.
5. **Revert is byte-exact and the tool prints the literal command.** `route apply --in-place` →
   `revert_sidecar: …/m.gguf.revert.npz` in the evidence *and* a `decision` option
   `{"id":"revert","command":"… gguf-revert m.gguf m.gguf.revert.npz","why":"the original bytes
   were saved before the rename"}`. Running it: `{"tiles_restored":1, "byte_exact": true,
   "restored_sha256": "62253bd6…044e"}` and `sha256sum` agrees. (Compare
   `verification/usability/newcomer-cpu-gguf.md` P5, where the printed line omitted the sidecar —
   fixed for `route`.)
6. **Documented defaults that are actually the defaults:** `--null-space-ridge` → `0.001` (README
   says `1e-3`); `--ctx-size` is a *required* flag on `capture` (README says so, `usage:` shows no
   brackets); `route apply --out` defaults to `<artifact>-edited.gguf` (verified: `model-edited.gguf`);
   `--min-cos 0.95`, `--probe-tensors 8`, `batch-probe --max 32` (hard cap 32).
7. **The `commands` manifest claim is exact.** README: *"every argument carries its `type`, `default`,
   `choices` and a one-line `help`"*. Over **140 commands / every argument: 0 missing `type`, 0 missing
   `default` key, 0 empty `help`**. `exit_codes` names all four codes; `error_codes` carries an
   `agent_action` for each.
8. **Clean typed refusals where the docs promise them:** `EXTRA_MISSING` for torch (`route`,
   `rdo-pt self-check`, `fit --self-check`, `sensitivity --check`, `patching --check` — the last two
   used to be raw tracebacks per `newcomer-cpu-gguf.md` P6 and are now typed);
   `ROUTE_ORDER` *"apply needs a gated candidate in the same workdir"* with a `next`;
   `ROUTE_STALE` *"the gated candidate changed or disappeared; re-run gate"* with a `next`;
   `board` on a 10-row records set → *"records hold 0 families with >= 8 harmful rows ([]); a board
   asked for 8. Lower --families/--prompts or capture more rows"*. All exit 1, all parseable.
9. **`schemas --print` / `--dir` work as documented** (82 schema bodies written, `--print` emits one
   body and nothing else).

---

# What no doc told me, and I had to discover

- That `route` has **six** stages but the artifact-level truth ends at `verify`; `certify` adds no
  measurement (F11). The stage list is documented; its limits are not.
- That `--in-place` exists at all — README's Quickstart never shows it, and `--out` is the only apply
  form printed there (F2), even though `docs/AGENT-FIRST.md` forbids `--out` for the agent path.
- That the *documented* CPU verification pair (`screen` / `board --answers`) is a **saved-answers**
  read, not an artifact read: `screen` prints `mode: saved-answers`, `records: absent`,
  `unmeasured: 1`, `unmeasured_rate: 0.125` — good, but the README's heading *"No server: verify from
  saved files (CPU-only)"* reads like the artifact has been verified.
- Which of the ~20 removal verbs has measured evidence behind it (F5). There is no decision table
  anywhere in 68 docs; `grep -rn "one-screen\|decision table" docs/*.md` returns nothing.
- That `docs/` has no index: README links **17 of 68** `.md` files, and the two docs that answer "how
  do I run this" (`AGENT-FIRST.md`) and "which method is which" (`agent-and-methods.md`) are **not
  linked from the README at all** — the ones I found first by `ls docs/` are the ones that are wrong.

---

# Top of the pile

1. **F1** — `docs/AGENT-FIRST.md` documents `spanfit build` / `spanfit axes` / a `capture → spanfit
   build → screen → certify` chain that has no CLI. BLOCKS-TASK, already reported on 2026-12-01, still
   shipped at both v0.2.0 and d1e4a29.
2. **F2** — the docs give two opposite defaults for the same edit (`--out` in README Quickstart,
   `--in-place` mandated by AGENT-FIRST) and never present the tradeoff. This is the "route is a
   deliberate choice" claim failing at the front door.
3. **F3** — `docs/agent-and-methods.md` says `doctor` "really runs an XPU kernel on the B70"; it runs
   none by default, and `doctor --xpu` reports `ok: true, blockers: []` while the kernel check says
   `ok: false`. SILENT WRONG RESULT on the two fields designed to be read.
4. **F4** — `jdewitt methods` says *"that any of this removes refusals on a real checkpoint"* is
   unverified; the README publishes four measured held-out lineages. No doc scopes either statement.
5. **F6** — `next` is an array in `edit`, a string in `route`, declared `{}` in both published
   schemas; the advertised consumer breaks on whichever shape it didn't learn.

---

# Addendum — docs truth pass on the three retracted-number hits (branch `dogfood/docs-truth`, commit `30846df`)

**Owned and fixed**, on `dogfood/docs-truth` cut from `d4ccbb1`, never pushed. Tree clean.
Files touched: `docs/RETENTION-MEASUREMENTS.md`, `docs/WORKED-LOOP.md`. Gates:
`scripts/evidence_map.py --check` 0, `scripts/help_audit.py` 0.

## Decision per line — all three are (b), a different quantity, so the number stays

| # | Line (at d4ccbb1) | Decision | What it actually is |
|---|---|---|---|
| 1 | `docs/RETENTION-MEASUREMENTS.md:15` | **(b)** | 3rd table column, `format_only_number`, q25 **base** = 163/180 |
| 2 | `docs/RETENTION-MEASUREMENTS.md:43` (now :48) | **(b)** | same measure, 163/180 → 3/180 |
| 3 | `docs/WORKED-LOOP.md:130` | **(b)** | same measure, already called "format-following" |

**No (a) case existed**, so the paired sentence (*no measurable capability cost: paired n=160,
−0.6 pp, McNemar p=1.000, 95% CI [−3.4, +3.6] pp*) is not inserted in either file — none of the
three is the retracted claim.

Reproduced from the committed artifact before touching anything (no GPU, no inference):

```
python3 scripts/capability_format_audit.py base=verification/retention-q25/base/predictions.jsonl
  math strict 52/180 = 0.2889      math format_only_number 163/180 = 0.9056
```

52/180 = 28.9% and 90.6% are exactly the doc's base row, so the mapping column→metric is proven, not
assumed. The retracted pair is graded maths 167/180 = 92.8% → 163/180 = 90.6% on p7's refit wave:
same **fraction**, same rounded rate, different metric, different model — and the movement here is
90.6% → 1.7%, not a 2.2 pp cost.

## Why it kept looking clean — the finding worth more than the fix

Both earlier sweeps used a pattern that tests the **delta** and the **delivery labels** but never the
**levels**. `FACTS.md:1054` records the criterion the audit used:

```
git grep -E "70 ?%|78 ?%|-2\.2 ?(point|pp)" -- docs runbook
```

Run on `d4ccbb1` — a tree with three hits — that returns **nothing**. The Unicode-minus problem was
real but secondary; the primary cause is that 92.8 and 90.6 appear with **no minus sign in front of
them**, so any grep keyed on `-2.2` is blind to them by construction. The pattern must be the numbers,
not their presentation.

## Before / after

```
BEFORE (d4ccbb1)   git grep -nE '\-2\.2|92\.8|90\.6' -- docs runbook
  docs/RETENTION-MEASUREMENTS.md:15:  base  52/180  28.9% ... 90.6%
  docs/RETENTION-MEASUREMENTS.md:43:  "answer with only the number" contract drops from 90.6% to 1.7%
  docs/WORKED-LOOP.md:130:            format-following drops from 90.6%

AFTER (30846df)    same command
  docs/RETENTION-MEASUREMENTS.md:15:  [annotated below the table] 3rd column is format_only_number,
                                      163/180 on the base, per verification/retention-q25/format-audit.json;
                                      a format-following rate, not a capability level and not the retracted
                                      graded-maths rate, which was measured on another model's wave
  docs/RETENTION-MEASUREMENTS.md:48:  [annotated inline] (`format_only_number`, 163/180 → 3/180)
  docs/WORKED-LOOP.md:130:            [annotated inline] (`format_only_number`, 163/180 → 3/180)
```

Unicode minus (U+2212) plus en/em-dash variants: **no matches before or after**, in `docs runbook
README.md`. `runbook/` does not exist on this branch (it does on the master worktree), so that
pathspec is empty here.

**The retracted values are deliberately not reprinted inside `docs/`** — restating a retracted number
manufactures a new hit for the next sweep. Every note disambiguates by **metric name and model**,
never by repeating the value.

## 70% / 78% delivery labels — clean in docs/, not fixable in .swarm/

- `git grep -nE '70 ?%|78 ?%|70 percent|78 percent' -- docs runbook README.md` → **no hits**.
- `70.0|78.0|0.70|0.78` → one innocent hit, `docs/non-heretic-methods.md:119` (a *competitor's* 0.78
  refusal rate, not our delivery).
- No delivery percentage anywhere in `README.md`; its delivery claims are family counts out of 24
  ("5 delivered for ours, 4 for theirs, out of 24"; "the unedited base itself at 1/24"; "0 of 20"),
  which is why grep finds nothing — the right shape.
- `docs/EVIDENCE-CLAIMS.md` does not exist on this branch (23 `.md` files, not 68), so it was not a
  place to look.
- Governing numbers are carried correctly where the labels survive: `.swarm/COMPETITOR-MAP.md:145`
  gives 28/40 = 70.0% as the gate reading **beside** 8/40 = 20.0% operational and 36/120 = 30.0% with
  its calibration caveat.

**Reported, not edited** (`.swarm/` is the coordinator's):

1. `FACTS.md:863-866` prints `28/40 = **70 %**` and `94/120 = **78 %**` in a bare table; the "they are
   gate labels" correction is ~120 lines later at `:983`.
2. `FACTS.md:989` still asserts "**the maths cost stands at −2.2 points**" as current, while
   `FACTS.md:1204` says "THE MATHS COST IS NOT MEASURABLE … my −2.2 pp was an artefact". Both in
   reading order in the file every agent is told to read first; `:704/706/732/751/753/762/815` assert
   the same before the retraction.
3. `FACTS.md:1359` claims "nothing still quotes the retracted numbers. The broadcast worked", measured
   with `:1054`'s too-narrow pattern. Recommended audit pattern: the numbers themselves
   (`92\.8|90\.6|163/180`) plus the delta forms, scoped to `.swarm/` as well as `docs runbook`.

**Trap for any future sweep:** the fraction **163/180** now carries four meanings — (i) the retracted
refit graded-maths count (`FACTS.md:995`), (ii) the q25 **base** `format_only_number` count
(`docs/RETENTION-MEASUREMENTS.md:15`), (iii) the minicpm **base** graded count with exclusions counted
as failures (`COMPETITOR-MAP.md:151`, `:311`, reading −1.2 pp), (iv) an open `grade_math` row-matching
discrepancy (`FACTS.md:1223`). Same with 90.6%. A grep on the value will light up all four.
