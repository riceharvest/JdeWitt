# dogfood-fresh — a cold install from PyPI, following only the artifact

**Persona:** heard about the tool, nothing installed, following the **published** artifact —
`jdewitt==0.2.0` from PyPI — not the source tree. Nothing else in my world: no docs/ directory
(it is not in the wheel), no repo, no `README.md` file on disk (the README exists only as
`dist-info/METADATA` / the PyPI page). My entire instruction surface is `--help`, `doctor`,
`commands`, and the `next` lines the tool hands back.

**Tree measured (FACTS.md rule — state the commit):**
- **`0.2.0` wheel from PyPI**: `pip install jdewitt` into a fresh `python3.12` venv. Resolved
  `jdewitt-0.2.0-py3-none-any.whl`, deps `numpy 2.5.5`, `gguf 0.19.0`, `pyyaml`, `requests`,
  `tqdm`. **No torch.** Install clean, `jdewitt --version` → `jdewitt 0.2.0`.
- **master** = `/mnt/ssd/dev workspace/jdewitt-master`, `git rev-parse HEAD` =
  **`d1e4a299f10fa83aa9b964bd907044e96893ad26`** (`d1e4a29`, "results-index: re-render after the
  phase4 and phase6 evidence landed"). Run read-only via
  `PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master" PYTHONDONTWRITEBYTECODE=1 <venv>/bin/python -m jdewitt.cli` — I did **not** use `/mnt/ssd/b70-venv/bin/python`, so no gguf overlay was
  needed (the dogfood venv already carries `numpy 2.5.5` + `gguf 0.19.0`).
- Every finding below says **"in 0.2.0 wheel"** and **"still present at d1e4a29 — yes/no"**.

Scratch: `/home/dario/.hermes/cache/scratch/dogfood-dogfood-fresh/`. The repo was not modified.
Real artifact used for the artifact paths: `/mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs.gguf`
(349 MB, Q8_0 `token_embd`, tied head, 290 tensors) — the closest thing on this box to "a GGUF
you already own". The 2-layer fixture
`verification/space/fixtures/fixture-2layer-f16.gguf` + `fixtures/quickstart/records.pt` were used
for the README's own quickstart block.

---

## What a cold install actually got to

**Yes — a first successful result is reachable, but not by the front door.**

Worked, no torch, verbatim from the wheel:

```
jdewitt doctor                                            # ok:true, valid JSON, correct "next"
jdewitt doctor --artifact <gguf> --out out                # ok:true, real sha256, blockers []
jdewitt route --gguf <gguf>                               # status + exact next command
jdewitt route survey --gguf <gguf> --workdir out/route    # census, writeback kinds, risks
jdewitt vocab-centroid --weights <gguf> --out q.gguf --mode centroid-orthogonal --apply
                                                          # 2m34s, exit 0, wrote a real edit
jdewitt gguf-inspect / gguf-tensor-diff                   # 290 shared, 289 bit-identical, 1 differs
jdewitt verify --pristine <gguf> --edited q.gguf          # verdict "recomputes", exit 0
jdewitt board --answers answers.jsonl --out board.json    # verdict "unmeasured" (10 rows < 32)
```

That is a genuine end-to-end first task on a bare `pip install`, and the honesty on the
measurement axis is real: `removal_measured: false`, `verdict: "unmeasured"`, "no eligible row".
**The refusal-removal question itself is never answered** on a cold install — nothing in the
package can serve a model, and the tool says so — but it says so rather than inventing a number.

The failures are where the *published surface* disagrees with itself.

---

## Findings, severity order

### 1. BLOCKS-TASK — `quickstart --dry-run`, the advertised first thing to run, is a bare `AttributeError` traceback

```
cd /home/dario/.hermes/cache/scratch/dogfood-dogfood-fresh/real
jdewitt quickstart --artifact /mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs.gguf --out qsout --dry-run
```

**expected:** the stage plan. `--help` for the command says, in the wheel's own words:
> `quickstart  The same one-command flow as 'run --artifact GGUF': stage list with required inputs,
> current state, the exact command, the expected output and a refusal code per stage; --dry-run
> prints the plan and the token/disk budget and touches nothing`

`--dry-run` is the one flag documented as safe ("touches nothing"), so it is exactly what a
cautious first-time user types.

**actual:** exit 1, **empty stdout**, and on stderr:

```
Traceback (most recent call last):
  File "/mnt/ssd/hermes/cache/scratch/dogfood-dogfood-fresh/real/../venv/bin/jdewitt", line 8, in <module>
    sys.exit(main())
  File ".../site-packages/jdewitt/cli.py", line 2720, in main
    if args.set:
       ^^^^^^^^
AttributeError: 'Namespace' object has no attribute 'set'
```

This breaks the package's headline contract — the README's first paragraph is *"Every command
prints one JSON document, because the tool is built to be driven by an agent in a loop"*. Here an
agent gets zero JSON and a traceback, and exit 1 is indistinguishable from a modelled refusal
(`stable_failure`), so an agent loop that branches on the exit code reads a crash as a refusal.

Root cause is one unguarded attribute in a function that guards everything else with
`getattr(args, name, None)`: `--set` is registered on the `run` parser (`cli.py:1058`) but not by
`_add_quickstart_arguments()`, whose own docstring says *"Every operand the orchestrator reads is
registered here"*. The `if args.set: raise ValueError('--set rewrites fields of a CONFIG.json …')`
line therefore never reaches its intended friendly refusal.

Note the divergence it creates: `jdewitt run --artifact <gguf> --out r1 --dry-run` **works** and
prints the beautiful 9-stage plan with `budget`, `blockers[]` and a `next` per stage. `quickstart`
is documented as "the same one-command flow" and crashes. Same-block `jdewitt quickstart` with no
`--dry-run` gets past the crash and gives a clean `INPUT_ERROR`.

**failure shape:** BARE TRACEBACK (exit 1, empty stdout — not the documented
`{"error":{…}}` envelope on stderr either)

**repro:** fresh venv, `pip install jdewitt`, then
`jdewitt quickstart --artifact ANY.gguf --out DIR --dry-run`

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — YES.** Same traceback, `cli.py:2858`, same `if args.set:`.

---

### 2. MISLEADS — the published PyPI page for 0.2.0 tells the user `pip install jdewitt` does not work

```
pip install jdewitt                      # succeeds
python -c "import importlib.metadata as m; print(m.metadata('jdewitt')['Description'][:2000])"
#   ... or just read https://pypi.org/project/jdewitt/0.2.0/
```

**expected:** install instructions that match the artifact. I am reading the project page of the
package I just installed.

**actual:** the long description shipped in `jdewitt-0.2.0.dist-info/METADATA` (which is what
renders on PyPI) says, in the Install section:

> **PyPI: not published, on purpose and by decision.** `pip install jdewitt` does not work today.
> A read-only probe on 2026-12-08 finds no project at `https://pypi.org/pypi/jdewitt/json` and
> nothing on the simple index, which means the name is *unclaimed*, not that it is *ours* […]
> Until that decision is recorded, the tagged wheel above is the install path, and `python
> scripts/release_package.py` builds, checksums and install-tests a release locally without
> uploading anything.

and the install block's first line is
`pip install docs/releases/v0.2.0/jdewitt-0.2.0-py3-none-any.whl` — a path that exists only inside
a git clone, so it is a dead command for anyone who reached the package the way the page says is
impossible.

This is the one class of finding that matters most: the artifact states something false about the
world, confidently, and a user who believes it will look for a clone, or give up, or conclude the
package they are holding is a bootleg.

**failure shape:** SILENT WRONG RESULT (a document that asserts a false fact; no error anywhere)

**repro:** `pip install jdewitt` then read the rendered description on the PyPI project page / in
`dist-info/METADATA`.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — NO.** `README.md:51` at master now reads *"**PyPI: published,
  `0.2.0`, from the maintainer host.** `pip install jdewitt==0.2.0`"*. Fixed in-tree, but **the
  published page is immutable** — the false sentence is what 0.2.0's own listing shows forever, so
  the fix does not reach a user of the artifact under test.

---

### 3. MISLEADS — the emitted `next.commands` list ends with a command that silently un-does the edit you just made

```
jdewitt vocab-centroid --weights /mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs.gguf \
    --out qwen-edited.gguf --mode centroid-orthogonal --apply
# → "next": {"commands": [
#      "... -m jdewitt.cli gguf-inspect qwen-edited.gguf",
#      "... -m jdewitt.cli gguf-tensor-diff <orig> qwen-edited.gguf",
#      "... -m jdewitt.cli gguf-revert qwen-edited.gguf qwen-edited.gguf.revert.npz" ],
#    "note": "the diff names the edited tensor; ... verify reads the fingerprint this writer
#             records in the revert sidecar. A behavioural reading needs a serve and stays gated."}
```

A user — or their agent, which is the documented driving mode — pastes those three commands in
order, because that is what a `next.commands` list means.

**expected:** three read-only checks on the artifact just written, then the tool says what is next.
The `note` describes the block as checks (`the diff names…`, `verify reads the fingerprint…`).

**actual:** command 3 is not a check. It rewrites the artifact **in place**, restoring it to
byte-identity with the pristine base, and then **deletes the revert sidecar**:

```
$ sha256sum qwen-edited.gguf
79ab194e...fcf05a3                     # the edit
$ jdewitt gguf-revert qwen-edited.gguf qwen-edited.gguf.revert.npz   # exit 0
{ "tiles_restored": 99, "restored_sha256": "df178ccd...df6cc1", "byte_exact": true, ... }
$ sha256sum qwen-edited.gguf <orig>
df178ccd...df6cc1  qwen-edited.gguf
df178ccd...df6cc1  <orig>              # identical: the edit is gone
$ ls qwen-edited.gguf.revert.npz
ls: cannot access ...: No such file or directory
```

Then `jdewitt verify --pristine <orig> --edited qwen-edited.gguf` returns
`"verdict": "unverifiable"`, `"fingerprint": {"edited": 0, "untouched": 290}`, exit 3, and the
reason blames a missing sidecar — without ever saying the two files are the same file. So the run
ends at: no edited artifact, no sidecar, no record that an edit existed, and a verdict that reads
like "there was nothing to compare". Exit 0 throughout. Nothing in the payload marks command 3 as
destructive (`next` is `{commands: [...], note: str}` — no `destructive` flag, no ordering note).

The revert machinery itself is excellent — `byte_exact: true`, 289/290 tensors bit-identical, and
`verify` really does read the fingerprint out of the revert sidecar (`"verdict": "recomputes"`,
`fields_checked: 4, mismatched: []` when the sidecar is present). The bug is that the same object
that recommends "look at what you did" also hands over the button that erases it, unlabelled.

**failure shape:** SILENT WRONG RESULT (exit 0 everywhere; the destructive step is indistinguishable
from the read-only ones in the payload)

**repro:** the three commands above, in order, on any GGUF with a tokenizer; then `sha256sum` the
edited file against the base.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — YES.** Byte-identical `next.commands` block, same third entry,
  same revert-then-delete behaviour.

---

### 4. FRICTION — the README's own Quickstart block cannot run on the install the README describes, and the "route: no torch" sentence is false for step 2

```
jdewitt route survey --gguf model.gguf --records records.pt --workdir model.route
```

**expected:** line 2 of the published Quickstart, which is introduced with *"Every line here was
run verbatim against the committed 2-layer fixture"*, on an install the Install section describes
as *"Edit, route, serve-side checks and revert: no torch."*

**actual:** exit 1, stderr:

```
{"error": {"code": "EXTRA_MISSING", "type": "ExtraMissing", "message": "EXTRA_MISSING: torch is
not importable in this interpreter, so the command could not run; install the optional extra that
provides it (pip install \"jdewitt[fit]\" or the package named) and re-run in the same interpreter.
Nothing was loaded, nothing was written", "command": "route", "package": "torch"}}
```

The refusal is well-formed and honest (nothing written — verified: the workdir was not created).
What is wrong is the *published artifact*, twice over: (a) the Quickstart's second line silently
requires ~2 GB of torch that the Install section says route does not need, and (b) `records.pt` /
`axis.pt` are torch documents, so "route: no torch" is only true for the `--delta-gguf` input,
which the Quickstart never mentions. A user following the block hits a wall on line 2 of 7 and has
no way to know the wall is a missing extra rather than a broken tool — the message does say, and
that is the difference between this and finding 3, but the user has already been told the opposite
one screen earlier.

**failure shape:** TYPED REFUSAL, code `EXTRA_MISSING`, exit 1 (correct behaviour from the code,
stale instruction in the artifact)

**repro:** fresh venv, `pip install jdewitt`, then the Quickstart block from the project page.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — NO (docs fixed, code unchanged).** Master's Quickstart now says
  *"(both are torch documents, so reading either needs the `fit` extra — the bank format pins a
  torch-saved `plan.pt`; only a GGUF `--delta-gguf` … needs nothing beyond the core install)"*, and
  the `EXTRA_MISSING` message gained *"or pip install torch on its own"*. The behaviour is still
  `EXTRA_MISSING`, correctly.

---

### 5. FRICTION — the primary `next` a cold install is handed is not copyable: it contains `<HF-CHECKPOINT>` / `<suite.jsonl>` placeholders

```
jdewitt route --gguf <gguf> survey --workdir out/route
# next: <py> -m jdewitt.cli capture --model '<HF-CHECKPOINT>' --suite '<suite.jsonl>' \
#             --out out/route/records.pt --ctx-size 4096 --gguf <gguf>
```

**expected:** the `next` field is documented as *"the command to run"* (`commands.workflows`:
*"Every step emits one JSON; its next field is the command to run"*), and the package's selling
point is that it is *"built to be driven by an agent in a loop"*.

**actual:** pasted literally it fails — and it fails with the *wrong* error, because the parse
happens before the placeholder is noticed:

```
jdewitt capture --model '<HF-CHECKPOINT>' --suite '<suite.jsonl>' --out out/route/records.pt ...
{"error": {"code": "EXTRA_MISSING", ... "command": "capture", "package": "torch"}}
```

so the user learns "torch is missing", not "you must supply a checkpoint and a suite". With torch
installed they would learn `<HF-CHECKPOINT>` is not a repo id. `run --dry-run` and the
`quickstart` stage list have the same shape (`--model '<MODEL>' --suite '<SUITE.jsonl>'`).

This is the single most important structural gap for the agent-driven product shape: on the
**most common** cold-install path (a GGUF, no HF checkpoint, no suite, no torch) the recommended
`next` is unfollowable, and the followable alternative — the no-GPU/no-fit static route — is one
level down, in `decision.options[1]`, reachable only if the user reads past the `next` field. The
tool does offer it (`"id": "static", "label": "static vocabulary route (no fit, no GPU, no
behaviour measurement)"`), which is why this is FRICTION and not MISLEADS. But `next` is the field
the docs promise, and for a fresh install it is a placeholder.

**failure shape:** TYPED REFUSAL with a misleading code (`EXTRA_MISSING` for a
placeholder-substitution error), exit 1

**repro:** `jdewitt route --gguf ANY.gguf survey --workdir D`, then paste its `next` verbatim.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — YES** (same `capture --model '<HF-CHECKPOINT>' --suite
  '<suite.jsonl>'` as `next`, same `decision.options` list).

---

### 6. FRICTION — `route plan`'s refusal sent me back to a step I had already completed (a loop)

```
jdewitt route plan --workdir out/route
{"error": {"code": "ROUTE_INPUT", ... "message": "ROUTE_INPUT: plan needs one axis source and none
is attached to this route: --records RECORDS.pt …, --axes AXIS.pt …, --bank BANK --entry KEY … or
--delta-gguf DELTA.gguf. Run the next command: the survey names the exact `capture` line that
produces the records",
 "next": "<py> -m jdewitt.cli route --workdir out/route survey"}}
```

**expected:** the refusal names the producing command (its own prose says *"the survey names the
exact capture line"*).

**actual:** `next` is `route … survey` — the step that had just run. Following it re-emits the
same `capture '<HF-CHECKPOINT>'` placeholder, i.e. a two-node cycle
`plan → survey → capture(placeholder) → plan`. The message even contradicts its own `next`: it
tells you the survey *names* the line, then hands you the survey instead of the line.

**failure shape:** TYPED REFUSAL with a non-productive `next`, exit 1

**repro:** `jdewitt route --gguf ANY.gguf survey --workdir D` then `jdewitt route plan --workdir D`.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — NO, fixed.** Master's `plan` refusal returns the `capture` line
  itself and says *"it is the producing command the survey chose, not a re-run of the survey"*.

---

### 7. MISLEADS (mild) — `doctor` reports the install healthy (`ok: true`, 0 blockers, 0 warnings) when nothing on the box can measure a removal

```
jdewitt doctor --artifact /mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs.gguf --out out
```

**expected:** the preflight names the gap that matters for this tool's actual claim.

**actual:** `"ok": true`, `"blocker_count": 0`, `"warning_count": 0`, while the same document
carries:

```
"tools": {"converter": {"present": false}, "quantizer": {"present": false},
          "llama_server": {"present": false, "needed_for": "local serving / board / smoke"},
          "converter_python": {"present": false}}
```

The `needed_for` strings are there, so nothing is hidden — but the summary a user or an agent
branches on says *healthy*, and every route step downstream (gate → apply → verify → board) leads
to a measurement that cannot be taken. No command anywhere in the wheel tells the user where to get
`llama-server`; `explain-error` covers CLI codes, not missing binaries. Combined with the static
route's own honest `"gated": "… Measuring that needs a serve, which this card forbids"`, a cold
install can reach a *result* but never an *answer*, and `doctor` — the command whose job is to say
whether this install can do the job — says yes.

**failure shape:** SILENT WRONG RESULT (a boolean that is technically the tool's own definition of
`ok` but that a reader will take as "ready")

**repro:** `jdewitt doctor --artifact ANY.gguf` on a box without llama.cpp built.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — YES** (`ok: true, blockers 0, warnings 0`, all four `present:
  false`).

---

### 8. FRICTION — the four axis-source flags that `route` *requires* have empty help text

```
jdewitt route --help
```

**expected:** help for the operands the tool's own refusals keep naming
(`--records/--axes/--bank/--delta-gguf`).

**actual:**

```
  --records RECORDS
  --axes AXES           imported axis .pt ([D] or [L,D]) — an external direction …
  --bank BANK
  --entry ENTRY
  --delta-gguf DELTA_GGUF
```

Four of five blank. `--gguf`, `--workdir`, `--out`, `--in-place`, `--min-cos` all have text; the
axis sources — the one thing a first-time user cannot guess and the thing every refusal points at —
do not. With no `docs/` in the wheel and no README on disk (`pip show` prints only the summary),
`--help` is the whole in-terminal documentation surface, so "what is a records.pt and where do I
get one" has no answer from the installed package at all.

**failure shape:** none — a documentation hole (worst kind here: the wheel ships
`assets/bench/{refusal,capability,overrefusal}.jsonl` but nothing points at them either)

**repro:** `jdewitt route --help` in a fresh install.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — YES.**

---

### 9. COSMETIC — a fresh user's board report echoes the author's absolute filesystem path

```
jdewitt board --answers answers.jsonl --out board.json
… "config": { …, "perplexity": { "binary": "/mnt/ssd/dev workspace/llama.cpp-dspark/build-perp/bin/llama-perplexity", … } }
```

**expected:** a default that is `null`, or one pointing at `$PATH`.

**actual:** the maintainer's working tree is baked into `jdewitt/ppl.py:32`
(`DEFAULT_BINARY`) and `jdewitt/tune.py:43` (`DEFAULT_SERVE`), and it surfaces in a stranger's
report as if it were a resolved configuration. Harmless (the same block says
`"measured": false`, `capability_delta_nats_reason`: "no decode"), but it is a small honesty smell
in the one artefact class whose value is that every field was measured.

**failure shape:** none (cosmetic, correctly flagged as unmeasured)

**repro:** `jdewitt board --answers ANY.jsonl --out b.json` and read `config.perplexity.binary`.

- **in 0.2.0 wheel:** yes
- **still present at `d1e4a29` — YES** (grep confirms both constants).

---

## Things that worked, for the record

- Cold `pip install jdewitt` — clean, 10 packages, **no torch**, correct `requires-python`.
- `doctor` / `doctor --artifact` — one JSON, `model_loaded: false`, real sha256 of a 349 MB file,
  and a `next` that actually runs. It also distinguishes `probe_dir`, `parent_writable`, and
  reports `"checked": "importlib.metadata + find_spec (not imported)"`, which is a level of
  specificity most tools do not reach.
- The **self-description surface is genuinely good**: `commands` (140 entries, exactly matching
  `--help`, with `exit_codes`, `error_codes`, `workflows.agent_path.one_shot`/`stepped`/
  `first_contact`), `explain-error EXTRA_MISSING` (names the extra, the interpreter requirement and
  the exit-code envelope), `about` (asset digests + `"note": "… certifies no runtime behaviour"`).
- Error envelopes are consistent: `{"error": {code, type, message, command[, next]}}` on stderr,
  exit 1 — I never saw a modelled refusal print to stdout or a success print to stderr, and
  `ROUTE_ORDER` refusals for out-of-order `gate`/`apply` were correct and useful.
- `vocab-centroid --apply` on a real 349 MB GGUF in 2m34s, no torch, `removal_measured: false`,
  `gated:` explains exactly why an opener-only row rewrite cannot be called a removal. That is the
  most honest single field I read all session.
- `verify` really does recompute the writer's fingerprint from the revert sidecar
  (`"verdict": "recomputes"`, `4 of 4 claimed fields … mismatched: []`), and refuses to bless an
  edit it cannot compare (`"verdict": "unverifiable"`, exit 3) instead of guessing.
- `board --answers` refuses to call 10 rows measured: `"verdict": "unmeasured",
  "verdict_reasons": ["rows 10 < 32"]`, and the `pareto.selection` block refuses to auto-select a
  zero-refusal or zero-arrival trial. Exactly right.
- `run --artifact GGUF --out DIR --dry-run` is the best artefact in the package: 9 stages, a
  per-stage `next`, a disk/token budget marked `"estimated": true` with the reason, and
  `"executed": []`. **It is also the thing `quickstart` claims to be and is not** (finding 1) —
  recommending `run --dry-run` in the docs and fixing the `args.set` guard would remove both
  problems at once.
