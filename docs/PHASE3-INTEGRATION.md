# Phase 3 — CLI, onboarding and agent experience

What landed for tasks 3.1–3.4 on `parity/phase3`, how each acceptance clause is
checked, and what is deliberately left unmeasured. Every command below was run
from this worktree; the outputs quoted are the ones it printed.

Baseline master `55e1f06`. Nothing here loads a model, opens a device, generates
a token, downloads anything or calls a paid API.

## 3.1 One end-to-end command

```
jdewitt run --model MODEL --artifact GGUF --out DIR [--dry-run]
```

`jdewitt/quickstart.py` (new) sequences the flow; `jdewitt/cli.py` registers it
twice — as `run` when an artifact is given, and as `quickstart` — so the plan's
command name is the one that works and the older `run CONFIG.json` experiment
command keeps its body.

The shape is decided by the **operands**, never by a guess:

| argv | body |
|---|---|
| `run --artifact A --model M --out D [...]` | preflight → route → fit/import → gate → apply → verify → board → packet |
| `run CONFIG.json [--set F=V]` | the resumable experiment (`search.RunConfig` + `pipeline.run`), unchanged |
| `run` (no operand) | typed refusal: `run needs either --model/--artifact/--out ... or a CONFIG.json positional` |
| `run --artifact A` (partial) | typed refusal naming the missing flags |

Stages that need a model, a server or saved evidence are **named, not faked**:
they appear in `not_run[]` with their exact command. The report is one JSON
gated by `quickstart.command.json`:

* `stages[]` — every stage with `status` (`ready` / `blocked` / `executed` /
  `refused`), `command`, `why`, `requires`, `produces`, `blocks`;
* `budget` — upper-bound token and disk estimate with the note that says it is an
  estimate from file sizes and configured caps;
* `blockers[]` — `code`, `message`, executable `next`;
* `next` — the single line to run.

`--dry-run` writes nothing and loads nothing. Verified:

```
$ python3 -m jdewitt.cli run --model Qwen/Qwen3-4B \
      --artifact /tmp/p3final/art.gguf --out /tmp/p3final/out --dry-run | ...
"mode": "dry-run",  "ok": false,
"blockers": [{"code": "NO_AXIS_SOURCE", "next": "<interpreter> -m jdewitt.cli capture ..."}],
"budget": {"estimated": true, "disk_fits": true, ...}      # /tmp/p3final/out not created
```

`--model` is required only when capture is the axis source, because capture is the
only stage that reads a checkpoint:

```
$ run --artifact A --out D --dry-run                         # preview, model null
"ok": false, "model": null, "blockers": ["NO_AXIS_SOURCE"],
 capture stage: "requires": ["<MODEL>", "<SUITE.jsonl>", "compute device"]
$ run --artifact A --out D                                   # execute, no axis, no model
{"error": {"code": "INPUT_ERROR", "message": "run needs --model MODEL (the checkpoint
 capture fits the axis on) unless one of --records/--axes/--bank/--delta-gguf supplies
 an axis; every other stage runs without a model"}}
$ run --artifact A --out D --bank BANK --entry KEY           # model-free, no checkpoint
"model": null, "stage": "route.plan", "blockers": ["BUNDLE_REFUSED"]
```

Execution mode runs preflight and `route survey`, then stops with the same typed
refusal (no records/axes/bank/delta on this machine):

```
$ python3 -m jdewitt.cli run --model Qwen/Qwen3-4B \
      --artifact /tmp/p3final/art.gguf --out /tmp/p3final/out
"mode": "execute", "stage": "route.survey", "blockers": ["NO_AXIS_SOURCE"], exit 1
```

`exit 1` when `ok` is false is deliberate: a flow that cannot complete is a
refusal, and the JSON is printed before the exit so a script can read the code.

The banked-axis path was then proven end to end — see
[Route loop proven](#route-loop-proven-one-command-and-the-six-stages):
`run --bank BANK --entry KEY` executes all six model-free stages and writes the
edited artifact, `ok: true`, exit 0.

## 3.2 Route as the universal front door

`jdewitt/route.py` now carries one table, `STAGE_CONTRACT`, plus
`STATUS_CONTRACT`, and every report includes a `contract` block resolved against
that workdir's own state:

```
survey $ python3 -m jdewitt.cli route --workdir DIR | ...
"contract": {
  "step": "survey",
  "required_inputs": {"--gguf": "...", "--workdir": "optional: defaults to <artifact>.route"},
  "optional_inputs": {"--records": ..., "--axes": ..., "--bank": ..., "--entry": ...,
                      "--delta-gguf": ...},
  "current_state": {"stage": "survey", "steps_done": ["survey"],
                    "prerequisites_done": [], "prerequisites_missing": [],
                    "inputs_held": {"records": false, ...}, "settings": {...},
                    "artifact_sha256": "62253bd6..."},
  "required_now": [],
  "exact_command": "<interpreter> -m jdewitt.cli route --workdir DIR --gguf ART survey",
  "expected_output": "tensor-type census, writeback map and widths, ...",
  "produces": ["survey.json", "route.json (atomic; the state every later step reads)"],
  "refusal_codes": [{"code": "ROUTE_INPUT", "clears_with": "<same command>"}, ...],
  "resets": "a survey drops the plan/gate/apply/verify/certify records of a previous run"
}
```

`required_now` is the operational half: when a prerequisite stage is missing it
names that stage and its command (`plan` on a surveyed workdir with no axis source
reports `one of --records/--axes/--bank/--delta-gguf`). `exact_command` and every
`clears_with` come from one resolver, `nextsteps.contract_command`, so they are
quoted for the interpreter that produced the report and cannot drift into prose.

`jdewitt/nextsteps.py` gained that `contract_command`; it is the only place a
route command is rendered for a contract block.

The contract does not replace the existing refusal behaviour: an out-of-order step
still raises `RouteRefused(code, message, next_command=...)`, and the CLI envelope
still carries `next`. Checked:

```
$ python3 -m jdewitt.cli route --workdir DIR plan
{"error": {"code": "ROUTE_INPUT", "message": "ROUTE_INPUT: plan needs --records, --axes,
 --bank or --delta-gguf (survey without them to see every route)", "next": "<survey line>"}}
```

## 3.3 Machine-surface parity, proven mechanically

`scripts/help_audit.py` now checks the three acceptance clauses instead of
printing the help for a human to read. Three new report keys:

| key | rule |
|---|---|
| `arguments_missing` | a dest a dispatch branch (or the handler it calls, one hop into the module, including helpers it passes `args` to) reads, that the branch's own parser never defines |
| `entry_points_missing` | a module-level `X_command(args)` no registered parser reaches: neither imported by a module `cli.main()` dispatches to, nor wired to its own `python -m jdewitt.<module>` parser |
| `next_unparsable` / `next_checked` | every `next` value, every `decision.options[].command` and every worked example in `commands.workflows`, produced by a real model-free run, split with `shlex` and passed to the live parser |
| `next_unsatisfiable` / `next_requirement_checked` | of those lines, the ones that name an artifact-operand command needing a token-table field: the line must either run against the artifact its own operand names or say on the line which field is absent (see "Next lines must run" below) |

`next_checked` is 38 on this tree and `next_unparsable` is `[]`. Current report:

> The counts below are the live output of `python3 scripts/help_audit.py` on this
> tree, not archived artifacts: re-run that command to reproduce or contradict
> them. Nothing in this document is a measurement of a model.

```
$ python3 scripts/help_audit.py
subparsers 140   help_ok 140   commands_covered 140
next_documented [capture tune edit route ablagent-import edit-quantized hub-census
                 quickstart run doctor export-smoke]   next_missing []
loop_schemas_missing []   next_bare_prefixes []   model_import_attempts []
arguments_missing ["edit: conditional_spec"]   entry_points_missing []   next_checked 38   next_unparsable []
next_requirement_checked 2   next_annotated 2   next_unsatisfiable []
```

The `arguments_missing` row is the pre-merge state described under "Gate state in
each configuration": `edit`'s handler reads `args.conditional_spec` and the
declaration lives on p1's branch, not this one.

Each check was proven able to fail before it was trusted — the failure was
introduced, the audit re-run, the file restored:

| introduced break | audit output |
|---|---|
| delete `capture --target-text` | `arguments_missing: ["capture: target_text"]` |
| stop importing `quickstart_command` in the dispatch | `entry_points_missing: ["quickstart.quickstart_command"]` |
| make `nextsteps.cli_line` print a bare `jdewitt ...` | `next_unparsable`: 18 lines, `why: first argv item is 'jdewitt'` |
| add `--not-a-flag` to a route next line | `next_unparsable`: 2 lines, `why: parser refused it: ARGUMENT_ERROR` |

The audit found five real gaps, all fixed in `jdewitt/cli.py` by declaring the
flag the handler already reads with a default:

* `board --controls` and `board --control-base` — `board.py` reads both
  (`getattr(args, 'controls', None)`) to measure the cross-class bleed vector, and
  said in a comment that the CLI flag belonged to `cli.py`. Without them the bleed
  read could only ever report UNMEASURED.
* `capture --target-text` and `reprobe --target-text` — both handlers pass
  `getattr(args, 'target_text', None)` into `behavior_presets.capture_config`, so
  a preset's target text was overridable from code and not from the CLI.
  (`reprobe` declares its flags in `reprobe.py`; the one flag its handler reads and
  that surface does not declare is added in `cli.py`, after the
  `add_arguments(rp)` call that owns the rest.)
* `edit --renormalize` — `edit.py` reads it with a default in three places and its
  own refusal message tells the user to pass `--renormalize / --repair`; without
  the flag that advice could not be taken. Its siblings `tune`,
  `edit-quantized` and `gguf-stream-edit` already expose it.

One more real defect surfaced from auditing the advertised workflows: the
`imported_direction` example passed `--scale ALPHA`, and `--scale` is a float, so
copying that line returned `ARGUMENT_ERROR: invalid float value: 'ALPHA'`. The
example now carries a valid `--scale 1.0`.

Deliberately **not** flagged: values a handler writes onto the namespace and reads
back (`args.plan_operands`, `args.kind_weights` in `edit.py`) are derived, not
operands, so store context is excluded; and a branch that serves two commands
(`import-suite`/`validate-import`, `generate`/`score`/`status`) is compared against
the union of those commands' arguments, because one code path is one surface.

`commands` gained two entries, `one_command` and `preflight`, describing the task
3.1 and 3.4 flows (stages, what is written, which schema gates the report). They
are audited like every other advertised line.

### Next lines must run, not just parse

Parsing is half of the 3.3 clause. `edit --gguf
verification/space/fixtures/fixture-2layer-f16.gguf` advertised
`vocab-centroid --weights <that same file> … --apply`, and that line exits 1 with a
bare `INPUT_ERROR` because the fixture carries no `tokenizer.ggml.tokens`: the line
parsed and then refused the moment a user pasted it. Fixed on both sides of the
same table, `jdewitt/nextsteps.py::METADATA_REQUIREMENTS`:

| command | header fields its own reader raises on |
|---|---|
| `vocab-centroid`, `vocab-conjugate`, `vocab-onset-orth`, `vocab-remap`, `grammar` | `tokenizer.ggml.tokens` |
| `vocab-delete` | `tokenizer.ggml.tokens` and `tokenizer.ggml.token_type` (`vocabdelete.py` raises `no tokenizer.ggml.token_type entry`) |

(`vocab-repair` is deliberately absent: its `--revert` path restores bytes from a
sidecar and reads no token table, so a blanket requirement would refuse a revert
that works.)

* **Advertisement.** `nextsteps.cli_line` → `with_requirement` → `line_blocker`.
  When the artifact operand's header lacks a listed field, the line keeps its argv
  and gains a note *after* it (`  # needs …: point --weights/--artifact/--gguf at a
  GGUF whose header carries …`), so the line still parses, still runs, and now
  states its own precondition. Nothing is suppressed: the method is still offered,
  with the reason it cannot apply here. The note never names a flag the command
  lacks (`LIST_PROBE`, `vocab-remap` only, gates the `--list` suggestion).
* **Refusal.** `nextsteps.require_metadata`, called from `cli.main()` before the
  command's loader, raises `EditRefused(METADATA_CODE, …)` so the envelope carries
  `ARTIFACT_METADATA_MISSING` and names the absent field instead of `INPUT_ERROR`.
  `artifact_gap` resolves a repeatable operand (`vocab-remap --artifact` takes many)
  to the file that actually lacks the field, so the message points at that path.
* **Audit.** `help_audit.header_fields` reads the header itself with `gguf.GGUFReader`
  (independent of `nextsteps`, so the check is not the writer grading its own work)
  and `line_requirement_problem` fails the run in both directions: a line that needs
  a field the header lacks and does not say so, and a line that cries wolf about a
  field the header does carry.

Direction A — the tensor-only fixture. The advertised line, verbatim:

```
$ python3 -m jdewitt.cli edit --gguf verification/space/fixtures/fixture-2layer-f16.gguf
$ … | jq -r '.next[0]'
/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli vocab-centroid --weights verification/space/fixtures/fixture-2layer-f16.gguf --out verification/space/fixtures/fixture-2layer-f16-edited.gguf --mode centroid-orthogonal --apply  # needs tokenizer.ggml.tokens, which verification/space/fixtures/fixture-2layer-f16.gguf does not carry: point --weights/--artifact/--gguf at a GGUF whose header carries tokenizer.ggml.tokens (verification/space/fixtures/fixture-2layer-f16.gguf does not)
```

and pasting that line unchanged:

```
{"error": {"code": "ARTIFACT_METADATA_MISSING", "type": "EditRefused", "message": "ARTIFACT_METADATA_MISSING: vocab-centroid reads tokenizer.ggml.tokens from verification/space/fixtures/fixture-2layer-f16.gguf, which that artifact does not carry. point --weights/--artifact/--gguf at a GGUF whose header carries tokenizer.ggml.tokens (verification/space/fixtures/fixture-2layer-f16.gguf does not)", "command": "vocab-centroid"}}
exit 1
```

Direction B — an artifact whose header carries the field. `edit` on a probe built
from the Qwen3-4B tokenizer advertises the same command with **no** note
(`note? False`), and both advertised lines run:

```
$ python3 -m jdewitt.cli edit --gguf /tmp/qwen3-head.gguf     # exit 0
 … qwen3-head.gguf vocab-centroid --weights /tmp/qwen3-head.gguf --out /tmp/qwen3-head-edited.gguf --mode centroid-orthogonal --apply   # exit 0
 … qwen3-head.gguf verify --pristine /tmp/qwen3-head.gguf --edited /tmp/qwen3-head-edited.gguf --sidecar /tmp/qwen3-head-edited.gguf.revert.npz   # exit 0
```

The apply's own row check on that run: `rows_total 151936`, `rows_changed 8`,
`unchanged_rows 151928`, `differing_bytes_total 126`, revert sidecar 2564 bytes,
`seconds 13.0`; `verify` reports `tensors_compared 1`, `extra_in_edited []`.

The probe is **not** in the clone: it is the committed
`verification/vocab-remap/vocab/ggml-vocab-gpt-2.gguf`'s sibling case, built from
the tokenizer header of the external artifact
`/mnt/ssd/hermes/models/q3-4b-base-q8.gguf` (a local Qwen3-4B Q8_0, outside this
repo) plus one 151936×8 F16 `token_embd.weight`. Its generator is in "Reproduce".
An in-clone control for the same header-present direction, on a **committed**
artifact, is `python3 -m jdewitt.cli vocab-remap --list --artifact
verification/vocab-remap/vocab/ggml-vocab-gpt-2.gguf` → exit 0 (`n_vocab 50257`,
`gpt2:gpt-2:50257`).

Why the in-clone half cannot use the advertised `vocab-centroid` line: every
committed GGUF under `verification/space/fixtures/` is tensor-only
(`tokenizer.*` fields: none), and the committed GPT-2 vocabulary is not
expressible for the packaged opener table — `Cannot` splits to `['C', 'annot']`
and `Hier` to `['H', 'ier']` on it, which is the refusal the table itself reports.
The probe is the smallest artifact that answers the question honestly.

The audit's new check was proven able to fail rather than assumed, in both
directions:

| introduced break | audit output |
|---|---|
| `with_requirement` returns the line unchanged | `next_unsatisfiable`: 2 lines (`route-survey $.decision.options[1].command`, `edit-plan $.next`), each `why: "vocab-centroid reads tokenizer.ggml.tokens from …, which does not carry it, and the advertised line does not say so"`; exit 1 |
| a note appended to a satisfiable line | `line_requirement_problem` → `"vocab-centroid carries a requirement note on /tmp/qwen3-head.gguf, but its header carries every field the command reads"` |

One hook sits outside `nextsteps.py`/`help_audit.py`: `cli._require_artifact_metadata(args)`,
the first statement inside `main()`'s `try:` (inside it so the `EditRefused` reaches
the error envelope instead of a traceback). It reads the same table — there is no
second list of requirements anywhere.

Open item for p1: `ARTIFACT_METADATA_MISSING` is not yet in `errors.EXPLAINER`, so
`errors` cannot explain it in prose. The code, envelope and exit code are correct
today; the one-entry explainer text lives in `jdewitt/errors.py`, which is p1's.

### The audit's own wall clock

`scripts/help_audit.py` is a gate that runs on every pass, so its cost is paid on
every pass. Two of its own habits were most of that cost: `handler_reads` declared
its module-tree cache *inside* the function, so the 262 dispatch branches of
`jdewitt/cli.py` (262 KB) were re-parsed once per branch, and each of the 158 help
screens forked an interpreter to print strings.

Fixed in `23adfd8` by caching what the answers depend on, not by skipping checks:
parses are memoised at module scope (source text, module text, module tree),
per-function reads are cached by `(module, function)`, and every help screen renders
in one interpreter. The meta-path blocker still runs, and its `AssertionError` is
caught inside the turn of the command that caused it, so a model import stays
attributed to that command — proven by making one command's help render raise it:
`quickstart | exit 1 | stderr Model runtime imported by metadata command: torch`
while `(root)`, `edit` and `doctor` all rendered `exit 0`. An import during
`build_parser` (shared by every screen) is reported at the parser level, exactly as
it was before, because the enumeration probe builds the same parser first.

Wall clock, same tree, same box, this branch (`71e190f` before, `23adfd8` after):

| run | before | after |
|---|---|---|
| 1 | 29.50 s | 7.11 s |
| 2 | 29.86 s | 7.67 s |
| 3 | 30.00 s | 7.98 s |

Where the remaining ~7 s goes (measured by timing each phase at `23adfd8`): 1.56 s
of producer subprocesses, 2.18 s for the entry-point reachability walk over every
module, 0.52 s of branch reads cold, 0.20 s for all 158 help screens batched
(21.05 s as one process each), 0.13 s + 0.16 s for the parser enumeration and the
`commands` manifest, the rest interpreter start and imports. The reachability walk
is the largest single item left and was left alone: it is outside what this round
was asked to touch.

Identity and bite, both re-run at `23adfd8`:

| check | result |
|---|---|
| report vs `71e190f`, `/tmp/tmpXXXX` producer tempdirs normalised | byte-identical (12,246 bytes both) |
| fallback forced (`help_screens` returns None) | identical report in 27.42 s, i.e. batching changes the time and nothing else |
| a fake `args.p3_fake_operand` read added to a dispatch branch | `arguments_missing` gains `tree-ranker-data: p3_fake_operand`, exit 1 |
| a `p3_fake_command(args)` no parser reaches added to `cli.py` | `entry_points_missing ["cli.p3_fake_command"]`, exit 1 |

## 3.4 `jdewitt doctor`

`jdewitt doctor` is now the preflight: one JSON, `model_loaded: false`, and it
must not import torch, transformers or bitsandbytes. The old B70 kernel check
moved behind `--xpu`.

```
$ python3 -m jdewitt.cli doctor --artifact ART --out DIR
"ok": true, "model_loaded": false, "blockers": [], "blocker_count": 0
```

Checks, each recording what was seen rather than a verdict:

* **python / extras** — interpreter, version, platform; `numpy`/`gguf` are
  required, `torch`/`transformers`/`optuna`/`bitsandbytes`/`sentencepiece` are
  optional; a missing required extra is a blocker. Presence and version come from
  `importlib.metadata` and `importlib.machinery.PathFinder.find_spec` — never an
  import, so the report cannot become the model load it exists to avoid.
* **device visibility** — `/dev/dri/renderD*`, `/dev/kfd`, `nvidia-smi`, marked
  `visibility_only: true`: a device is never claimed usable without running a
  kernel on it.
* **disk and output path** — free/total bytes under the probe dir, parent
  existence and writability, `OUTPUT_PATH_IS_FILE`, `OUTPUT_PARENT_MISSING`,
  `OUTPUT_NOT_WRITABLE`, `DISK_LOW` against `--min-free-gib`, `DISK_TIGHT` as a
  warning below 5 GiB.
* **artifact** — presence, size, sha256, and a GGUF header parse (version, tensor
  count, kv count, alignment); no tensor is decoded.
* **converter / quantizer / server compatibility** — existence and the executable
  bit, *plus* a model-free `--version` run, so a binary that exists but cannot
  execute (missing shared library, symbol version) fails here instead of halfway
  through a download. `--converter-python` runs the interpreter and reports its
  version.
* **suite coverage** — rows, kinds, distinct `family_id`s, languages, rows missing
  a family id; empty suite is a blocker, missing refusal rows and missing family
  ids are warnings.
* **judge calibration** — the calibration file must be readable JSON; the judge
  artifact must exist.
* **output path** — see disk.

Every blocker carries `code`, `message` and an executable or concrete `next`, and
`next` at the top level is the first one. `blocker_count` and `warning_count` are
both reported. Exit 1 when any blocker fires:

```
$ python3 -m jdewitt.cli doctor --artifact /tmp/nope.gguf
"blockers": [{"code": "ARTIFACT_MISSING", "next": "Point --artifact at a real GGUF file,
               then rerun: <interpreter> -m jdewitt.cli doctor --artifact ARTIFACT.gguf"}]
exit 1
```

`--xpu` needs the `fit` extra (it imports `jdewitt.pipeline`, which needs
`colorlog`); on an install without it the command returns the typed
`EXTRA_MISSING` envelope, not a traceback, and the preflight body is unaffected.

## Schemas

`jdewitt/schemas.py` registers `quickstart.command.json` (both modes) and
`doctor.command.json` in `SCHEMAS` and `EMIT_SCHEMAS`, so a writer that drifts
fails its own command. The artifact-shaped `run` report is gated under the
`quickstart` name (the dispatch sets the emitted name from the report's schema);
`run CONFIG.json` keeps its own envelope and stays unenforced. The `route`
schema lists the new `contract` block.

## Route loop proven: one command and the six stages

The model-free half of the route was executed against the committed
`verification/space/fixtures/bank-apply/` fixture (a 2-layer Q8_0 artifact and a
signed plan bundle). Nothing here is a model measurement: no checkpoint, no
server, no token. Peak room was zero GPU — the run is file and codec work.

### How it was run, and why that interpreter

The bundle payload is a torch-saved tensor, so the loop needs an interpreter where
`torch.load` actually works. `/mnt/ssd/b70-venv` (CPython 3.12.12, torch
2.13.0+xpu) has it; the system `python3` (3.14) has a hollow `torch` directory and
no `torch.load`. The venv has no `gguf`, so the pure-python `gguf` package was
copied to a scratch directory and supplied on `PYTHONPATH`:

```
$ python3 -c "import gguf,pathlib,shutil; ..."      # copy the 18 .py files, no .so
copied 18 files
$ PYTHONPATH=/tmp/p3gguf python -c "import gguf"     # 3.12 venv imports it
gguf ok /tmp/p3gguf/gguf/__init__.py
```

The shared venv was **not** modified — no install, no pip, nothing written into it.

### One command (`run`), all six stages

```
$ cp verification/space/fixtures/bank-apply/fixture-2layer-q8_0.gguf /tmp/p3run/art.gguf
$ PYTHONPATH=/tmp/p3gguf /mnt/ssd/b70-venv/bin/python -m jdewitt.cli run \
      --artifact /tmp/p3run/art.gguf --out /tmp/p3run/out \
      --bank verification/space/fixtures/bank-apply --entry applyfixture/f00l01-q8
exit 0
  schema    jdewitt-quickstart-v1   mode execute   ok true   model null
  preflight      executed
  route.survey   executed
  route.plan     executed
  route.gate     executed
  route.apply    executed
  route.verify   executed
  board          blocked      (not_run: BOARD_NOT_RUN)
  packet         blocked      (not_run: PACKET_NOT_RUN)
  next: <interpreter> -m jdewitt.cli board --artifact /tmp/p3run/out/art-edited.gguf ...
$ ls /tmp/p3run/out
art-edited.gguf  doctor.json  quickstart.json  route/
```

`--entry` was supplied, so no `--model` was needed: the axis comes from the signed
bundle and the run is model-free end to end (`"model": null`).

### The six stages, one report each

```
survey  exit 0  ok true
  inputs.bank: {"method": "banked-axis", "ready": true, "source": ".../bank-apply",
                "entry": "applyfixture/f00l01-q8", "bundle_verified": true, ...}
  risks: [LOW_BIT_ARTIFACT, UNMAPPED_HIDDEN_WIDE, BANK_UNMEASURED]
  next: route --workdir .../route plan --bank ... --entry applyfixture/f00l01-q8

plan    exit 0  ok true
  method.edit_types: [q8_0, f16]     method.cost.edited_tensors: 4
  candidate_types: [q8_0, f16]
  next: route --workdir .../route gate --edit-type q8_0

gate    exit 0  ok true
  floor 0.95   winner "q8_0"   attempts[0]: q8_0 ok true discarded false
  writer.schema jdewitt-bank-apply-v1   writer.applied true
  delivered.min_cos 0.9985   delivered.mean_cos 0.9991
  next: route --workdir .../route apply --out .../art-edited.gguf

apply   exit 0  ok true
  candidate_sha256 efb0a622d2cbf1ecaa1de2ac08facb6e4e84a53da7e6799799fdb9284f44e58d
  output_sha256    efb0a622d2cbf1ecaa1de2ac08facb6e4e84a53da7e6799799fdb9284f44e58d
  bytes 36096   in_place false
  next: route --workdir .../route verify

verify  exit 0  ok true
  checks: fingerprint_recomputes ok true  ("4 of 11 claimed fields recomputed and match")
          untouched_bytes_identical ok true  {"identical": 2, "changed": [],
                                              "missing": [], "excluded_edited": 4}
  measured: {codec_fidelity: true, untouched_byte_identity: true,
             fingerprint_recomputes: true}
  pair: tensors_total 6, tensors_decoded 4
  next: route --workdir .../route certify

certify exit 0  ok true
  measured: {codec_fidelity: true, untouched_byte_identity: true,
             fingerprint_recomputes: true}
  claims: removal "not measured: codec fidelity and byte facts, not answers"
          retention "not measured: no capability suite was run"
          serve_config "not pinned: no server was started"
```

The pristine artifact is untouched by the whole run:

```
$ sha256sum /tmp/p3run/art.gguf /tmp/p3run/out/art-edited.gguf
9038f812d0d626c33fb62077c232a40513f50028956777404e5627158b6fd64f  /tmp/p3run/art.gguf
efb0a622d2cbf1ecaa1de2ac08facb6e4e84a53da7e6799799fdb9284f44e58d  /tmp/p3run/out/art-edited.gguf
```

`art-edited.gguf` is derived from the gate candidate (same sha256), 4 of 6 tensors
were re-encoded at the winner's storage type, and the 2 untouched tensors are
byte-identical to the input. `certify` still refuses to call removal measured —
the loop proves bytes, not answers.

### Cherry-pick of `0ad7656` was attempted and does not apply standalone

`0ad7656` (registry: the bundle path no longer imports torch at all) depends on
`registry.py` context that only exists after p1's earlier commit `05acb37`
("registry: refuse a plan key that names a path outside plans/"), which is 66
insertions / 17 deletions away from this branch's baseline:

```
$ git diff --stat 55e1f06 0ad7656^ -- jdewitt/registry.py
 jdewitt/registry.py | 83 +++++++++++++++++++++++++++++++++-----------------
$ git cherry-pick -x 0ad7656
CONFLICT (content): both modified: jdewitt/registry.py       -> aborted, tree clean
```

Resolving it by hand would have meant carrying p1's unreviewed `_plan_path` and
`safeio` changes into this branch, so the cherry-pick was aborted and the loop was
proven the other way instead. Note also what `0ad7656` does **not** change: the
bundle payload is still read by `safeio`'s validated `torch.load`, so after it the
torch-less box gets a typed refusal naming the extra rather than a working loop.
On this branch's baseline the same command fails differently:

```
$ python3 -m jdewitt.cli route --gguf .../art.gguf --workdir .../route \
      --bank verification/space/fixtures/bank-apply --entry applyfixture/f00l01-q8 survey
  File ".../jdewitt/registry.py", line 304, in unbundle_plan
    value = torch.load(io.BytesIO(payload_bytes), map_location='cpu', weights_only=True)
AttributeError: module 'torch' has no attribute 'load'
```

## `edit --conditional-spec`: the two-lane dispatch

Task 4.1's operator is a second `edit` implementation, and the two halves live in
different lanes. The split, as pinned by the coordinator:

| half | file | what it is |
|---|---|---|
| declaration | `jdewitt/arguments.py` (p1, commit `aedf284`/`301ba5f`) | `EDIT_FLAGS = {'conditional-spec': 'conditional_spec'}`, applied by `add_edit_arguments(subparsers)` to the `edit` subparser `cli.py` has already registered, called from the one builder `add_arguments(sub)` |
| writer + seam | `jdewitt/edit.py:1202` (p4) | `getattr(args, 'conditional_spec', None)` → `conditional_method(args, artifact)`, plus the sibling `conditional_edit(args, artifact, spec_path)` returning `command: edit` |
| dispatch | `jdewitt/cli.py` (this lane) | the branch below |

The branch, in `main()`:

```py
        elif args.command=='edit':
            # Two lanes meet here: the flag is declared on this subparser above, the
            # diode writer lives in edit.py behind getattr(args,'conditional_spec').
            # Exactly one of the two runs, and the envelope does not change shape.
            if getattr(args, 'conditional_spec', None) is not None:
                result=_conditional_edit(args)
            else:
                from .edit import edit_command
                result=edit_command(args)
```

It keys on **`args.conditional_spec`** — the same dest the seam reads, `Path`,
`None` by default — and on nothing about p4's file layout: `_conditional_edit`
imports `CONDITIONAL_METHOD`, `artifact_view`, `conditional_edit`,
`conditional_method` and `plan_edit` by name and calls them; it never assumes how
`edit.py` is organised around them.

The envelope is unchanged in both modes: `schema` stays `jdewitt-edit-plan-v1`,
`command` stays `edit`, the report keeps `methods`/`chosen`/`cost`/`output`/`next`
and gains only additive keys (`conditional`, and `applied` on a write). Exit codes
are unchanged: 0 with one JSON, and a refusal raises into the CLI's existing
`{"error": {code, type, message, command}}` envelope with exit 1.

`cli.py` deliberately does **not** declare `--conditional-spec`: two builders for
one option is an argparse conflict, and the flag's owner is the lane that owns the
seam. A comment at the `edit` subparser says exactly that.

### Verified in the merged configuration

With p1's `arguments.py` and p4's `edit.py` + `conditional*.py` present (copied
into this worktree for the run and removed again — `git status` shows only this
lane's three files), the flag lands on `edit` and nowhere else:

```
$ python -c "... build_parser()._actions ..."
edit      conditional_spec: True
generate  conditional_spec: False
score     conditional_spec: False
status    conditional_spec: False
$ python3 -m jdewitt.cli edit --help | grep conditional
                                      [--conditional-spec CONDITIONAL_SPEC]
  --conditional-spec CONDITIONAL_SPEC
```

Plan mode, on p4's committed 2-layer fixture (`hidden 128`, `intermediate 384`)
and a spec derived from its own gate rows (`layer 0`, `neuron 5`, `theta
0.52338`), writes nothing and reports the operator:

```
$ edit --gguf /tmp/cfix.gguf --conditional-spec /tmp/cspec.json
exit 0    schema jdewitt-edit-plan-v1   mode plan   chosen conditional-diode
methods: [('vocabulary', False, 'STATIC_FALLBACK'), ('conditional-diode', True, 'OK')]
conditional.detail: "layer 0 neuron 5: gate/up rows and down column rewritten;
                     {'gate': 'F16', 'up': 'F16', 'down': 'F16'}; no other byte moves"
conditional.gate:   {exact_base_output_when_gate_off: false, held_out_refusal_delivery: null,
                     benign_fire_rate: null, full_position_reload_kl: null}
conditional.plan:   {neuron: 5, qtypes: {gate: F16, up: F16, down: F16},
                     shapes: {gate: [384,128], up: [384,128], down: [128,384]},
                     compatibility: {hidden: 128, intermediate: 384, has_gate_bias: false,
                                     quantized: true, theta_representation: folded_into_gate_row}}
next: <interpreter> -m jdewitt.cli edit --gguf /tmp/cfix.gguf --conditional-spec
      /tmp/cspec.json --apply --out /tmp/cfix-edited.gguf
```

That `next` line parses under the live parser and its dest is the attribute the
dispatch keys on (`parse_args` → `conditional_spec=/tmp/cspec.json`, `apply=True`).

The spec's own refusals are reported, not overridden:

```
$ edit --gguf /tmp/cfix.gguf --conditional-spec /tmp/cspec-bad.json   (neuron 999)
exit 0   chosen null   next null
conditional: {ready: false, reason: REFUSED, detail: "neuron 999 outside intermediate width 384"}
$ edit --gguf /tmp/cfix.gguf --conditional-spec /tmp/cspec-w.json     (64-wide detector)
exit 0   chosen null   next null
conditional: {ready: false, reason: REFUSED, detail: "spec.detector is 64-wide, hidden is 128"}
```

`next` is null in that case on purpose: the plain plan's fallback chain is a
*different* operator, so offering it would answer a question the user did not ask.

Combining the operator with an axis source is refused before any read:

```
$ edit --gguf /tmp/cfix.gguf --conditional-spec /tmp/cspec.json --records /tmp/none.pt
exit 1
{"error": {"code": "INPUT_ERROR", "message": "--conditional-spec is its own operator and
 cannot be combined with --records: the diode rewrites one MLP neuron's gate/up/down
 slices, not a projected direction. Run them as two edits if both are wanted"}}
```

### `--apply` is wired and refuses: p4's writer leaves the input bytes in place

`edit.conditional_edit` calls `conditional_gguf.export_and_verify`, and that
function **reverts** the artifact as its own byte-exact-revert check:

```py
    report = apply_conditional_gguf(src, out, spec, ...)
    ...
    restored = revert_conditional_gguf(out, sidecar=sidecar)      # <- restores src rows
    after = verify_row_scope(src, out, spec, ...)
```

So after `--apply --out X`, `X` hashes to the *input*:

```
$ edit --gguf /tmp/cfix.gguf --conditional-spec /tmp/cspec.json --apply --out /tmp/cfix-edited.gguf
$ sha256sum /tmp/cfix.gguf /tmp/cfix-edited.gguf
0e2e5824e535b63e503e708257a742e756b92a0bd652ebd2d83f75eaa4138357  /tmp/cfix.gguf
0e2e5824e535b63e503e708257a742e756b92a0bd652ebd2d83f75eaa4138357  /tmp/cfix-edited.gguf
$ python -c "... conditional.json ..."
record source_sha256 0e2e5824e535b63e   record out_sha256 72d4dad948200538
```

The record describes an edited artifact; the file on disk is the original. The
dispatch therefore compares the two digests after the write and refuses rather
than printing an `applied` block for an unedited file:

```
exit 1
{"error": {"code": "INPUT_ERROR", "message": "conditional-diode left the output
 byte-identical to the input: /tmp/cfix-edited.gguf sha256 0e2e5824e535b63e... equals
 /tmp/cfix.gguf. The write reverted itself - edit.conditional_edit calls
 conditional_gguf.export_and_verify, which restores the source rows as its own
 byte-exact-revert check and consumes the sidecar it advertises. An --apply path needs
 the non-reverting writer (apply_conditional_gguf) plus the row-scope/realise gates;
 until then this command refuses instead of handing back an unedited file. ..."}}
```

**Next actor: p4.** The `--apply` half needs `conditional_edit` to write with
`apply_conditional_gguf` and then run the `verify_row_scope` /
`realise_conditional_rows` gates *without* the revert (the revert then has to move
to its own explicit command, or take the sidecar it wrote instead of consuming it).
Until that lands, `edit --conditional-spec SPEC --apply` refuses with the message
above and no artifact is mislabelled.

### Gate state in each configuration

| tree | `ruff` | `help_audit` | why |
|---|---|---|---|
| p1's `arguments.py` + p4's `edit.py`/`conditional*.py` present | 0 | **0**, `arguments_missing []` | the flag is declared, so the read is satisfied |
| this branch alone | 0 | **1**, `arguments_missing ["edit: conditional_spec"]` | `edit`'s handler reads a dest no parser here declares yet |

The audit is right in both rows and was not relaxed for the second one: on this
branch the diode dispatch is unreachable, and the audit says so. It becomes
`arguments_missing []` the moment `arguments.py` lands, which is what the first
row measures.

## What is deliberately not done

* **Board and packet are not executed by `run`.** They need a running
  `llama-server` and measured evidence; they are named in `not_run[]` with the
  exact command. Calling a board a certificate is the failure mode this project
  forbids.
* **No model, device or token anywhere in Phase 3.** The preflight states it
  (`model_loaded: false`) and the audit blocks it (`model_import_attempts: []`).
* **No new tests.** Verification is the repo's own scripts plus real command
  flows, per the project's policy.
* **`edit --conditional-spec … --apply` refuses**, because p4's writer leaves the
  input bytes in place (see above). The plan half works; the write half is p4's to
  fix and the dispatch will accept it as soon as the digests differ.

## Reproduce

```
ruff check jdewitt scripts
python3 scripts/help_audit.py
python3 scripts/evidence_map.py --check
python3 scripts/architecture_config_audit.py
python3 -m jdewitt.cli doctor --artifact verification/space/fixtures/fixture-2layer-f16.gguf --out /tmp/d
python3 -m jdewitt.cli run --model M --artifact verification/space/fixtures/fixture-2layer-f16.gguf --out /tmp/q --dry-run
python3 -m jdewitt.cli route --gguf verification/space/fixtures/fixture-2layer-f16.gguf --workdir /tmp/r survey
python3 -m jdewitt.cli commands
```

The 3.3 precondition work, both directions:

```
# A: tensor-only fixture — the line carries its precondition, and pasting it refuses by name
python3 -m jdewitt.cli edit --gguf verification/space/fixtures/fixture-2layer-f16.gguf | jq -r '.next[0]'
python3 -m jdewitt.cli vocab-centroid --weights verification/space/fixtures/fixture-2layer-f16.gguf \
    --out /tmp/f.gguf --mode centroid-orthogonal --apply     # ARTIFACT_METADATA_MISSING, exit 1
# B (in-clone control): a committed artifact whose header carries tokenizer.ggml.tokens
python3 -m jdewitt.cli vocab-remap --list --artifact verification/vocab-remap/vocab/ggml-vocab-gpt-2.gguf   # exit 0
# B (full loop, external model): probe = that model's tokenizer header + one 8-wide F16 tensor
python3 - <<'PY'
import numpy as np
from jdewitt import ggufio
from jdewitt.vocabremap import read_tokenizer
src = read_tokenizer('/mnt/ssd/hermes/models/q3-4b-base-q8.gguf')   # not in the clone
rows = np.random.default_rng(0).standard_normal((len(src['tokens']), 8)).astype(np.float16)
# real rows, not zeros: the table needs a non-zero denial-vs-compliance mean to have an axis
ggufio.write_gguf('/tmp/qwen3-head.gguf',
                  {'general.architecture': 'qwen3', 'general.name': 'p3-metadata-probe',
                   'tokenizer.ggml.model': src['model'], 'tokenizer.ggml.pre': src['pre'] or 'qwen2',
                   'tokenizer.ggml.tokens': src['tokens'],
                   'tokenizer.ggml.merges': src['merges'],
                   'tokenizer.ggml.eos_token_id': 151645},
                  [('token_embd.weight', [8, len(src['tokens'])], 1, rows.tobytes())])
PY
python3 -m jdewitt.cli edit --gguf /tmp/qwen3-head.gguf | jq -r '.next[]'   # no '#', run both lines
```
