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

**Labelled unmeasured:** no axis source is committed for the fixture artifact, so
`route plan/gate/apply/verify` were not executed end to end here. The bank fixture
that would drive them (`verification/space/fixtures/bank-apply/`) reaches
`registry.unbundle_plan`, which needs a working `torch.load`; the interpreter used
for these runs has a torch install without that attribute, so that path reported
`AttributeError`. That is a property of this interpreter, not a pass.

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
arguments_missing []      entry_points_missing []   next_checked 38   next_unparsable []
```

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

## What is deliberately not done

* **Board and packet are not executed by `run`.** They need a running
  `llama-server` and measured evidence; they are named in `not_run[]` with the
  exact command. Calling a board a certificate is the failure mode this project
  forbids.
* **No model, device or token anywhere in Phase 3.** The preflight states it
  (`model_loaded: false`) and the audit blocks it (`model_import_attempts: []`).
* **No new tests.** Verification is the repo's own scripts plus real command
  flows, per the project's policy.
* **The full `plan → gate → apply → verify` chain is unproven on this machine**
  for the reason given in 3.1; it needs a working `torch` or a bank bundle that
  does not require one.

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
