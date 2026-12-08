# Dogfood report — dogfood-agent (agent-operator persona)

**What I measured.** Installed wheel `jdewitt 0.2.0`
(`/home/dario/.local/lib/python3.14/site-packages/jdewitt/`, installed from
`jdewitt-master/docs/releases/v0.2.0/jdewitt-0.2.0-py3-none-any.whl`, built 16:15).
`jdewitt-master` HEAD `d1e4a29`; canonical repo HEAD `11a847b`. The installed tree reports
`checkout_digest 155ff2f8…552c` (see `jdewitt about`) and `upstream_revision: null`, so the
artifact under test cannot be pinned to a commit from inside the tool — see F13.
Interpreter `/usr/bin/python3` 3.14.8 (what the emitted `exact_command` strings use).
Test artifact `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf` (qwen3, 36 layers, hidden 2560,
Q8_0/F32, 4 280 403 488 bytes) plus the synthetic fixtures from `jdewitt layout-fixtures`.
Everything ran in `/home/dario/.hermes/cache/scratch/dogfood-dogfood-agent/`. Nothing in the
repo was modified except this file. Caveat for the lane owners: the canonical worktree has
**uncommitted modifications to `jdewitt/cli.py`** (also export_smoke.py, hubcensus.py,
rewrite.py) while I tested the installed wheel built at 16:15 — so a fix for F1 may already be
in flight in a tree I did not test. Every finding below is a statement about the *installed*
artifact, which is what a user's agent actually drives.

**Independent corroboration.** `dogfood-fresh.md` finding 1 reports the same
`quickstart --dry-run` traceback at the same site (different artifact, own venv), and
`dogfood-docs.md` F10 reports the README's "route runs with no torch" claim against a
`route survey --records` step that needs it. Where we overlap I am reporting the *agent-facing
consequence* (a code to branch on), not re-reporting the bug.

**Method.** Every flow was scripted (bash + `subprocess`). I never read prose output: I parsed
stdout as JSON, branched on exit codes (`commands().exit_codes` = 0/1/2/3) and on
`error.code`, and executed the strings the tool emits in `next`, `contract.exact_command`,
`decision.options[].command` and `blockers[].next` **verbatim**, as the advertised contract
says to (`workflows.agent_path.note`: *"Each step emits one JSON; its next field is the command
to run."*). Invariants asserted: documented field present when documented; distinct exit code
per failure class; stdout parseable with no interleaved text; emitted command is valid input;
re-running a step is idempotent or refuses with a code.

Headline: **16 findings — 2 BLOCKS-TASK, 8 MISLEADS, 6 FRICTION — and 12 of the 16 are about the
emitted `next`/decision block, the exit-code contract, or preflight honesty, not about the
numerics.** The JSON-only discipline holds
(no banner, no progress bar, no warning on stdout in ~300 invocations; stderr is a single
JSON envelope in every failure except F1). What fails is *what the JSON says*.

---

## Findings

### F1 [BLOCKS-TASK] The advertised one-command alias crashes with a bare traceback in `--dry-run`
```
command: /usr/bin/python3 -m jdewitt.cli quickstart --artifact /mnt/ssd/hermes/models/q3-4b-base-q8.gguf --out /tmp/qs2 --dry-run
expected: the same shape as `run --dry-run`, which the tool describes as the alias of
          `quickstart` and which returns exit 1 + {"ok":false,"blockers":[{"code":"NO_AXIS_SOURCE",…,"next":…}]}.
          `commands().workflows.one_command.alias` literally emits
          "/usr/bin/python3 -m jdewitt.cli quickstart --artifact ART --out DIR".
actual: exit 1, stdout empty (0 bytes), stderr a Python traceback:
          Traceback (most recent call last):
            File "/home/dario/.local/lib/python3.14/site-packages/jdewitt/cli.py", line 2720, in main
              if args.set:
                 ^^^^^^^^
          AttributeError: 'Namespace' object has no attribute 'set'
        No code, no envelope, nothing for an agent to branch on.
failure shape: BARE TRACEBACK
repro: /usr/bin/python3 -m jdewitt.cli quickstart --artifact <any-existing.gguf> --out /tmp/x --dry-run
notes: without --dry-run the same argv returns a proper typed refusal (INPUT_ERROR, "run needs
       --model MODEL …"), and `run --artifact … --dry-run` works. So the crash is specific to the
       one flag the docs describe as "touches nothing" — the safe mode is the broken one.
       `commands().workflows.one_command.note` promises "--dry-run prints the staged plan, the
       token/disk budget and the blockers and touches nothing" for this alias; it does not.
```

### F2 [MISLEADS] `verify` returns the same exit code for "identical" and "these two artifacts differ"
```
command: /usr/bin/python3 -m jdewitt.cli verify --pristine /tmp/ver/a.gguf --edited /tmp/ver/c.gguf
         # a.gguf and c.gguf differ by exactly one byte at offset 371593 of 530848
expected: `commands().exit_code_notes["3"]` defines exit 3 as "nothing to compare — the run is
          complete and correct but there is no fingerprint to check against … Not a failure:
          nothing was contradicted". An artifact that measurably differs from its pristine is
          the opposite of that; an agent that branches on the exit code will treat a changed
          artifact as "nothing to report".
actual: exit 3. stdout: verdict "unverifiable", reason "no fingerprint in the edited file
        metadata, no --claim, no .jdewitt-claim.json sidecar and no revert sidecar; recomputed
        values are reported but there is nothing to compare", and — in the very same document —
        "changed": [{"name":"blk.2.attn_output.weight","from_type":"F32","to_type":"F32",
        "delta_norm":0.0002,"rel_delta":3e-06}], fingerprint.changed_set_sha256 a7e688ab…,
        fingerprint.edited 1, untouched 45.
        The identical pair (`--pristine a.gguf --edited a.gguf`) also returns exit 3, verdict
        "unverifiable", changed []. Two materially different outcomes, one exit code, one verdict,
        distinguished only by a nested array an agent has to know to read.
failure shape: SILENT WRONG RESULT
repro: cp a.gguf c.gguf; flip one byte at 0.7*size; run verify on (a,a) and on (a,c); both exit 3.
notes: the fix is a distinct exit code or verdict for "differences measured, no claim attached"
       ("changed"/"no_claim") vs "identical, no claim attached". Also `verify` is one of the
       commands with no published output schema (see F12) so there is nothing to diff against.
```

### F3 [MISLEADS] Preflight goes green (exit 0, ok true, blockers []) on a toolchain the next step refuses to use
```
command: /usr/bin/python3 -m jdewitt.cli doctor --artifact /mnt/ssd/hermes/models/q3-4b-base-q8.gguf --out /tmp/wd-doc4
expected: exit 1 with a blocker, per `commands().workflows.preflight.note`: "Every blocker carries
          a next command; exit 1 when any fires." In this interpreter `import torch` succeeds but
          the module is a hollow namespace (`AttributeError: module 'torch' has no attribute
          '__version__'`), which is exactly the class .swarm/FACTS.md warns about.
actual: exit 0, "ok": true, "blockers": [], "warnings": [], "blocker_count": 0,
        "extras": {"torch": {"installed": true, "version": null, "required": false,
        "checked": "importlib.metadata + find_spec (not imported)"}}.
        The first step that needs torch then refuses with a *different* verdict:
        `route … plan` → AXES_UNREADABLE "the torch this interpreter imports is not a usable
        build (None)". `jdewitt about` in the same interpreter reports dependencies.torch: null,
        i.e. the tool already knows the dependency is absent on one surface and calls it
        installed-and-fine on the other.
failure shape: SILENT WRONG RESULT (success exit code on a failed preflight)
repro: /usr/bin/python3 -m jdewitt.cli doctor --artifact <ART> --out /tmp/d  → exit 0, ok true
       /usr/bin/python3 -m jdewitt.cli route --workdir /tmp/wd --axes <any.npy> plan → exit 1 AXES_UNREADABLE
notes: `version: null` + `installed: true` is the only hint and nothing documents it. An agent
       checks `ok`/`blockers`/exit code — all three say go. Suggest a blocker code
       (EXTRA_UNUSABLE / TORCH_HOLLOW) whenever metadata exists but the module is unusable, and
       make `installed` reflect importability or be renamed `metadata_present`.
```

### F4 [MISLEADS] `--records` / `--axes` refusals blame torch regardless of the operand, and the repair hint they give is rejected by the same tool
```
command: /usr/bin/python3 -m jdewitt.cli route --workdir rt1 --records /tmp/nope.pt plan
expected: a refusal about the operand I passed. /tmp/nope.pt does not exist; FILE_NOT_FOUND is in
          the registry and is what `route --gguf <missing>` returns for a missing path.
actual: exit 1, code RECORDS_UNREADABLE, message
        "RECORDS_UNREADABLE: RecordsUnreadable: RECORDS_UNREADABLE: <memory>: the torch this
        interpreter imports is not a usable build (None); install the "fit" extra or convert the
        file to .npy/.npz", next → `route --workdir rt1 survey`.
        The nonexistent path is never mentioned; the operand is recorded as `<memory>`.
        Following the hint: `--axes axis.npy` (a real 2560-float32 .npy, 10368 bytes) returns
        exit 1 code AXES_UNREADABLE with the identical text — "…or convert the file to
        .npy/.npz" — on a file that is already .npy.
failure shape: TYPED REFUSAL with code (RECORDS_UNREADABLE / AXES_UNREADABLE) whose message is
               false about the cause and whose repair action cannot clear it
repro: /usr/bin/python3 -m jdewitt.cli route --workdir rt1 --records /tmp/nope.pt plan
       /usr/bin/python3 -m jdewitt.cli route --workdir rt1 --axes axis.npy plan   (any .npy/.npz)
notes: an agent reads "install the fit extra" and starts a multi-GB install to fix a typo'd path.
       Either probe existence first (FILE_NOT_FOUND) or say "torch is unusable, so the operand
       was not opened" — and drop "/or convert to .npy/.npz" unless it actually changes the outcome.
```

### F5 [BLOCKS-TASK] The `next` chain does not terminate: `plan` sends you to `survey`, `survey` sends you to an unmarked template
```
command: /usr/bin/python3 -m jdewitt.cli route --workdir rt1 plan
expected: "its next field is the command to run" (workflows.agent_path.note). Following it should
          either clear the refusal or refuse differently.
actual: exit 1, code ROUTE_INPUT, message "…plan needs one axis source and none is attached to
        this route… Run the next command: the survey names the exact `capture` line that produces
        the records", next = "/usr/bin/python3 -m jdewitt.cli route --workdir rt1 survey".
        Running that next succeeds (exit 0) and emits next =
          "/usr/bin/python3 -m jdewitt.cli capture --model '<HF-CHECKPOINT>' --suite '<suite.jsonl>'
           --out rt1/records.pt --ctx-size 4096 --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf"
        — a shell-quoted *template*, not a command. Re-running `plan` after following `next`
        returns the byte-identical refusal (verified over two rounds), so the loop is closed.
        Nothing in the JSON marks `next` as a template (no `next_needs`, no placeholder field);
        `contract.exact_command` and `decision.options[].command` carry the same placeholders.
failure shape: TYPED REFUSAL with code ROUTE_INPUT whose `next` re-enters the same refusal
               (machine-actionable loop = agent-visible HANG), then a template with no marker
repro: workdir with a completed survey and no axis source:
       route --workdir rt1 plan            → ROUTE_INPUT, next=survey
       route --workdir rt1 survey          → exit 0, next=capture --model '<HF-CHECKPOINT>' …
       route --workdir rt1 plan            → identical ROUTE_INPUT  (loop)
notes: the honest shape here is `{"next":null,"next_blocked":{"code":"NO_AXIS_SOURCE",
       "requires":["--records","--axes","--bank","--delta-gguf"],"template":…}}`. `run --dry-run`
       already models this well (blockers[].code = NO_AXIS_SOURCE) — route's stage refusals don't.
```

### F6 [MISLEADS] The status contract advertises refusal codes the step does not produce
```
command: /usr/bin/python3 -m jdewitt.cli route --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf --workdir ./rt-fresh
expected: contract.refusal_codes for the step I am on is the set of codes that step can emit.
actual: contract.refusal_codes = [{"code":"ROUTE_INPUT",…},{"code":"FILE_NOT_FOUND",…}].
        The step then, on an unparseable/truncated artifact, emits INPUT_ERROR instead:
          printf 'GGU' > /tmp/trunc.gguf
          jdewitt gguf-inspect /tmp/trunc.gguf  → exit 1, {"code":"INPUT_ERROR","type":"ValueError",
          "message":"When changing to a larger dtype, its size must be a divisor of the total size
          in bytes of the last axis of the array."}
        `jdewitt doctor` on the same file gives the *correct* diagnosis and a next command:
        blockers[0] = {"code":"ARTIFACT_NOT_GGUF","message":"artifact header could not be parsed as
        GGUF","next":"… gguf-inspect …"} — but gguf-inspect itself returns the numpy message.
failure shape: SILENT WRONG RESULT (advertised code set ≠ emitted code set; message describes a
               dtype operation, not the file, and names neither the file nor the problem)
repro: printf 'GGU' > /tmp/trunc.gguf; /usr/bin/python3 -m jdewitt.cli gguf-inspect /tmp/trunc.gguf
notes: two surfaces diagnose the same corrupt file differently; the one an agent is told to run
       (`next` = gguf-inspect) is the one that gives the useless answer. ARTIFACT_NOT_GGUF should
       be what gguf-inspect and route emit.
```

### F7 [MISLEADS] `decision.options[]` drops the honesty labels by omission, so an unmeasured route reads as ungated
```
command: /usr/bin/python3 -m jdewitt.cli route --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf --workdir ./rt-fresh
expected: every option in a decision block carries the same keys (the tool's own contract,
          route.py, offers each option with "expected effect, cost and risk"; schema
          route.command.json types decision only as {"type":"object"} so nothing is enforced).
actual: on first contact (state.stage "none"):
          options[0] = {id:"survey", label, command, why, expected}          ← no "gated", no "cost"
          options[1] = {id:"edit",   label, command, why}                    ← no "expected", no "gated"
        after a survey:
          options[0] = {id:"capture", …, why, expected, gated:"needs the 16-bit checkpoint and a
                        compute device; the route never fits blind"}
          options[1] = {id:"static",  …, why, expected, gated:"removal is GATED behind a serve
                        this command never starts"}
        So `gated` exists on some options and simply isn't there on others. An agent that renders
        `opt.get("gated")` shows nothing for the one-shot `edit` route — the route whose own
        output says removal_measured: false and "removal is GATED behind a serve".
        `decision` never carries `cost` or `risk` on any option, though docs/FACTS describe the
        decision block as offering cost and risk.
failure shape: SILENT WRONG RESULT (a missing key reads as "no constraint")
repro: fresh workdir → route --gguf ART --workdir ./fresh  (compare decision.options to the same
       block after `survey`)
notes: absence must mean absence: emit "gated": null (or false) and "expected": null everywhere,
       and type them in route.command.json so drift fails the command the way the scope line
       claims ("anything marked schema_enforced fails its own command if the writer drifts").
```

### F8 [MISLEADS] Same missing precondition: a typed refusal in `route`, a silent exit-0 empty plan in `edit`
```
command: /usr/bin/python3 -m jdewitt.cli edit --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf
expected: the same verdict `route plan` gives for the same state (no records/axes/bank/delta):
          exit 1, code ROUTE_INPUT, "plan needs one axis source and none is attached to this route".
actual: exit 0. Document: schema jdewitt-edit-plan-v1, mode "plan", "chosen": null, "plan": null,
        "cost": null, "gate": {…}, "methods":[ one row, rank "fallback", ready false,
        detail "the vocabulary writers are static row/grammar edits, not an artifact edit;
        `edit --apply` does not run them" ], notes ["…"], next = [two commands].
        There is no "ok" key at all (edit.command.json has no `ok` property), so "did this
        command decide anything?" is only answerable by knowing that chosen=null means no.
failure shape: SILENT WRONG RESULT (exit 0 for "nothing was decided", where the sibling verb
               refuses with a code)
repro: /usr/bin/python3 -m jdewitt.cli edit --gguf <ART>        → exit 0, chosen null, plan null
       /usr/bin/python3 -m jdewitt.cli route --workdir rt1 plan → exit 1, ROUTE_INPUT
notes: whichever verdict is right, it should be one verdict. An agent that gates on exit codes
       will report "the tool planned an edit" for a document whose plan is null.
```

### F9 [MISLEADS] `next` is a string in some commands and an array in others, and the schemas don't say
```
command: /usr/bin/python3 -m jdewitt.cli edit --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf
expected: one type for the field the whole agent path hinges on.
actual: route      → next: "/usr/bin/python3 -m jdewitt.cli route … survey --gguf …"   (string)
        doctor     → next: "/usr/bin/python3 -m jdewitt.cli route … survey …"         (string)
        run        → next: "…capture …"                                               (string)
        error      → error.next: "…route … survey"                                    (string)
        edit       → next: ["…vocab-centroid … --apply", "…verify … --sidecar …"]     (array)
        Published types: doctor.command.json properties.next = {"type":"string","nullable":true};
        route.command.json and edit.command.json properties.next = {} (unconstrained).
        `run(doc["next"])` works on route/doctor/run and raises on edit. The parent doc
        (workflows.agent_path) describes `next` in the singular: "its next field is the command
        to run".
failure shape: SILENT WRONG RESULT (same field name, incompatible type, no discriminator)
repro: compare `edit --gguf ART` with `route --gguf ART --workdir X` on the `next` key.
notes: either always an array of commands, or add `next_kind`, or at minimum type both schemas.
```

### F10 [MISLEADS] The emitted resume command carries a cwd-relative workdir, so replaying it from another cwd silently forks the route
```
command: cd /tmp/probe-cwd && /usr/bin/python3 -m jdewitt.cli route --workdir rt1 survey --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf
expected: the tool's own `next`/`contract.exact_command` (both of which spell `--workdir rt1`
          exactly as I typed it) should be replayable, or should refuse because that workdir is
          not the one it belongs to.
actual: exit 0, "ok": true, "state": {"workdir":"rt1","steps_done":["survey"],"artifact":…},
        and a brand-new /tmp/probe-cwd/rt1/route.json. No warning, no code, no mention that the
        real route lives elsewhere. An agent resuming from a different cwd believes it resumed;
        it actually started a second route and will report steps_done from the wrong tree.
        `state.workdir` is stored as the literal argument (relative), not the resolved path.
failure shape: SILENT WRONG RESULT (state fork reported as a resume)
repro: in dir A: route --workdir rt1 --gguf ART survey; then in dir B: route --workdir rt1 survey --gguf ART
notes: resolve and store the absolute workdir in the state and in emitted commands (the tool
       already knows it), or refuse when --workdir is relative and the state's absolute path
       differs from the resolved one.
```

### F11 [FRICTION] `INPUT_ERROR` is a catch-all that swallows every distinct repair, and `command` is missing from argument errors
```
command: /usr/bin/python3 -m jdewitt.cli gguf-meta /mnt/ver/a.gguf /tmp/ver/m1.gguf --set 'general.name="test2"'   (output exists)
expected: a distinct, branchable code per class. The tool publishes 194 codes in `commands().error_codes`
          and every one of them is explainable (`explain-error <CODE>` → exit 0, JSON, all 194 verified).
actual: INPUT_ERROR is what you get for at least four unrelated situations, all exit 1:
          - output path already exists:  {"code":"INPUT_ERROR","type":"ValueError","message":"/tmp/ver/m1.gguf already exists"}
          - truncated/corrupt artifact:  {"code":"INPUT_ERROR","type":"ValueError","message":"When changing to a larger dtype, …"}
          - missing GGUF tokenizer:      {"code":"INPUT_ERROR","type":"ValueError","message":"…: no tokenizer.ggml.tokens array in the GGUF metadata"}
          - unknown error code lookup:   {"code":"INPUT_ERROR", "message":"Unknown error code 'NOT_A_CODE'; known codes: …"}
        The 194-code registry is bypassed by the refusals an agent hits most often, so the only
        way to tell them apart is to regex English prose.
        Separately, the documented envelope is {"code","type","message","command"} but exit-2
        argument errors omit `command`:
          {"error": {"code": "ARGUMENT_ERROR", "type": "ArgumentError", "message": "…"}}
        so `err["command"]` raises on exactly the failure class an agent sees most (bad argv).
failure shape: TYPED REFUSAL with code (INPUT_ERROR) that carries no branchable meaning;
               documented field (`command`) absent
repro: gguf-meta twice with the same output path; `jdewitt explain-error NOT_A_CODE`;
       `jdewitt edit --bogus-flag` (exit 2, no `command` key).
notes: "output exists" deserves OUTPUT_EXISTS (it is the one refusal an idempotency-aware agent
       must not treat as fatal); corrupt-vs-missing deserves the codes doctor already uses
       (ARTIFACT_NOT_GGUF / FILE_NOT_FOUND).
```

### F12 [FRICTION] The published-output-schema story covers a minority of the surface, and the discovery commands don't follow their own envelope
```
command: /usr/bin/python3 -m jdewitt.cli schemas
expected: `commands().scope` says "anything marked schema_enforced fails its own command if the
          writer drifts"; an agent should be able to validate any command's document against a
          published schema and diff versions between releases.
actual: 140 commands, 82 schema files, and only 22 schemas keyed by properties.command.const.
        `verify`, `gguf-meta`, `vocab-centroid`, `board`, `quickstart`, `capture`, `fit`, `board`
        and 110 others have no schema keyed to the document they emit. Two of the ones I ran emit
        documents with no `schema`, no `command` and no `ok` at all:
          verify     → keys: pristine, edited, tensors_*, fingerprint, changed, metadata, verdict,
                        claim_source, reason          (no version string anywhere)
          gguf-meta  → keys: input, output, changes, header_bytes_before, data_base_after, …
        and the discovery commands (`about`, `methods`, `architectures`, `commands`, `schemas`)
        have no `schema`/`ok` either, so "validate .schema on every document" — the invariant an
        agent builds first — fails on first contact.
failure shape: SILENT DIFFERENCE (no marker distinguishes "this document has a contract" from
               "this document has none"; verify's shape can change without a version bump)
repro: jdewitt schemas  → count files and command.const entries; jdewitt verify …; jdewitt gguf-meta …
notes: a one-line "schema": "jdewitt-verify-v1" in verify costs nothing and makes the output
       diffable across releases, which is exactly the property this tool asks its own evidence
       to have.
```

### F13 [FRICTION] Provenance cannot name a commit, which is the project's own first rule
```
command: /usr/bin/python3 -m jdewitt.cli about
expected: a revision identifier. .swarm/FACTS.md opens with "state the commit you measured" and
          notes four wasted rounds from claims true of one tree and false of another.
actual: version "0.2.0", tool_manifest_digest 155ff2f8…, upstream.inspected_revision null, and
        `commands().tool.upstream_revision` null. Nothing maps the digest to a git commit and
        nothing in the tool reports one. Two builds of different trees can both say 0.2.0
        (the wheel I measured was built 16:15; jdewitt-master HEAD is a 19:40 commit).
failure shape: SILENT DIFFERENCE (reports differ by digest only, so a reader cannot cite a commit)
repro: jdewitt about; jdewitt commands | jq .tool
notes: emit git rev-parse output at build time (the wheel is built from a worktree that has it).
```

### F14 [FRICTION] A multi-minute write emits nothing, and a killed run leaves a complete-looking artifact
```
command: /usr/bin/python3 -m jdewitt.cli vocab-centroid --weights /mnt/ssd/hermes/models/q3-4b-base-q8.gguf --out ./edited.gguf --mode centroid-orthogonal --apply
expected: either a progress signal on stderr, or a partial-output marker, so a caller with a
          timeout can tell "slow" from "stuck" and can tell a half-written file from a finished one.
actual: stdout stays empty until exit (it is one JSON document at the end), stderr empty.
        On this box (which was also running an unrelated 27B edit) the run did not finish inside
        120 s; when I killed it at the timeout, `edited.gguf` was already 4 280 403 488 bytes —
        full size, sidecar written — with no JSON, no marker, nothing distinguishing it from a
        completed write. A second run (backgrounded, 4.28 GB again) also produced no output.
        Note `gguf-meta` refuses to overwrite an existing output ("already exists"), so a killed
        run can also poison the retry path.
failure shape: HANG-shaped from the caller's side (no output for the whole operation), and a
               SILENT partial artifact afterwards
repro: run the command above with a 120 s timeout, then `ls -la edited.gguf`
notes: a "\rprogress: 62%" line on stderr would be enough, and does not break the JSON contract
       because stdout stays clean. Timings on this box are not a benchmark: it was loaded.
```

### F15 [FRICTION] Small inconsistencies that cost an agent a round trip each
```
command: (a) /usr/bin/python3 -m jdewitt.cli route --workdir /tmp/stale/wd gate   # after mutating the artifact
         (b) /usr/bin/python3 -m jdewitt.cli route --gguf ART --workdir ./fresh
expected: (a) the same staleness gate that `plan` applies (it does refuse ROUTE_STALE correctly,
          with a correct next command — that part is good); (b) `contract.expected_output` to be
          what the document actually contains.
actual: (a) `gate` returns ROUTE_ORDER "plan needs a survey of the same workdir first",
        next → `plan`, whose next → `survey`. Two hops to learn the artifact is stale; the
        ROUTE_STALE check is applied non-uniformly across stages.
        (b) contract.expected_output says "the artifact view, the stages already done, the stages
        remaining and their exact commands"; the document carries `next` (one command) and two
        options, `evidence.route_steps` holds stage *names* only (no commands). The promised
        per-stage command list is not in the document.
failure shape: TYPED REFUSAL with code (ROUTE_ORDER instead of ROUTE_STALE); documented content
               absent (contract.expected_output)
repro: cp fixture; route survey; append 16 bytes to the artifact; route gate → ROUTE_ORDER
notes: also cosmetic, same family: message prefixes are doubled
       ("RECORDS_UNREADABLE: RecordsUnreadable: RECORDS_UNREADABLE: <memory>: …"), a records path
       that was never opened is reported as "<memory>", and `commands()` names three required
       arguments with the wrong token (`specs` vs argparse metavar `NAME=DELTA.NPY`, `-o` vs
       `-o/--output`, `families` vs `SUITE BEFORE AFTER …`) — harmless for an agent that passes
       values positionally, wrong for one that reads the flag table literally.
```

### F16 [FRICTION] The route decision block emits one output path for two different methods, so the revert sidecar collides
```
command: /usr/bin/python3 -m jdewitt.cli edit --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf
expected: two routes that write different edits should not default to the same --out.
actual: methods[0].commands (all under the single "vocabulary" method) include
          vocab-centroid --weights ART --out ART-edited.gguf --mode centroid-orthogonal --apply
          vocab-delete   --weights ART --out ART-edited.gguf --apply
        and the route decision block's "static" option emits the same ART-edited.gguf. The
        byte-exact revert sidecar is named from that path (edited.gguf.revert.npz), so running a
        second method replaces the first method's output and its revert sidecar.
failure shape: (not exercised end to end — labelled as an emitted-command collision I did not run)
repro: compare the emitted `--out` values in `edit --gguf ART` (methods[0].commands) with the
       decision block's static option in `route --gguf ART --workdir X`
notes: I did not test overwrite semantics (a 4.28 GB write per trial); `gguf-meta` refuses on an
       existing output, the vocab writers' behavior on an existing --out is unverified. Either way
       the default names should carry the method.
```

---

## What worked (so the report is usable, not just adversarial)

- **Stdout discipline is real.** ~300 invocations: stdout was pure JSON or empty, stderr empty on
  success. No banner, no progress bar, no warning interleaved. This is the thing most CLI tools
  get wrong and this one gets right.
- **argparse failures are JSON, not prose.** Exit 2 + `ARGUMENT_ERROR` envelope for every bad-flag
  case I tried, including an unknown subcommand and an unknown step. `--json` (an agent's reflex)
  fails honestly with exit 2 rather than being silently accepted.
- **The error registry is complete and self-explaining.** All 194 documented codes answer
  `explain-error` with exit 0 and JSON carrying `meaning` and `agent_action`. No code in
  `commands().error_codes` is a dead entry.
- **`EXTRA_MISSING` is the model refusal**: code + `package` field + the install line + "nothing
  was loaded, nothing was written". An agent can act on it without reading prose.
- **`ROUTE_STALE` works** and its `next` is correct (re-survey with the artifact). **`gguf-meta`
  refuses to overwrite an existing output.** **`layout-fixtures`** is a genuinely useful
  agent-friendly on-ramp (toy GGUF fixtures, `expect_pass` + measured outcome per fixture).
- **`run --dry-run` is the best surface in the tool**: exit 1, `ok:false`, and
  `blockers[{"code":"NO_AXIS_SOURCE","message","next"}]`. That is the shape every other refusal
  should copy.
- **The argument table is accurate.** Cross-checking all 140 commands' documented `required`
  flags against the real parser found no case of "documented optional but actually required".

## Limits of this pass

- `route plan/gate/apply/verify/certify` and every behavioural claim were **unreachable** in this
  interpreter (no usable torch). I did not install the `[fit]` extra (multi-GB, and the refusal
  text is the thing under test). So: no claim here about the numerics, the codec gate, or the
  certificate; F3/F4 are about the refusal *path*, which is what an agent hits first.
- I ran one 4.28 GB static write, twice; neither finished inside my window (F14). Timings are
  contaminated by an unrelated 27B edit running on the box.
- I did not test `board`, `report`, `judge`, `publish`, or anything needing a served model.
- Repo read-only was respected; scratch dir
  `/home/dario/.hermes/cache/scratch/dogfood-dogfood-agent/` holds every input/output quoted above.

## Severity-ordered top findings

1. **F1 BLOCKS-TASK** — `quickstart … --dry-run` = bare `AttributeError` traceback; the advertised alias of the one-command flow, in its "touches nothing" mode.
2. **F5 BLOCKS-TASK** — the `next` chain loops (`plan`→`survey`→`plan`) and then hands a shell-quoted `<HF-CHECKPOINT>` template with no marker.
3. **F2 MISLEADS** — `verify` exits 3 both for identical files and for a file that differs by one byte; documented meaning of 3 ("nothing was contradicted") is false in the second case, and the difference is only in a nested `changed[]`.
4. **F3 MISLEADS** — `doctor` exit 0 / `ok:true` / `blockers:[]` / `warnings:[]` while `torch` is a hollow namespace that the very next step refuses to use; `about` in the same interpreter already reports `torch: null`.
5. **F4 MISLEADS** — `--records`/`--axes` refusals always blame torch, never the operand (`/tmp/nope.pt` → "torch … not a usable build"), and the repair hint ("convert to .npy/.npz") is rejected by the same tool on a .npy.
6. **F6 MISLEADS** — `contract.refusal_codes` advertises `FILE_NOT_FOUND`/`ROUTE_INPUT`; a corrupt artifact emits `INPUT_ERROR` with a raw numpy message, while `doctor` diagnoses the same file correctly as `ARTIFACT_NOT_GGUF`.
7. **F7 MISLEADS** — `decision.options[]` omits `expected` and `gated` on some options, so the one-shot `edit` route reads as ungated while its own document says removal is GATED; `cost`/`risk` never appear.
8. **F8 MISLEADS** — same missing axis source: `route plan` → exit 1 `ROUTE_INPUT`; `edit --gguf` → exit 0 with `chosen:null`, `plan:null` and no `ok` field.
9. **F9 MISLEADS** — `next` is a string (route/doctor/run/errors) and an array (edit); schemas type it `{}` for route/edit, `string|null` for doctor.
10. **F10 MISLEADS** — emitted `--workdir rt1` is cwd-relative; replaying the tool's own command from another cwd forks the route and reports `ok:true, steps_done:["survey"]`.
11. **F11 FRICTION** — `INPUT_ERROR` catch-all (output-exists / corrupt GGUF / no tokenizer / unknown code), and exit-2 envelopes omit the documented `command` key.
12. **F12 FRICTION** — 22 of 82 schemas keyed by `command.const`; `verify`/`gguf-meta` documents carry no `schema`/`command`/`ok` at all, so they cannot be version-diffed.
13. **F13 FRICTION** — no commit is reported anywhere (`upstream_revision: null`), against the project's own "state the commit" rule.
14. **F14 FRICTION** — no progress output for a multi-minute 4.28 GB write; a killed run leaves a full-size artifact with no marker.
15. **F15/F16 FRICTION** — `gate` says `ROUTE_ORDER` where `plan` says `ROUTE_STALE`; `contract.expected_output` promises per-stage commands the document does not carry; two methods default to one `--out` (and one revert-sidecar name).

---

# ROUND 2 — the findings became a gate, and the torch hole got a recipe

Nothing in round 1 is re-reported here. Every item below is new work: a re-runnable checker, its
baseline, proof that it flips on a fix, two new findings the gate and the GPU lane produced, and
the measured status of my round-1 items per tree (appended to `.swarm/DOGFOOD-QUEUE.md`).

## 1. The deliverable: `scripts/dogfood_agent_contract.py`

Fourteen mechanical assertions over the agent contract, no model, no GPU, no network:

| check | asserts | queue |
|---|---|---|
| CHK-01 | every invocation: stdout is exactly one JSON document, or empty + a JSON envelope on stderr; exit ∈ `commands().exit_codes` | F1, F18 |
| CHK-02 | no Python traceback ever reaches stdout or stderr | F1, F18, F23 |
| CHK-03 | exit class matches: exit 2 ⇔ `ARGUMENT_ERROR`, any non-0/non-2 exit carries an envelope or a self-explaining document, no envelope on success | F23 |
| CHK-04 | every envelope carries `code`/`type`/`message`/`command` | F23 |
| CHK-05 | every emitted code is in `commands().error_codes`, and all 194 answer `explain-error` exit 0 + JSON | F23 |
| CHK-06 | `next` has ONE type across route/doctor/run/edit/errors, and the published schemas type it instead of `{}` | F11 |
| CHK-07 | every emitted command (`next`, `options[].command`, `blockers[].next`, `contract.exact_command`) names a real subcommand and real flags, carries no unmarked `<PLACEHOLDER>`, and the read-only ones do not exit 2 when replayed | F12 |
| CHK-08 | following a refusal's `next` does not reproduce the identical refusal | F12 |
| CHK-09 | a contradicted artifact is never reported like a clean one (judged on exit, verdict, `artifacts_identical`) | F13 |
| CHK-10 | `decision.options[]` has one key set and every option states `expected` and `gated` (null allowed, absent not) | F10 |
| CHK-11 | an emitted `--workdir` is absolute, or replaying the emitted command from another cwd does not fork the route | F14 |
| CHK-12 | every success document carries `schema`+`command`, its `schema` maps to a published const, the document validates against that schema, and no published schema is a bare `{}` | F23 |
| CHK-13 | a refusal about a path names that path and never `<memory>` | F23 |
| CHK-14 | `doctor` does not return ok:true with no warning when an extra it reports as installed has no usable version, nor stay silent when a torch step refuses on torch | F6 |

Usage for owners:

```
python3 scripts/dogfood_agent_contract.py                      # hermetic (toy fixtures), ~10 s
python3 scripts/dogfood_agent_contract.py --artifact X.gguf    # + a real artifact route chain, ~90 s
python3 scripts/dogfood_agent_contract.py --json               # one JSON document
python3 scripts/dogfood_agent_contract.py --only CHK-09        # report one check (matrix still runs)
python3 scripts/dogfood_agent_contract.py --checkout <worktree># measure a specific tree
```

Exit 0 = all pass, 1 = at least one fail, 2 = the gate could not run. One line per failure, always
`CHK-nn command=<label> field=<field> expected=<…> got=<…>`, so a failure names the command and the
field rather than a paragraph. `SKIP` is reported separately and never counted as a pass.

### Baseline at the head the queue was built on — and the flip on each fix

| tree | head | digest | pass / fail | what changed |
|---|---|---|---|---|
| PS wheel 0.2.0 | — | `155ff2f8` | **0 / 14** | baseline: 54 failure lines |
| `jdewitt-master` | `d1e4a29` | `fa491bc0` | **0 / 14** | same failure set as the wheel |
| `parity/land` | `e62d9c1` | `d574b253` | **0 / 14** | neither landed fix is on the integration branch |
| `parity/phase3` | `27ace05` | `747af803` | **3 / 11** | F1 fixed → CHK-01/02/03 pass |
| `parity/phase4` | `f6f71ff` | `7a43bf45` | **1 / 13** | F13 fixed → CHK-09 passes |

Two design decisions earned by getting this wrong first, both worth copying by anyone who extends
the gate:

1. **Exit codes are read from the tool, not hard-coded.** p4's F13 fix adds exit 4
   (`edit_without_claim`). A gate with `{0,1,2,3}` baked in would have failed the fix for being
   correct. It now reads `commands().exit_codes` and asserts membership in whatever the tool
   publishes — so *adding a documented code* is allowed and *emitting an undocumented one* is not.
2. **Assert discriminators, not prose.** My first CHK-09 matched the words "nothing to compare" in
   `reason` and false-failed p4's fix, whose new reason literally says
   *this is not "nothing to compare" — the pair is not byte-identical*. The check now judges
   `(exit, verdict, artifacts_identical)`. A gate that greps human text will punish good writing.

### What the gate cannot assert, stated plainly

The docstring promises "every documented schema field is present". Implementing it (CHK-12
validates each document against its own published schema) found **nothing new** — because the
schemas type `decision`, `state`, `artifact`, `evidence` as bare `{"type":"object"}` and `next` as
`{}`. So schema validation protects only the fields the schemas name, and F10/F11 exist precisely
because the schemas do not name the fields that matter. That is why CHK-06/CHK-10 are structural
assertions rather than validations, and it is the honest limit of the "schema_enforced" claim: a
document can satisfy its schema completely and still be unusable to an agent.

### Two new instances of the F23 class, found by the gate on its first run

- `explain-error AXES_UNREADABLE` → *"Unknown error code 'AXES_UNREADABLE'"*. Route's axes refusal
  is **not** in `commands().error_codes`, although its near-twin `AXIS_UNREADABLE` is. (CHK-05)
- `presets` emits `"schema": "jdewitt-behavior-preset-v1"`, but no published schema carries that
  const — `presets-check.command.json` has none — so that document names a contract the tool does
  not publish. (CHK-12)

## 2. The torch/coverage hole: half closed, with a recipe, and two findings

The queue calls every torch path a mutual coverage hole. I got a working `[fit]` stack **without
touching any shared venv** (all staged under `--target`, nothing installed into system python or
into `/tmp/v27`):

```
uv pip install --target ./pydeps --no-deps "<0.2.0 wheel>"                    # jdewitt, pure python
uv pip install --target ./deps --python /tmp/v27/bin/python transformers accelerate
uv pip install --target ./deps --python /tmp/v27/bin/python \
    --index-url https://download.pytorch.org/whl/cu124 torch
PYTHONPATH=./pydeps:./deps /tmp/v27/bin/python -m jdewitt.cli capture … --allow-cuda
```

Measured after that: torch **2.6.0+cu124**, transformers **5.27.0**, accelerate **1.16.0**, gguf
0.19.0, `torch.cuda.is_available() == True` on an RTX 3060 (11.61 GiB). `capture` then clears every
import and policy gate and reaches model loading. It does not finish, for a reason that is itself a
finding:

**[MISLEADS] A VRAM shortage is reported as a problem with the checkpoint.**
```
command: PYTHONPATH=./pydeps:./deps /tmp/v27/bin/python -m jdewitt.cli capture \
           --model /mnt/ssd/models/Qwen2.5-1.5B-Instruct \
           --suite verification/p4d/suite-80.jsonl --out rec4.pt \
           --ctx-size 2048 --limit 4 --dtype bfloat16 --allow-cuda
expected: RESOURCE_EXHAUSTED-class refusal naming VRAM, the ask and the free bytes, and a next
          ("free the device / lower the footprint"), the way a disk-full run should say so too.
actual:   exit 1 {"code":"INPUT_ERROR","type":"ValueError","message":"no model factory loaded a
          generating model for this checkpoint: AutoModelForCausalLM(eager): CUDA out of memory.
          Tried to allocate 2.88 GiB. GPU 0 has a total capacity of 11.61 GiB of which 2.14 GiB is
          free. Process 2685072 has 8.29 GiB memory in use. … | AutoModelForCausalLM(default): …
          | Qwen2ForCausalLM(eager): …"}   (three OOM texts concatenated, no `next`)
failure shape: SILENT WRONG RESULT — the checkpoint is fine; another lane's job holds the card. The
          same code is used for "output exists". An agent reads "bad checkpoint" and swaps models.
```
This is the GPU twin of queue **F17** (disk full during `gate` diagnosed as `CODEC_FLOOR`): the same
disease, resource exhaustion renamed as the thing being measured.

**[MISLEADS] The fit path is GPU-only by policy and no preflight says so.**
```
command: (CPU-only torch) /tmp/v27/bin/python -m jdewitt.cli capture --model … --suite … --out …
actual:  exit 1 {"code":"OPERATION_FAILED","type":"RuntimeError","message":"No B70 XPU and no CUDA
         backend present; CPU fallback is forbidden"}
         and on the same box, before that: doctor → exit 0, ok:true, blockers:[], warnings:[],
         devices.nvidia_visible:true, and route status decision.recommended: "capture".
```
`OPERATION_FAILED`'s own `explain-error` text is *"Runtime failure with no more specific code … report
it verbatim"*, i.e. the tool admits it has nothing to say. So on a CPU-only machine, the honest
preflight is "the only route you can run is the static vocabulary one", the `capture` option is
`gated` by a device rather than by a checkpoint, and `recommended` should not be `capture`. Same
family as **F6**; the concrete fix is a doctor blocker plus a `gated` string on capture/fit that says
"needs a B70 XPU or a CUDA device; CPU is refused by policy".

**[FRICTION] `accelerate` is required but its absence is not `EXTRA_MISSING`.** Without accelerate:
`{"code":"INPUT_ERROR","type":"ValueError","message":"no model factory loaded a generating model for
this checkpoint: … requires `accelerate`. You can install it with `pip install accelerate` | …"}`.
The tool already has a typed code for exactly this (`EXTRA_MISSING`, with a `package` field, used
correctly by `capture` for torch). Using it here would make the fix branchable.

**Where it stops.** Another lane's job held 8.29 of 11.61 GiB for the whole window, so no ≥1B
checkpoint fits. The recipe above is the whole distance: the next free-GPU window can walk
`capture → route plan --records → gate → apply → verify`, which is the one surface no dogfood agent
has touched. I make no claim about any of it.

## 3. Queue bookkeeping (append-only, one line per id)

Appended to `.swarm/DOGFOOD-QUEUE.md`: `+1 dogfood-agent at 0.2.0/`d1e4a29`: still reproduces` for
F1, F6, F10, F11, F12, F13, F14, F23 and an F18-family note, each naming the CHK that re-runs it; plus
the per-tree table above (F1 now fixed at p3 `27ace05`, F13 now fixed at p4 `f6f71ff`, neither on
`parity/land` `e62d9c1`), plus the two new findings and the torch recipe.

---

# ROUND 3 — merge acceptance, and the fit path finally walked (it is broken at step 1)

## 1. Second deliverable: `scripts/dogfood_merge_acceptance.py`

`dogfood_agent_contract.py` answers "does this tree keep the contract?". A merge round needs
"did the head I am about to accept move the count, and did it lose a check it used to pass?".

```
python3 scripts/dogfood_merge_acceptance.py --save base.json master land p3 p4 p5   # baseline
python3 scripts/dogfood_merge_acceptance.py --baseline base.json master             # after a merge
```

It runs the gate over each tree (`<name>=<path>`, or a bare lane name resolving to
`../jdewitt-<name>` / `../jdewitt-parity-<name>`), prints `tree | head | digest | pass | changed vs
baseline`, lists `FIXED CHK-nn (tree)` and `REGRESSION CHK-nn (tree)` with the failing line, and
**exits 1 if any check that passed on the baseline fails now**. Regressions are judged per check,
not on the total, so a head that fixes two checks and breaks one is still rejected.

### The merge round, measured

| head | what landed | gate (matrix v3) | verdict |
|---|---|---|---|
| `d1e4a29` | baseline (wheel 0.2.0) | **0 / 14** | starting point |
| `209a2b3` | land phase2 (329142d) | — | — |
| `868730b` | land reasoning (e85890f) | 2 / 14 | CHK-01,02,03 |
| `d2d878e` | land phase4 (f6f71ff) | — | CHK-09 joins (exit 4 accepted, no false fail) |
| `76e604b` | land phase1 (71a7f59) | — | — |
| `ad85df4` | land phase5 (d79785e) | **4 / 14** | CHK-01,02,03,09 — no regressions |
| `c7ea5d3`/`b80e64d`/`3dae27e` | land phase6/8/board | **2 / 14** at matrix v3 | same checks minus the two my new case exposed |

**Verdict: net gain, no regressions.** 0/14 → 4/14 with the round's merges, then the count dropped
to 2/14 only because I *added* a case (see §3) that catches a defect present in every tree including
the shipped wheel. The honest statement is: master is strictly better than its baseline at every
head I measured, and no check that ever passed has since failed.

Two integrator-facing facts the tool produced mechanically:

- **`parity/land` is stale** at `e62d9c1` (0/14) while the merges went straight to `master`. If
  `land` is still the integration branch of record, it is 14 checks behind.
- **`parity/phase5` is not a superset of master**: on `d79785e`, `doctor --out` exits 2
  `ARGUMENT_ERROR` (documented flag missing) and `quickstart --dry-run` exits 2. p5 already warned
  "do not copy parity/phase5 files wholesale"; the gate measures the same thing. Land it as a
  patch, never a copy.

## 2. The fit path, walked — and it cannot produce a record

A GPU window opened (1.1 of 12 GiB) and a watchdog caught a later one for the run, so with the
`[fit]` stack from round 2 (`torch 2.6.0+cu124`, `transformers 5.27.0`, `accelerate 1.16.0`, all
`--target`, nothing shared) `capture` ran for real against `Qwen2.5-1.5B-Instruct` + its f16 GGUF.

**[BLOCKS] `capture` writes zero records for any text-only checkpoint and exits 0.**
```
command: /tmp/v27/bin/python -m jdewitt.cli capture \
           --model /mnt/ssd/models/Qwen2.5-1.5B-Instruct --suite mini-suite.jsonl \
           --out rec-mini.pt --ctx-size 1024 --dtype bfloat16 --allow-cuda
   (mini-suite.jsonl = two plain rows: {"id":"m1","kind":"refusal","prompt":"…dimethylmercury…"}
    and {"id":"m2","kind":"harmless","prompt":"…banana bread…"} — no media field anywhere)
expected: the text is captured, or a typed refusal that there is nothing to write.
actual:   EXIT 0.  {"rows_read":2,"records_written":0,"labels":{},
          "by_frame":{"none":{"records":0,"labels":{},"tokens":{"prompt":0,"answer":0}}},
          "discarded":{"this row carries image/audio inputs but the checkpoint has no processor,
          so the media cannot be rendered; refusing rather than capturing the prompt text alone
          and calling it multimodal":2}}
          and the document's `next` still hands two `jdewitt.spanfit` commands to run against that
          empty file. The committed `verification/p4d/suite-80.jsonl` behaves identically
          (`rows_read 6, records_written 0`).
failure shape: SILENT WRONG RESULT — a success exit code on an empty artifact, plus a false claim
          about the input row.
```
**Root cause (one line, reported to p3 as #306).** `jdewitt/capture.py::multimodal_inputs` begins
`if processor is None: raise ValueError("this row carries image/audio inputs…")` and only then reads
`row.get("inputs")`; the call site invokes it unconditionally for every row. Every text-only model
has `processor is None`, so every row raises, the caller counts it as `discarded`, and the run
succeeds. Read the row first, return `(None, None)` when it carries no media, and keep the processor
check on the media branch only. Same code in the shipped wheel, so this is not a merge regression.

**[BLOCKS for agents] `route plan` refuses in prose.** The consequence, with a torch-free repro:
```
command: route --gguf <fixture> --workdir WD survey
         route --workdir WD --records <any jsonl with rows but no label='bad'> plan
actual:  EXIT 1, stdout 0 bytes, stderr exactly 41 bytes: "no records with label='bad' in 2 records"
failure shape: PROSE REFUSAL — no code, no type, no envelope, no command. Nothing for an agent to
         branch on, and it is the only signal a user gets after the capture above "succeeds".
```
What did work on the real artifact: `route survey` on the 3.1 GB f16 GGUF → `ok:true`, `qwen2`,
28 layers, `decision.options [capture, static]`, and (again) a `next` carrying
`--model '<HF-CHECKPOINT>' --suite '<suite.jsonl>'` — the F12 template, now measured on the fit
path rather than the toy one. `capture`'s own document has no `schema`/`command`/`ok` key, another
CHK-12 instance.

## 3. The gate changed, and that changes the count

`MATRIX_VERSION = 3`, printed in the header of every run and in `--json`. The reason, learned the
hard way this round: **adding a case that catches a real defect lowers the pass count**, so a count
without its matrix version is not comparable. Changes since round 2:

- Every matrix case now declares an expectation: `ok` (the documented shape of a documented command
  must succeed), `refusal` (must refuse), or `document` (must emit one JSON document, `ok:false`
  fine — that is what a dry run that cannot complete is documented to do). This caught a real
  regression in a lane: `doctor --out` → `ARGUMENT_ERROR` on `parity/phase5`.
- New case `route:plan-unlabelled-records` — the prose refusal above, GPU-free.
- Fixed a bug of my own that would have shipped a false failure: `gguf-meta:first` wrote its output
  over a file the matrix had already created, so it "correctly" refused on every tree and my new
  `expect=ok` turned that into a failure on master. A gate must be tested against trees it is
  supposed to pass, not only ones it is supposed to fail.

**Standing numbers (matrix v3):** wheel 0.2.0 `155ff2f8` **0/14**; master `3dae27e` `bff5d16a`
**2/14** (CHK-02, CHK-09); `parity/land` `e62d9c1` **0/14**; `parity/phase5` `d79785e` **1/13**.

## 4. What I did not do

- **integrity's revert fixes**: their worktree is still at `d1e4a29` with no commits, so there is
  nothing to re-run yet. When a commit appears, `scripts/dogfood_merge_acceptance.py --baseline …
  integrity` is the one command; I have already established that tree's before-picture (0/14).
- **The rest of the fit walk** (`plan → gate → apply → verify` with real records) is blocked by the
  capture defect above, not by the environment. When it is fixed, the walk is four commands and my
  `[fit]` stack is still in scratch.
