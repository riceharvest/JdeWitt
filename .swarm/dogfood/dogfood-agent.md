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
