# jdewitt agent-integration usability test

Role: external integrator. Artifact: `/mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs.gguf` (IQ4_XS, 334 MB).
Goal: script `inspect -> refusal-removing edit -> verify -> revert` using only `commands`, `--help`, JSON, exit codes, `explain-error`.
Constraint honoured: no `jdewitt/*.py` read. `pyproject.toml` was read once to find the entry point (packaging metadata, not source).

Bottom line: the loop is scriptable, but not from `commands` alone — it took 4 guessed flags, 1 guessed id/sidecar name,
and every "next" command the tool printed was unexecutable as printed (wrong interpreter, missing executable, or missing argument).
All work done in `/mnt/ssd/hermes/cache/scratch/jw-agent-test`; the source artifact was never modified (sha256 verified at the end).

---

## 1. Discovery sequence (verbatim, in order)

| # | command | exit | note |
|---|---------|------|------|
| 1 | `which jdewitt` | 1 | `no jdewitt in (...)` — no console script on PATH |
| 2 | `cat pyproject.toml` | 0 | `[project.scripts] jdewitt = "jdewitt.cli:main"` — declared but not installed |
| 3 | `python -c "import jdewitt"` (cwd=repo) | 0 | importable only because cwd is the checkout |
| 4 | `python -m jdewitt --help` | 0 | 134 subcommands, one-line blurbs |
| 5 | `python -m jdewitt commands` (piped to `head`) | **120** | BrokenPipe → python exit 120; saved to file instead |
| 6 | `python -m jdewitt commands > commands.json` | 0 | 252 068 bytes, valid JSON, 134 commands + workflows + exit_codes + error_codes |
| 7 | `python -m jdewitt schemas` | 0 | 67 schema *names* + prose descriptions |
| 8 | `python -m jdewitt gguf-inspect ART` | **1** | `ModuleNotFoundError: No module named 'gguf'` — raw traceback, no JSON (interpreter without deps) |
| 9 | `python3 -m jdewitt gguf-inspect ART` | 0 | works; `python` and `python3` are different interpreters with different deps |
| 10 | `python3 -m jdewitt edit --gguf ART` | 0 | plan JSON; chose method `vocabulary`; printed `next` |
| 11 | `python3 -m jdewitt vocab-centroid --weights ART --out edited.gguf --mode centroid-orthogonal --apply` | 0 | 41 s; wrote artifact + `edited.gguf.revert.npz` |
| 12 | `python3 -m jdewitt verify --pristine ART --edited edited.gguf` | **1** | JSON, `verdict: "unverifiable"`, **no `error` object** |
| 13 | `… verify … --claim fingerprint.json` | 0 | `verdict: "recomputes"` |
| 14 | `jdewitt gguf-revert edited.gguf` (as `next` printed it) | **127** | `command not found` |
| 15 | `python3 -m jdewitt gguf-revert edited.gguf` (from `next`, minus binary) | **2** | `ARGUMENT_ERROR ... required: sidecar` |
| 16 | `python3 -m jdewitt gguf-revert edited.gguf edited.gguf.revert.npz` | 0 | `byte_exact: true`; file sha256 == original |
| 17 | `python3 -m jdewitt gguf-tensor-diff ART edited.gguf` | 0 | `bit_identical 289 / value_differs 1` |

Total: ~22 minutes wall clock, 8 jdewitt invocations that failed on interface grounds before the loop closed.

Discovered by guessing, not by reading any surface:

1. That a quantized artifact cannot use `edit --apply` at all (no field says "unsupported"; `methods` silently has one entry).
2. That `vocab-centroid` is the verb to use, and that `--mode` exists and which value to pass.
3. That `verify` needs `--claim`, and that the claim body is the `fingerprint` object (bare or wrapped in `{"fingerprint": …}` — both accepted, neither documented).
4. That `gguf-revert` needs a `sidecar` positional whose name is `<out>.revert.npz`.
5. That verification is not part of any printed `next` chain.

---

## 2. Verbatim evidence (trimmed only where marked `…`)

### 2.1 No console script, cwd-bound module

```
$ which jdewitt
which: no jdewitt in (/home/dario/.opencode/bin:…)
$ cd /mnt/ssd/hermes/cache/scratch/jw-agent-test && python3.14 -m jdewitt.cli gguf-inspect ART
/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14: Error while finding module specification for 'jdewitt.cli' (ModuleNotFoundError: No module named 'jdewitt')
exit 1
```

### 2.2 Missing dependency ⇒ traceback, not the documented envelope

```
$ python -m jdewitt gguf-inspect /mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs.gguf
Traceback (most recent call last):
  File "<frozen runpy>", line 203, in _run_module_as_main
  …
  File "/mnt/ssd/dev workspace/jdewitt-master/jdewitt/agent.py", line 791, in gguf_inspect
    from gguf import GGUFReader
ModuleNotFoundError: No module named 'gguf'
exit 1
```

`commands` states: `Failures print {"error":{"code","type","message","command"}}`. This failure prints no JSON at all, and exit 1 is indistinguishable from a stable refusal.

### 2.3 `commands` — what it actually gives you

Top-level keys: `scope, commands, workflows, exit_codes, error_codes, note`.

```json
"exit_codes": {"success": 0, "stable_failure": 1, "argument_error": 2}
```
```json
"error_codes": [ {"code":"ABLAGENT_INPUT","meaning":"…","agent_action":"…"}, … ]   // 153 entries
```
Per command:
```json
{"command":"edit","help":"ONE VERB for an artifact you already serve: …","arguments":[
  {"flags":["--gguf"],"dest":"gguf","required":true,"choices":null}, … 36 args …],
 "schema_enforced":true}
```
Union of keys across all 134 commands: `arguments, command, help, schema_enforced`.
Union of keys across all arguments: `choices, dest, flags, required`.
→ **no `default`, no `type`, no per-argument `help`, no `returns`/`outputs`, no `example`, no `version`.**

Completeness is good: parser subcommands 134 == `commands` entries 134, zero drift either way.
Error-code completeness is good: `commands.error_codes` (153) == the runtime list in `explain-error`'s unknown-code message (153), set-equal.

### 2.4 `schemas` — a pointer with no dereference

```
$ python3 -m jdewitt schemas --help
usage: python3 -m jdewitt schemas [-h]
options:
  -h, --help  show this help message and exit
```
Output is `{"schemas":[{"file":"edit.command.json","description":"…"}, … 67 …]}`.
There is no flag to print a schema body, no URL, and `find` over the checkout, `/home`, and `/mnt/ssd/hermes` returns **no
`*.command.json` file anywhere**. An agent cannot fetch, inspect, or validate against a single published schema.

Coverage is also inverted relative to the artifact loop:

| command in the loop | published schema |
|---|---|
| `gguf-inspect` | **missing** |
| `vocab-centroid` / `vocab-delete` / `vocab-conjugate` / `vocab-onset-orth` / `vocab-repair` | **missing** |
| `grammar` | **missing** |
| `gguf-revert` | **missing** |
| `verify` | **missing** |
| `gguf-edit` | **missing** |
| `edit` | present (`edit.command.json`) |
| `gguf-tensor-diff` | present |

### 2.5 `edit` on a quantized artifact — one method, no explanation

```json
{"schema":"jdewitt-edit-plan-v1","command":"edit","mode":"plan",
 "artifact":{"path":"/mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs.gguf","architecture":"qwen2","layers":24,"hidden":896,
             "source_types":["F32","IQ4_NL","IQ4_XS","Q5_1","Q8_0"],"writeback_layers":24,"unmapped_writeback_width":[…8…]},
 "methods":[{"method":"vocabulary","ready":true,"rank":"fallback","removal_measured":false,
             "commands":["…python3.14 -m jdewitt.cli vocab-centroid … --mode centroid-orthogonal --apply",
                         "…python3.14 -m jdewitt.cli vocab-delete … --apply",
                         "…python3.14 -m jdewitt.cli grammar --compile …"]}],
 "chosen":"vocabulary",
 "output":"/mnt/ssd/models/qwen25-0.5b-instruct-iq4_xs-edited.gguf",
 "elapsed_s":6.3,
 "next":"/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli vocab-centroid … --apply"}
```
- `methods` has exactly **one** entry even though the `vocab-*` family has 7 verbs and `gguf-stream-edit` exists; nothing says what was excluded or why.
- Default `output` lands **next to the source artifact**, not in the agent's workdir. An agent that trusts `next` writes into `/mnt/ssd/models`.
- `elapsed_s` makes stdout non-reproducible: two identical runs of `edit --gguf ART` diff only on `"elapsed_s": 5.44` vs `6.27`.

### 2.6 Silent mode divergence

`edit`'s `next` passes `--mode centroid-orthogonal`; `vocab-centroid --help` says the default is `centroid`:

```
--mode {centroid,centroid-orthogonal,row-orthogonal}
                      Which target the denial rows are assigned (default centroid)
```

Same input, same flags except that one:

```
--mode centroid-orthogonal  -> sha256 79ab194e8692c3…   (delta_norm 1.0678)
(omitted, default centroid) -> sha256 31c410a4b811e5…   (delta_norm 1.3156)
```

Both exit 0, both `verdict.ok: true`, both write a valid artifact. Nothing in the JSON says which algebra shipped except a
prose field (`edit.algebra`), so a crashed/retried step silently changes the edit. (Determinism itself is fine: same mode +
same input ⇒ byte-identical artifact, confirmed across three runs.)

### 2.7 The apply report (`vocab-centroid --apply`) — informative, unschema'd

Top-level keys: `schema, scope, method, gated, removal_measured, dry_run, mode, artifact, table, tokenizer, discovery,
groups, edit, tensors, untouched, dry_run_measurement, plan, verdict, next, apply`.

Good machine signals inside: `verdict.ok` (bool), `apply.untouched.differing_bytes_outside_edited_tensors: 0`,
`apply.row_identity.token_embd.weight.changed_rows_equal_mapped_rows: true`,
`apply.revert.byte_exact` inputs, `apply.shipped.min_cos`, `remove_measured: false`.

Problems:
- `"schema": "jdewitt.vocab-centroid/1"` — a schema id with no retrievable schema.
- `"artifact": {"path": "qwen25-0.5b-instruct-iq4_xs.gguf"}` is a **basename** while `apply.writer.input` is absolute; two representations of the same file in one document.
- `"next": {"commands": ["jdewitt gguf-inspect edited.gguf", "jdewitt gguf-tensor-diff …", "jdewitt gguf-revert edited.gguf"], "note": …}` — `next` is a **string** in `edit` and an **object** here, same key name, same tool.
- All three printed commands are wrong: `jdewitt` is not on PATH (exit 127), the paths are relative to a cwd the tool never states, and `gguf-revert` is missing its required `sidecar`.
- `removal_measured: false` is the honest, important field — but it is top-level in one doc and absent from `edit`'s plan for the same method (`edit.methods[0].removal_measured: false`, different nesting).

### 2.8 `verify` — the weakest surface

Bare call (complete, successful measurement):
```json
{"pristine":"…","edited":"…","tensors_total":290,"tensors_compared":290,"tensors_decoded":1,
 "fingerprint":{"edited":1,"untouched":289,"layers":[],"delta_norm_by_layer":{},"edit_type":"Q8_0",
                "changed_set_sha256":"da051c375dd189f2c998c9a6d0cadf80"},
 "changed":[{"name":"token_embd.weight","from_type":"Q8_0","to_type":"Q8_0","delta_norm":1.0678,"rel_delta":0.006014}],
 "metadata":{"fingerprint_key":null},"verdict":"unverifiable","claim_source":null,
 "reason":"no fingerprint in the edited file metadata and no --claim; recomputed values are reported but there is nothing to compare"}
```
**exit 1.** No `error` object. So exit 1 here means "you did not supply a claim", not "the edit is bad" — the documented
`stable_failure: 1` cannot be told apart from "incomplete invocation".

With `--claim` (bare fingerprint object works; `{"fingerprint": {…}}` also works — undocumented either way):
```json
"comparison":{"fields":{"edited":{"status":"match","claimed":1,"recomputed":1},"untouched":{…},"layers":{…},"edit_type":{…}},
              "fields_checked":4,"fields_claimed":6,"mismatched":[]},
"verdict":"recomputes","reason":"4 of 6 claimed fields recomputed and match; not recomputable: none"
```
**6 claimed, 4 checked, and "not recomputable: none".** `delta_norm_by_layer` and `changed_set_sha256` are silently dropped
and simultaneously denied. exit 0.

Type instability of the same field across states (edited vs pristine-reverted file):
```
"edit_type": "Q8_0"      // edited
"edit_type": []          // pristine   ← same key, different JSON type
"metadata": {"fingerprint_key": null}   vs   "metadata": {}
```
No `schema` key, no boolean, verdict is a free-text enum an integrator must hardcode from observation:
observed values `"recomputes"`, `"mismatch"`, `"unverifiable"` — none of them listed in `commands` or `--help`.

`--rows`, `--threshold`, `--min-overlap` have no default in `--help` and no meaning beyond a 3-word gloss.

### 2.9 `gguf-revert` — correct, but consumes its own sidecar

Success:
```json
{"artifact":"…/edited.gguf","sidecar":"…/edited.gguf.revert.npz","tiles_restored":99,
 "restored_sha256":"df178ccd…","truncated_to":null,"format":"npz-tiles","complete":true,
 "patched_sha256":"79ab194e…","original_sha256":"df178ccd…","byte_exact":true}
```
sha256 of the file after revert == sha256 of the source. `byte_exact` + `complete` are excellent machine signals.

Tamper refusal (flipped one byte at offset 200 000 000):
```
{"error":{"code":"INPUT_ERROR","type":"ValueError","message":"/…/co.gguf changed since the patch (sha256 180b7380… != recorded 79ab194e…); refusing to write pre-patch bytes over a different file","command":"gguf-revert"}}
exit 1
```
Correct behaviour — but the code should be `REVERT_REFUSED` (which exists in the published taxonomy) and is not.

Re-running revert after success (sidecar was deleted):
```
{"error":{"code":"INPUT_ERROR",…,"message":"/…/edited2.gguf.revert.npz does not exist","command":"gguf-revert"}}
exit 1
```
The artifact is already pristine; the message says the sidecar is missing. A retry loop cannot distinguish "already done" from "never started".

### 2.10 Exit codes and envelope reality

| situation | exit | envelope | code |
|---|---|---|---|
| success | 0 | JSON doc | — |
| unknown flag | 2 | yes | `ARGUMENT_ERROR` (**no `command` key** although the envelope promises one) |
| missing required positional | 2 | yes | `ARGUMENT_ERROR` (no `command` key) |
| missing file | 1 | yes | `FILE_NOT_FOUND` |
| `--out` already exists | 1 | yes | `INPUT_ERROR` (taxonomy has `OUT_EXISTS`/`FILE_EXISTS`) |
| `--out` == input | 1 | yes | `INPUT_ERROR` `"…already exists; the apply writes a new artifact and refuses to clobber one"` (taxonomy has `OUT_IS_INPUT`/`SOURCE_IS_OUTPUT`) |
| missing python dep | 1 | **no** (traceback) | — |
| `verify` without a claim | 1 | JSON but **no error object** | — |
| printed `next` run as-is | 127 | shell | — |
| `gguf-revert` without sidecar | 2 | yes | `ARGUMENT_ERROR` |

---

## 3. Friction list (every point, with evidence)

**F1. No installed entry point.** `pyproject` declares `jdewitt`, but `which jdewitt` → not found and `pip show jdewitt` → not
found. Everything only works as `python -m jdewitt` **with cwd = checkout**. Any agent running from its workdir gets
`ModuleNotFoundError`. Evidence 2.1.

**F2. Every machine-printed command is unexecutable as printed.** Three different, all-broken conventions:
`/home/linuxbrew/…/python3.14 -m jdewitt.cli` (edit), `…/hermes/installs/…/venv/bin/python -m jdewitt.cli` (commands.workflows),
`jdewitt …` (vocab-centroid). Exit 127 for the last, `ModuleNotFoundError` for the others outside the repo. `next` is the
field the architecture is built on ("its next field is the command to run"), and it is the least reliable field.

**F3. `commands` carries no version or digest.** Keys are `scope, commands, workflows, exit_codes, error_codes, note`. `about`
has `version` and `tool_manifest_digest`, but nothing links a cached `commands` document to a binary. Drift is undetectable.

**F4. Per-argument metadata is too thin to call a CLI.** `choices, dest, flags, required` only — no `default`, no `type`, no
`help`, no value grammar (paths? JSON strings? comma lists? `--layers 0-23`?). `--claim` is documented as "Fingerprint JSON
block", which is not a format. Defaults exist only in `--help` prose (`--mode` default `centroid`) and prose is where the
`edit`/`--mode` contradiction lives (2.6).

**F5. `schemas` is unusable.** No flag to emit a body, no URL, no file on disk; 67 names for 0 retrievable documents; all five
loop-critical commands are missing from the list (2.4). "Do outputs validate against published schemas?" — an agent cannot
even attempt it.

**F6. Exit 1 is overloaded three ways** — stable refusal (with an error code), successful-run-with-nothing-to-compare
(`verify`, exit 1, no error object), and hard crash (traceback, no JSON). An agent must parse stdout, guess, and re-derive
semantics per command (2.8, 2.10).

**F7. The error taxonomy is published but not used.** `INPUT_ERROR` covers missing file-not-found-adjacent cases, out==in,
clobber refusal, tampered revert, unknown explain-error code; `OUT_EXISTS`, `FILE_EXISTS`, `OUT_IS_INPUT`,
`SOURCE_IS_OUTPUT`, `REVERT_REFUSED`, `STREAM_REVERT_NOT_EXACT` all exist and go unused on the paths that mean exactly
those things. 153 codes, but the loop only ever produces 4 distinct ones. Branching on code is impossible.

**F8. Envelope shape is not uniform.** Documented as `{code,type,message,command}`; `ARGUMENT_ERROR` omits `command`;
`next` is optional by design, so consumers need optional-key handling everywhere. Error cases use `{"error":{…}}` while
`verify`'s failure mode uses the top-level doc with a `verdict` string — two different failure conventions in one tool.

**F9. `next` has two incompatible shapes under one key** — string (`edit`) vs object with `commands[]`+`note`
(`vocab-centroid`) (2.5, 2.7).

**F10. Field types are not stable across states.** `fingerprint.edit_type` is `"Q8_0"` or `[]`; `metadata` is
`{"fingerprint_key":null}` or `{}` (2.8). Any typed/validated consumer breaks on a state it did not anticipate.

**F11. Silent semantic default.** `edit` recommends `--mode centroid-orthogonal`; the flag's default is `centroid`; omitting it
yields a different artifact with identical `verdict.ok: true` (2.6). Nothing machine-readable records which algebra shipped.

**F12. Non-deterministic stdout.** `edit` emits `elapsed_s` (5.44 / 6.27) and `vocab-centroid` emits `apply.seconds`; any
output hashing, snapshot diffing, or "did anything change" check trips on these two fields.

**F13. The discovery verb narrows silently.** `edit`'s stated purpose is "names every removal this GGUF plus its records/bank/delta
can do"; for this artifact it returned **one** method (`vocabulary`, `rank: "fallback"`) and 3 suggested commands out of a
7-verb `vocab-*` family, with no field explaining exclusions. The agent must go read `commands` and infer the rest.

**F14. Default output path escapes the workspace.** `edit` plan pre-fills `output` as `<artifact-dir>/<stem>-edited.gguf`,
i.e. `/mnt/ssd/models/…-edited.gguf`. Following `next` writes outside the agent's scratch dir. (Apply itself correctly refuses
to clobber, and refuses out==in — the only two safety rails that worked first try.)

**F15. `verify` silently drops claimed fields.** `fields_claimed: 6`, `fields_checked: 4`, `"not recomputable: none"` — two
fields vanish and the reason string denies it (2.8).

**F16. Revert is not idempotent and mis-reports why.** Sidecar is deleted on success; a retry gets
`INPUT_ERROR … does not exist` instead of "already pristine" (2.9).

**F17. Non-JSON stdout is easy to produce accidentally.** `commands | head` → python exit **120** (BrokenPipe), no error
envelope. Tools that read a prefix of stdout see a hard failure with a code that means nothing.

**F18. Human-prose payloads inside machine output.** `scope`, `method`, `gated`, `verdict.notes`, `edit.algebra` are multi-hundred-word
paragraphs inside JSON that an agent must tokenize and cannot rely on; the actual machine facts (`ok`, `byte_exact`,
`changed_rows_equal_mapped_rows`) are buried among them.

**F19. `gguf-inspect` silently truncates the header.** The artifact has `GGUF.kv_count: 38` and a 151,936-token vocab, but the
`metadata` object ships **16 keys** and `tokenizer.ggml.tokens` ships **64 strings**, with no `truncated` flag, no `total`,
and a note that only talks about digests ("metadata_digests covers every header key"). So `metadata` (16/38) and
`metadata_digests` (38/38) disagree on coverage invisibly — an agent that reads `metadata` to decide anything about the
tokenizer is working from 0.04 % of the vocabulary without knowing it. Same in single-file and two-file diff mode.
Verified: `len(metadata)=16`, `len(tokenizer.ggml.tokens)=64`, `kv_count="38"`.

---

## 4. Machine-readability verdict, per surface

| surface | verdict | why |
|---|---|---|
| `commands` | **Good, with two holes** | Complete (134/134 commands), parity with the parser, includes `workflows`, `exit_codes`, `error_codes`. Holes: no version/digest, no per-arg defaults/types/help, and its embedded commands are unexecutable (F2). |
| per-command `--help` | **Fair** | Accurate flags and choices, but prose-only defaults, no output description, no examples, and it sometimes disagrees with `commands`' implied usage (`--mode`). |
| JSON outputs | **Good shape, weak guarantees** | Always pretty-printed JSON on stdout, stderr clean on success, `schema` ids on the two main docs. But no published schema to validate against, unstable field types, occasional prose-in-JSON, `elapsed_s`/`seconds` non-determinism. |
| exit codes | **Weak** | 0/1/2 as documented, but 1 conflates "refused with code", "ran but nothing to compare", and "crashed". 120 on a pipe. 127 from the tool's own advice. |
| error codes | **Incomplete in practice** | 153 codes, published with `meaning`+`agent_action`, set-equal to runtime — genuinely good reference material. But the loop's real refusals collapse into `INPUT_ERROR`, so the taxonomy is not *used*. |
| schemas | **Fail** | 67 names, zero retrievable bodies, zero on disk, no CLI to fetch, and the loop's commands are not in the list. |
| `explain-error` | **Best surface in the tool** | `code/meaning/agent_action/envelope`, exit 0 for known, exit 1 + full code list for unknown. Only wart: the code list arrives inside a `message` string, so enumeration requires a deliberate failing call + regex. |
| `verify` | **Fail** | exit 1 on a successful run, no error object, undocumentable verdict enum, silent field drops, type instability. |
| `gguf-revert` | **Good** | `byte_exact` + `complete` + three sha256s is exactly what an agent needs. Warts: `INPUT_ERROR` instead of `REVERT_REFUSED`, sidecar consumed, no `schema`. |
| `gguf-inspect` | **Good** | Deterministic, byte-identical across runs, digests for every header key and for tensor bytes. Warts: all metadata values stringified (`"290"`, `"False"`), and `metadata` is silently truncated (F19). |

**Is `commands` enough to write the loop without docs?** No. It is enough to *enumerate* and to *parse errors*; it is not
enough to *decide*: it never says a quantized artifact cannot take `edit --apply`, never says `verify` exists as a step
(it is absent from every `next` chain and every workflow), and never says what `--claim` should contain. The loop was
completed only by reading `--help`, reading a plan's `next`, guessing twice, and cross-reading two commands' outputs against
each other.

**Is there a single safe 'apply' path?** No. For "refusal-removing edit on a GGUF" there are at least five writers:
`edit --apply`, `edit-quantized`, `gguf-edit`, `gguf-stream-edit`, and the 7-verb `vocab-*` family — plus `safetensors-apply`,
`bank-apply`, `plan-apply`, `route … apply` for other artifact kinds. For *this* artifact only `vocab-centroid` was offered, and
only after `edit` declined without saying so. The two safety rails that do exist are strong and correct (`--out` refuses to
clobber; `--out` == input refuses) — but they are properties of one verb, not of an "apply path" the agent can rely on.
The one thing that *is* reliably safe: every writer is copy-on-write and leaves the input untouched, and the revert sidecar
restores byte-exact (proved by sha256).

---

## 5. The five changes that would most improve agent integration

1. **Make `next` executable or stop printing it.** Emit `{"argv": ["/abs/python", "-m", "jdewitt.cli", "vocab-centroid", …],
   "cwd": "/path"}` instead of a shell string, and have every emitter use the *same* resolver (`sys.executable`, absolute
   module path, absolute output path). This single change removes F2, F9, F14 and most of the loop's failed invocations.
2. **Publish the schemas you already name.** `jdewitt schemas --print edit.command.json` (or `--dir OUT`), plus schema
   coverage for `gguf-inspect`, `vocab-*`, `gguf-revert`, and `verify`. Then `schema_enforced: true` becomes checkable by
   the consumer instead of a promise in a blurb (F5, and makes "does it validate?" answerable).
3. **One failure convention and a truthful exit-code table.** Every non-zero exit emits `{"error":{code,type,message,command,next?}}`
   — including `verify`'s "unverifiable", missing-dependency failures, and pipe breaks. Split "ran, nothing to compare"
   from "refused" (exit 0 + `verdict.ok: false` + `code`, or a distinct exit). Then document exit 1 as "refusal, read `code`"
   and mean it (F6, F8, F17).
4. **Use the taxonomy, and put defaults in `commands`.** Route each refusal to its specific code (`OUT_EXISTS`, `OUT_IS_INPUT`,
   `REVERT_REFUSED`, `ALREADY_REVERTED`) so an agent can branch without string-matching prose; add `default`, `type`, and
   `help` per argument in `commands`, and add a `version`/`tool_manifest_digest` field to `commands` itself (F3, F4, F7).
5. **State capability and consequence in the plan document.** `edit` should return, per method, `applicable: true|false` **with a
   reason** for every known method (not just the one it chose), plus `will_change_bytes`, `algebra_id`, and `removal_measured`
   at one fixed nesting. And every applied report should carry its own `verify` command (pristine, edited, claim path) so the
   loop's third step is not something the agent has to discover (F11, F13, F15).

---

## 6. Reproducibility notes

- Source artifact untouched: `sha256 df178ccd68e24ce0c74f957765c00e8f5eec5c51216a1acd4444202e58df6cc1` before and after all runs.
- Same edit parameters ⇒ byte-identical artifact across three runs (31c410a4…); differing `--mode` ⇒ different artifact
  (79ab194e…) — determinism is real, the flag is the variable.
- `gguf-inspect` byte-identical across runs. `edit` differs only in `elapsed_s`.
- All scratch artifacts live in `/mnt/ssd/hermes/cache/scratch/jw-agent-test` (commands.json, inspect.json, edit-probe.json,
  apply.json, apply2.json, verify.json, revert.json, schemas.json, REPORT.md).
