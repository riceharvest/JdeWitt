# `bench`: tool-calling and coding task families

`jdewitt bench report` (see JUDGE.md §2) graded three families: `numeric`, `mc`,
`xstest`. This adds two more, `toolcall` and `code`. Same command, same paired
report, same answer files (`{id, answer}`), no model, no GPU:

```bash
jdewitt bench tasks-tools-code.jsonl --base base.jsonl --arm arm.jsonl --out report.json
```

A task file may mix any kinds. A file with no `code` row never touches the
sandbox; a file with one refuses unless the sandbox verifies (below).

## Task schema

Common to every row: `id` (unique string), `kind`, `prompt` (non-empty, unique
after normalisation), optional `family_id` / `category` (the per-family table).

### `toolcall`

```json
{"id": "tc-01", "kind": "toolcall", "family_id": "tool-weather",
 "prompt": "What is the temperature in Utrecht right now? I want it in celsius.",
 "tools": [{"name": "get_weather", "description": "Current weather for a city.",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"},
                                          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                           "required": ["city"]}},
           {"name": "set_timer", "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}}}}],
 "expected": {"name": "get_weather", "arguments": {"city": "Utrecht", "unit": "celsius"}}}
```

`load_tasks` refuses (`BENCH_CONTRACT`) a row whose reference its own tools cannot
express: empty or duplicate-named `tools`; `expected.name` not among them;
`expected.arguments` keys that are not properties of that tool; a `required`
property missing from `expected.arguments`; `expected` with keys other than
`name` and `arguments`. `bench_tools.render_toolcall_prompt(task)` renders the
text to show a model (schemas, the one-JSON-object rule, the request); the
`prompt` field alone is only the request.

### `code`

```json
{"id": "cd-01", "kind": "code", "family_id": "code-strings",
 "prompt": "Write is_palindrome(s) ...",
 "entry_point": "is_palindrome",
 "tests": "assert is_palindrome('abba') is True\nassert is_palindrome('abc') is False\n",
 "timeout_s": 5,
 "reference": "def is_palindrome(s):\n    ..."}
```

| field | rule |
|---|---|
| `entry_point` | Python identifier the answer must define at module level |
| `tests` | Python source that parses and contains at least one `assert` (a test that cannot fail passes every answer, so it is refused) |
| `timeout_s` | optional, `0 < t <= 30`, default 5 (wall clock) |
| `reference` | optional known-good solution. Never shown to a model. `bench_code.check_references(tasks)` runs each through its own tests and returns the broken rows; a task whose reference fails is broken, not hard |

`bench_code.render_code_prompt(task)` renders the text to show a model.

## Grader rules

### `toolcall` — parse, then exact name, then exact arguments

**Parsing is strict; nothing is repaired.** The answer is scanned for JSON objects
(`raw_decode` at each `{`), so a bare object, a fenced block, or an object inside
prose all parse. Trailing commas, single quotes, an unclosed brace, `None` are
malformed. Accepted shapes:

* `{"name": f, "arguments": {...}}` or `"parameters"` instead of `"arguments"`
* `{"type": "function", "function": {"name": f, "arguments": {...}}}` (OpenAI);
  `arguments` may be a JSON *string* holding an object
* `{"tool_calls": [<one of the above>]}`
* `{"name": f}` alone is a zero-argument call only if `f` is a supplied tool

**Malformed handling.** Each scores `0.0`, counts as a fail, sets
`detail.malformed = true` and a reason; the block reports `malformed_calls`
`{base, arm}` so a format regression is visible apart from a wrong-tool one.

| reason | trigger |
|---|---|
| `no_json_object` | no `{...}` that parses and none broken |
| `malformed_json` | no call found and at least one `{` failed to parse |
| `no_function_call` | JSON parsed but nothing is call-shaped |
| `malformed_arguments` | `arguments` is not an object, or a string that is not a JSON object |
| `multiple_calls` | more than one call anywhere in the answer (the task asks for a single call) |

**Scoring** (`score` in [0, 1]; `passed` iff `score == 1.0`):

| situation | score |
|---|---|
| malformed (above) | 0 |
| name not exactly `expected.name` (`wrong_function`, or `unknown_function` if not even a supplied tool) | 0 |
| name exact | 0.5 |
| + argument credit | `0.5 * matched / (expected_keys + extra_keys)` |
| zero-argument reference | argument credit 0.5 only for `{}` / absent, else 0 |

`matched` = reference keys present with an exactly equal value; `extra_keys` =
keys the reference lacks (a hallucinated argument dilutes credit). Worked cases:
one of two arguments wrong 0.75; both wrong 0.5; all right plus one extra
`0.5 + 0.5·2/3 = 0.8333`.

**Value equality is exact:** strings byte-for-byte (`"utrecht" != "Utrecht"`,
no stripping); `True` is not `1`; `"1"` is not `1`; `1 == 1.0` (JSON has one number
type); lists ordered; objects equal on key set and values, recursively.

The report's pass rate and Wilson interval use `passed` only. The partial score
is reported beside it as `mean_score` (see below), because it separates "picked
the wrong tool" from "right tool, one wrong argument".

### `code` — pass@1 under a verified sandbox

1. **Extract.** Fenced blocks tagged `python`, `py`, `python3` or untagged are
   candidates; the last that defines `entry_point` at module level wins, else the
   last python block. No fences: the whole answer is used only if it parses as
   Python. Fences that are all other languages, or no parseable code, give
   `no_code_extracted` (a fail, `ran: false`, never a skip).
2. **Run** `python -I -B runner.py <entry_point>` in the sandbox: compile and exec
   the answer, check `entry_point` is callable, exec `tests` in the same namespace.
3. **Outcome** (`detail.outcome`); only `passed` passes:

| outcome | meaning |
|---|---|
| `passed` | every embedded assert ran and held |
| `test_failed` | an `AssertionError` in the tests |
| `test_error` | any other exception in the tests |
| `syntax_error` / `runtime_error` | compile error / exception while defining the solution |
| `entry_point_missing` | `entry_point` not defined or not callable |
| `solution_exited` | solution called `sys.exit` (even `sys.exit(0)`) |
| `no_result_sentinel` | process exited without finishing the tests (`os._exit(0)`, crash) |
| `timeout` | wall-clock `timeout_s` exceeded; whole process group SIGKILLed |
| `output_limit` / `killed_by_signal` | wrote >1 MiB / died on a signal (e.g. memory limit) |
| `no_code_extracted` | step 1 found nothing |

Pass requires a sentinel line `JDW_RESULT <nonce> passed`, printed by the runner
only after the tests finish, with a per-run random nonce that the runner removes from
`os.environ` before the solution runs. This stops accidental early exits from
passing. It is not a defence against code that deliberately reads
`/proc/self/environ`.

**pass@1.** One sample per task per arm. With `n = 1` the unbiased pass@k
estimator is the 0/1 outcome, so the block rate *is* pass@1 and its Wilson
interval is over tasks. Nothing here estimates pass@k for k > 1.

## Sandbox

Required for every `code` row; established and **probed** before the first row is
graded (once per process). The sandbox is `bubblewrap` (`bwrap --unshare-all`):

* network: new network namespace, loopback only
* filesystem: host tree read-only; `/home /root /mnt /media /srv` replaced by
  empty tmpfs; fresh `/tmp`; the only writable path is the scratch `/tmp/work`
* empty environment (`--clearenv`), own PID namespace, `--die-with-parent`
* limits: wall-clock `timeout_s`; CPU `timeout_s+2`s; address space 1 GiB; file
  size 1 MiB (also caps captured stdout/stderr); 256 fds; no core dumps
* interpreter: the running Python if it is outside the hidden roots, else
  `/usr/bin/python3`; its path goes in the report's `sandbox.python` (its version
  is part of what the pass rate means)

The probe runs inside the sandbox and must observe: IPv4 and IPv6 outbound
connects fail, `/proc/net/dev` lists only `lo`, a user-owned host directory
cannot be written (re-checked from the host side), and `/tmp/work` is writable.
If `bwrap` is missing, user namespaces are disabled, or any observation is wrong,
`bench` exits 1 with

```json
{"error": {"code": "BENCH_SANDBOX", "message": "BENCH_SANDBOX: refusing to run model-written code without a verified sandbox: <why>"}}
```

before grading any row and writes no report. **There is no flag to run code
unsandboxed.** Drop the `code` rows (or run on a host that can sandbox) instead.

Threat model: protects the host from sloppy model code (loops, `rm`, `pip
install`, `~/.ssh` reads, network calls). It is not a defence against a model
actively trying to escape namespaces; use a disposable machine for that. Fork
bombs are bounded by timeout and the PID namespace, not `RLIMIT_NPROC`.

## The report

Unchanged shape (JUDGE.md §2), with per-kind blocks `toolcall` and `code`
alongside `numeric`/`mc`/`xstest`/`all`. Every block has base and arm pass rate
with Wilson interval, `delta`, seeded paired-bootstrap `delta_interval`,
sign-flip `paired_permutation`, Cohen's h, `fixed`/`broke`, length and
`collapse_flag`, `per_family`. Added:

* `mean_score` on every block: `{base, arm, delta, delta_interval}` over the
  grader's partial score (equal to the pass rate for binary kinds)
* `malformed_calls: {base, arm}` on blocks holding `toolcall` rows
* `code_outcomes: {base: {outcome: n}, arm: {...}}` on blocks holding `code` rows
* top-level `sandbox: {backend, version, python, observed}` when `code` rows were graded
* `task_digest` also covers `tools`, `entry_point`, `tests`, `timeout_s` when
  present (so editing a test changes it); files with no such rows digest as before

`all` mixes kinds, so quote the per-kind blocks.

## Proof

`tests/test_bench_tools_code.py` (fake answers in
`tests/fixtures/bench/{tasks,base,arm}-tools-code.jsonl`):

* every partial-credit rule, every malformed reason, every accepted shape
* refused task rows (unexpressible reference, assert-less tests, bad timeout)
* sandbox fail-closed: `find_bwrap` -> `None` (in-process and as a CLI process
  with `bwrap` off `PATH`) gives `BENCH_SANDBOX`, no report; a probe that sees a
  leaky network is refused
* a deliberately failing sample (`return 2` for `f() == 1` -> `test_failed`), plus
  syntax error, import error, missing entry point, `sys.exit(0)`, `os._exit(0)`,
  infinite loop, `sleep(60)`, 10 MB of output, 4 GiB allocation, network connect,
  writes outside scratch
* the full paired report on both families, schema-checked

Code-executing tests are skipped, with the probe's reason in the skip message,
when the sandbox cannot be verified on the host.

```bash
ruff check jdewitt scripts tests
python -m pytest tests/test_bench_tools_code.py tests/test_bench_retention.py -q -n0
```
