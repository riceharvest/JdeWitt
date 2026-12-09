# fix lane — the six confirmed defects on 6e94df6

Branch `fix/six-defects-6e94df6` off **6e94df6**, one commit (`2778d2e`), worktree
`/mnt/ssd/dev workspace/jdewitt-fix6`. Nothing was pushed or tagged, and no file in
`/mnt/ssd/dev workspace/jdewitt-master` was modified: the only change to that repo is the
worktree registration this branch needs (a temporary detached worktree used for the
"old build" runs was removed again, so `git worktree list` there shows only mine).

Every falsifier below was run twice: once against a pristine `6e94df6` checkout
(`git worktree add --detach /tmp/fix6-before 6e94df6`, since removed) and once against
the branch. The "OLD" column is that run. Interpreter `/mnt/ssd/b70-venv/bin/python` for
the suite, `/mnt/ssd/b70-code/lmhead-cuda-venv/bin/python` for the manual repros, overlay
`/tmp/p0-gguf-overlay`. To reproduce the old side, recreate the detached worktree, copy
the three falsifier files into its `tests/`, and redirect stdin
(`< /dev/null`) — without that, a server-ish test in the suite blocks.

## Gate

Selection: `scripts/gate_all.py` with its default **core** selection — 19 of 20 declared
rows. NOT RUN: `release_repro_audit` [extended] (hashes 33 GB of release directories), so
the verdicts below are scoped to the core selection and are not a claim about the full
table. Both runs used the same interpreter (`/mnt/ssd/b70-venv/bin/python`, numpy+gguf)
and the same overlay (`/tmp/p0-gguf-overlay`).

| row | 6e94df6 (pristine, `/tmp/fix6-before`) | 2778d2e |
|---|---|---|
| ruff | PASS | PASS |
| help_audit | PASS | PASS |
| evidence_map | PASS | PASS |
| architecture_config_audit | PASS | PASS |
| digest_audit | PASS | PASS |
| absence_audit | PASS | PASS |
| release_package | PASS | PASS |
| validate_notebook | PASS | PASS |
| status_page | PASS | PASS |
| study_flow | PASS | PASS |
| job_parser_diff | PASS | PASS |
| job_import_graph | PASS | PASS |
| behavioral_smoke | PASS | PASS |
| methodparity_report | PASS | PASS |
| assemble_packet_check | DECLARED rc=3 | DECLARED rc=3 |
| provenance_audit | PASS | PASS |
| pytest_ratchet | PASS (92 failing, ratchet 92) | PASS (92 failing, ratchet 92) |
| rate_audit | PASS | PASS |
| readme_verbatim | PASS | PASS |

Both: **18/19 green, 1 declared non-green, 0 regression, exit 2** — the same verdict the
pristine commit gets. `assemble_packet_check` rc 3 is the 27B arm's own declared state,
not a regression.

Two regressions appeared on the first gate run of this branch and both were real, both
fixed before the run above: `behavioral_smoke`'s route-loop was pinning the exit-code
defect as the contract (item 6), and `pytest_ratchet` counted +2 from two existing tests
that used the flags this branch refuses. See the last section.

## 1. BLOCKS-TASK — verify and certify were green on a tampered artifact

Repro (abuse report A3): apply in place, flip one byte at offset 300000 (inside the
edited tensor), then `route verify` -> rc 0 `ok: true` `risks: []`; `route certify` ->
rc 0 with `packet.json` `artifact.edited_sha256` = the PRE-tamper digest.

Fix:
* `jdewitt/route.py:2955` `_artifact_digest_check()` — hashes the artifact on disk and
  compares it with `state.apply.output_sha256`.
* `jdewitt/route.py:3031` (in place) and `:3063` (`--out`) — the check is the FIRST row
  of `verify.evidence.checks` as `artifact_sha256_matches_apply`, and is mirrored into
  `evidence.measured`.
* `jdewitt/route.py:3179` — `certify` hashes the artifact itself and refuses
  `ARTIFACT_CHANGED_SINCE_APPLY` before writing anything; `--force-certify` cannot
  launder it (a packet naming a digest the file does not have is the defect).
* `jdewitt/route.py:3249` — `packet.artifact.edited_sha256` is now the digest MEASURED
  at certify time, plus `apply_recorded_sha256` and `edited_sha256_measured: true`, so
  the packet states which record it was checked against.
* `jdewitt/errors.py:467` — the new code is in `EXPLAINER`, so `commands().error_codes`
  and `explain-error` name it.

Falsifier: `tests/test_route_certificate_identity.py` (6 tests). OLD: 5 failed, 1 passed
(the clean-run control, by design). NEW: 6 passed. The tamper cases are a real byte flip
at the tensor's own data offset (inside the edited tensor, and inside a tensor the delta
never named), and one for the ordering hole (verify runs clean, then the file moves,
then certify).

## 2. BLOCKS-TASK — `route --scale` on a delta route was recorded and never applied

Measured on 6e94df6 with the shipped 2-layer fixture (delta route, survey/plan/gate per
setting, candidate digest):

| plan setting | candidate sha256 |
|---|---|
| baseline | `098db5e71a8f1e91` |
| `--scale 4.0` | `098db5e71a8f1e91` (identical) |
| `--axis-space input` | `098db5e71a8f1e91` |
| `--repair renorm` | `098db5e71a8f1e91` |
| `--axes-key whatever` | `098db5e71a8f1e91` |
| `--strength 4.0` | `cec6926b519dfb54` (the lever that works) |

Fix: `jdewitt/route.py:2248` `NOT_READ_BY_METHOD` + `:2276` `_refuse_ignored_settings()`,
called at `:1856` (plan), `:2429` (gate) and `:2809` (apply). `--scale`, `--axis-space`,
`--repair`, `--axes-key` and `--strength-scale` on a delta route now refuse
`SETTING_INAPPLICABLE` naming `--strength`, as `--edit-type` already did on that route;
the refusal carries the command that clears the setting. Nothing is measured or recorded
before the refusal.

Falsifier: `tests/test_route_writer_settings.py` — `test_scale_on_a_delta_route_refuses_
instead_of_being_recorded` and the 4-case parametrisation. OLD: `DID NOT RAISE`. NEW:
pass. `test_strength_is_the_lever_that_does_move_the_delta` is the control that keeps
the refusal from becoming "refuse every setting" (it passes on both builds).

## 3. BLOCKS-TASK — `gguf-stream-edit --scale` on a delta: identical bytes, factor -1.0

Repro (A2): both runs `2c5e5a59629d1c88`, run 2 reported `scale 2.0` and
`effective_along_axis_factor: -1.0`. Reproduced exactly here (`57e04652` on my delta,
identical in both runs, factor `-1.0`).

Fix: `jdewitt/stream.py:925` — a run with no projection in its plan has no axis, so
`--scale != 1.0` refuses `SETTING_INAPPLICABLE` before the journal opens (`:928`), and
the document answers `effective_along_axis_factor: null` with `scale_applied: false`
(`:1201-1202`) plus a note (`:1228`). `jdewitt/cli.py:1927` — the `--scale` help now says
what the command actually does. `stream_apply`'s projection path is untouched and still
reports a real factor (pinned by `tests/test_stream_apply.py`).

Falsifier: `tests/test_stream_scale_on_a_delta.py`. OLD: 2 failed (`rc 0` accepted;
`assert 0.0 is None`), 1 passed (the "scale the .npy" control). NEW: 3 passed. The
artifact digest is asserted unchanged after the refusal, and no journal is created.

## 4. SCALE_INVERTS offered a repair the tool rejected

Repro (B1): `route plan --scale 2.0` -> rc 1 `SCALE_INVERTS` "Pass
--allow-inverted-scale"; `route plan --scale 2.0 --allow-inverted-scale` -> rc 2
`ARGUMENT_ERROR unrecognized arguments`.

Fix: `jdewitt/cli.py:1649` declares the flag on `route`; `jdewitt/route.py:50`
(`PERSISTENT_FLAGS`), `:212` (`_ns` carries it to every axis writer) and `:2481/:2486`
(the gate writes and re-measures with `allow_inversion`); `:1722` `_preview_table` threads
it too — route's own second preview ignored the opt-in, which the end-to-end test caught
as a live re-raise. `:2193` `_scale_refusal_next()` re-raises with a `next` that parses.

Falsifier: `tests/test_route_writer_settings.py::
test_scale_inverts_hands_back_a_command_this_build_can_run` (takes the refusal, shlex-
splits `next`, and PARSES it with `build_parser()`), `::
test_every_route_step_accepts_the_inversion_flag`, and `::
test_a_planned_inversion_is_recorded_and_reaches_the_gate` (real imported axis, factor
`-1.0` read off the written candidate). OLD: `AttributeError ... no attribute
'_scale_refusal_next'` / `SystemExit: 2` / `assert (None)`. NEW: pass.

## 5. `route --help` documented `--strength-scale`; every route step rejected it

Fix: `jdewitt/cli.py:1654` declares `--strength-scale` on `route` (the value already
flowed: `DEFAULTS` carried it and the banked branch of `_gate` passed it to
`bank_apply`); `jdewitt/cli.py:1659` rewrites the `--strength` help so each writer's own
lever is named truly; `jdewitt/route.py:2248` refuses it with `SETTING_INAPPLICABLE` on
the fitted and imported routes, where the writer never reads it.

Falsifier: `tests/test_route_writer_settings.py::
test_route_accepts_the_strength_lever_its_help_documents` (parser accepts it AND
`_settings`/`_ns` carry the value). OLD: `SystemExit: 2`. NEW: pass.
Control: `::test_a_banked_gate_hands_strength_scale_to_the_writer` drives `route gate`
over a hand-written workdir with `bank_apply` monkeypatched and asserts
`strength_scale == 0.5` reaches the writer call; it passes on both builds, which is the
point (the plumbing existed, the parser did not), and it pins the value after the change.

## 6. `route gate` exited 0 while printing `ok:false`

Repro (D1): `--min-cos` above what the codec can store -> gate prints `ok:false`,
`winner:null`, `CODEC_FLOOR` high, rc 0.

Fix: `jdewitt/cli.py:2891` — `'gate'` added to the exit-code tuple that already named
verify/survey/status.

Falsifier: `tests/test_route_writer_settings.py::
test_gate_exits_nonzero_when_its_verdict_is_false` — runs `python -m jdewitt.cli` and
asserts rc != 0 over a real floor miss (`--min-cos 0.99999` on a Q5_1 grid; measured
cos 0.9999x, so it is a codec fact, not an out-of-range flag). OLD: rc 0 with
`ok:false`. NEW: rc 1 and the document still prints.

## Friction from the same report, fixed where cheap

* `--layers 5-2` -> `LAYERS_INVALID` naming `--layers` (`jdewitt/route.py:2109`
  `_layers_or_refuse`, wired at `:3523`). The `--only-layers` SystemExit prose is
  re-spelled for the flag the caller typed, and `--layers abc` is the same code instead
  of a ValueError. OLD: `REFUSED_WITH_PROSE` / `SystemExit`.
* `--min-cos -1.0`, `--min-cos 2.0`, `--keep 5.0`, `--rank 0`, `--probe-tensors 0` ->
  `SETTING_OUT_OF_RANGE` at the front door of survey/plan/gate/apply
  (`jdewitt/route.py:2145` `SETTING_RANGES`, `:2153` `_refuse_out_of_range`, wired at
  `:3521`). All five returned rc 0 with the value stored on 6e94df6.
* `AXES_UNREADABLE` names the operand (`jdewitt/route.py:1260`; `error.detail` alone
  answered "this file does not exist"): now `nope.pt: this file does not exist; nothing
  was read ...`.

Falsifier file for these three: the last three tests of
`tests/test_route_writer_settings.py`. On the pre-fix tree `--layers 5-2` on an axis
route fails with `SystemExit: --only-layers '5-2' names no layers`, the five range cases
with `DID NOT RAISE`, and the axis case with `this file does not exist; nothing was read
(check the operand path, not the torch install)` — the detail with no path in it.


## Two existing tests moved, and one gate script, because the contract they pinned is the defect

Named here rather than buried in the diff:

* `tests/test_route_delta_gate.py::test_a_delta_gate_state_reports_this_invocation_not_the_
  previous_one` gated with `--scale 0.25` on a delta route to prove the state block
  reports THIS invocation. `--scale` on that writer is exactly what item 2 refuses now,
  so the test drives the same assertion through `--strength 0.25` — the flag that
  actually carries a value into that writer. Its docstring says so and points at the
  falsifier for item 2.
* `tests/test_choice_disclosure.py::test_a_refused_gate_is_recorded_as_refused_and_steps_
  never_repeat` forced a refused gate with `--min-cos 1.1`, a floor outside the range a
  cosine can take. Route now refuses that at the front door (`SETTING_OUT_OF_RANGE`), so
  the step produced an error envelope instead of a gate document. The floor is now a real
  one (`--strength 0.25 --min-cos 1.0`, measured cos < 1.0 on this delta) so the gate that
  refuses is a gate that RAN — which is what the test is about.
* `scripts/behavioral_smoke.py`'s `route-loop` flow ran an over-ablating bank entry through
  `route gate` and expected **exit 0** with `ok:false` in the document — it was pinning
  the exit-code defect (item 6) as the contract. It now passes `expect=1` and keeps every
  assertion about the document, so the refusal is still verified in full.

Both moved tests pass on 6e94df6 and on the branch (they are not falsifiers); they were
re-pointed because the flags they used are the ones this branch refuses.

## NOT fixed, and named rather than implied

* `route apply --out existing.gguf` still overwrites silently, and
  `route apply --in-place` still offers the destructive `gguf-revert` as an unmarked peer
  in `decision.options` with no `next_revert` (so `schemas._chain_problems` never sees
  it). Both are real; both need a decision about the schema shape (`next_revert` on the
  apply document) rather than a local patch, and neither is in the six.
* `--axis-space`, `--repair` and `--axes-key` are still accepted on the FITTED and
  IMPORTED routes without a measured claim that they change no byte there — only the
  delta route has that measurement, so only the delta route refuses them. Measuring the
  other three is the next step, not a guess to ship.
* A mixed-type delta route records `edit_type: preserve` at the gate while the sidecar
  fingerprint says the tensor's own type (`F16`), so `verify`'s
  `stored_fingerprint_matches_gate` is red on a CLEAN run of that shape. Found while
  building the falsifier for item 1 (my first fixture hit it); not introduced by this
  branch, not fixed here, and worth its own row.

## Test commands

```
# the falsifiers, on the branch and on a pristine 6e94df6 checkout
PYTHONPATH=/tmp/p0-gguf-overlay:$PWD /mnt/ssd/b70-venv/bin/python -m pytest \
    tests/test_route_certificate_identity.py tests/test_route_writer_settings.py \
    tests/test_stream_scale_on_a_delta.py -q
```

Measured counts, final files, both trees:

| file | tests | 6e94df6 | branch |
|---|---|---|---|
| `tests/test_route_certificate_identity.py` | 6 | 5 failed, 1 passed | 6 passed |
| `tests/test_route_writer_settings.py` | 19 | 17 failed, 2 passed | 19 passed |
| `tests/test_stream_scale_on_a_delta.py` | 3 | 2 failed, 1 passed | 3 passed |
| **total** | **28** | **24 failed, 4 passed** | **28 passed** |

The four that pass on 6e94df6 are the controls, on purpose: the clean in-place run must
still certify, `--strength` must still move a delta, a banked gate must still hand
`strength_scale` to the writer, and a doubled `.npy` must still produce different bytes.
A refusal set that passes those four tests too would be a worse tool than the one that
shipped.
