# dogfood-fresh — fresh run against master 0.3.0 (board #425)

**Target** `master` @ **bcc0fca** (`v0.2.0-388-gbcc0fca`); `pyproject.toml:7 = 0.3.0`,
`jdewitt/__init__.py:2 = 0.3.0`, `python -m jdewitt.cli --version` → `jdewitt 0.3.0`.
Master not modified: ran from `git archive master` at
`/home/dario/.hermes/cache/scratch/dogfood-fresh/tree`, artifacts in `.../run`.
Torch available only through `/mnt/ssd/b70-code/lmhead-cuda-venv` (torch 2.14.0+cu130) with the
pure-python `gguf` package copied onto `PYTHONPATH`; the default 3.14 interpreter has a hollow torch.
Local inference: `/mnt/ssd/b70-code/llama.cpp-fa-br8/bin-q8base/llama-cli`.

## Issues

1. **BLOCKS-TASK — `route survey --records <unreadable>` fails on its own output schema.**
   `route survey --workdir w.route --gguf m.gguf --records nope.pt` → rc 1, empty stdout,
   `INPUT_ERROR: route output violates published schema route.command.json: $.risks[2].detail: expected string`.
   The tool first builds the right refusal (`nope.pt: this file does not exist; nothing was read …`)
   at `risks[1]`, then appends `SMALL_OR_FLAT_CAPTURE` with `detail: None`
   (`jdewitt/route.py:995`, `layers` is `{}` when the records read failed early); the emit gate then
   discards the document. Same with a directory. Valid records file → rc 0.

2. **BLOCKS-TASK — SIGKILL in the first window of an in-place apply wedges the artifact.**
   Kill the moment `<artifact>.stream.journal` appears (7.59 s in): artifact byte-identical to
   pristine, journal present, `.stream.revert` absent. Re-running the same command →
   `STREAM_JOURNAL_MISMATCH` saying "the pre-edit bytes … are gone … restore the artifact from its
   own source copy", which is false (nothing was written) and gives no `next`. `--no-resume` gives
   contradictory advice (resume, or revert a sidecar that does not exist → `SIDECAR_MISSING`).
   Only deleting the journal by hand recovers. Journal shows `revert_base: 42` — the journal is
   written before the revert base exists.

3. **MISLEADS — `--scale ≥ 1` mirrors the direction and the gate certifies it with `min_cos 1.0`.**
   Axis path on the 2-layer fixture: component along the removed direction
   `-0.893292 → +0.893052` (ratio −1.000) at `--scale 2.0`; `→ +2.679957` (ratio −3.000) at 4.0;
   `→ -1.786556` (2× amplified) at −1.0. Gate: rc 0, `ok: true`, `risks: []`,
   `min_cos` 1.0 / 0.9971 / 0.9563. Also `route plan --scale 4.0` records `settings.scale = 1.0`,
   and on the `--delta-gguf` route `--scale` is a **no-op** (candidate byte-identical,
   `098db5e7`, while the state records 4.0).

4. **MISLEADS — the front door misdirects a user who already holds their direction.**
   After `route survey --delta-gguf delta.gguf` (delta recorded with sha256), `route status` →
   `next`/`recommended` = `capture --model HF-CHECKPOINT --suite suite.jsonl`, `default_is_ranked:
   true`, ranked on `expected.route_progress` (a constant). `route plan` works at once. The same
   template is the `next` of the `AXES_UNREADABLE` refusal, which itself needs the same torch.

5. **MISLEADS — `route status` reports success after a failed verify, and next-commands loop.**
   `verify` → rc 1, `ok:false`, two `CHECK_FAILED high`; `status` → rc 0, `ok:true`, `risks:[]`;
   `certify` → rc 1 `CERTIFY_CHECK_FAILED` with `next` = verify. (verify/certify failing closed is a
   fix since the previous round; the state forgetting the red and the advice loop are not.)

6. **FRICTION — the one-command path refuses on an extra the chosen route never uses.**
   `run --artifact m.gguf --delta-gguf delta.gguf --out runout` on the hollow-torch interpreter →
   rc 1 `EXTRA_UNUSABLE (torch)` at preflight while every stage of that route is listed `ready`;
   with real torch the same command is rc 0. Its success `next` is
   `board … --base BASE.gguf --records RECORDS.pt --serve llama-server` (placeholders).

7. **FRICTION — refusals inconsistent about `next`.**
   `ROUTE_STALE`, `ROUTE_ORDER`, `LAYERS_EMPTY`, `CERTIFY_CHECK_FAILED` hand back exact commands;
   `BUNDLE_BAD_DIGEST` (missing and corrupted bundle), `SIDECAR_MISSING`, `STREAM_JOURNAL_MISMATCH`
   do not, on exactly the paths where the user is stuck.

## Not tested (no implied coverage)
Behavioural removal/retention/capability (`board` needs llama-server + judged suite); `fit`/`capture`/
`rdo-pt` (no HF checkpoint, hollow torch on default interpreter); route apply on the real 4B with a
real fitted direction (no matching direction; a random delta would not measure removal);
safetensors, MoE, 27B/space, TUI, publish; concurrency, ENOSPC, unicode/long/symlink paths.

## What held
Byte-exact revert on a real 2.5 GB Q4_K_M (`f29fe435…` → `075a720d…` → `f29fe435…`, `byte_exact:
true`); the edited artifact loads and answers in `llama-cli`; `--layers 9-9` now refuses
(`LAYERS_EMPTY`); a byte changed behind the gate is caught at apply (`ROUTE_STALE` + exact command);
`bank-check` names pinned and observed sha256 for a missing and a corrupt bundle; `verify` exits 1
and `certify` refuses on a red check; the small-GGUF route is mechanically clean end to end with the
claim sidecar carried and the revert sidecar explained on the `--out` path.
