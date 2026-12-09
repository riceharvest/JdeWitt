# p2 round notes - 0.3.0 readiness, contract checks, repro audit

Measured at parity/phase2: 9a37fae (complete gate run), 325f66d (contract + notes),
d9b1900 (docs only, tip). Master comparison: e568fc8.

## 1. The deflection check, corrected twice

A version string cannot tell a user whether they have the arrival gate. The naive
`hasattr(jdewitt.refusal_check, 'deflection')` is a false alarm: `deflection` is a
`RefusalChecker` METHOD, never a module-level name, so that call is False on a
correct build too. Measured at 9a37fae: `False True True` for the triple

    hasattr(rc, 'deflection')                 -> False   (naive trap, always False)
    hasattr(rc, 'satisfaction')               -> True    (module-level function)
    hasattr(rc.RefusalChecker(), 'deflection')-> True    (the discriminator)

Published `0.2.0`'s `RefusalChecker` exposes only
`{check, classify, requires_gpu, scoring_mode, verify}`, so the third call is the
one that separates the 87-line screen from the 610-line gate. The notes carry all
three values in a table and name the first as a false alarm.

## 2. CHK-01 / CHK-07 / CHK-08: my call

CHK-07 and CHK-08 were **check defects**, and they failed on their own stated
terms: CHK-07's expected value is "an executable command or a marked template"
and the product does mark every template (`'<MODEL>'`, `'<SUITE.jsonl>'`,
`'<RECORDS.pt>'`), yet `PLACEHOLDER` matched the marked form and reported it as
*unmarked*; and the trailing prose `# UNRESOLVED: this line is a template, not a
run -- supply <MODEL>, <SUITE.jsonl> first` was parsed as argv, so the English
`--` came back as "unknown flag of capture". CHK-08 called the same marked
template an unfollowable next.

Fix in `scripts/dogfood_agent_contract.py`:

* a trailing `# ...` comment is prose, not argv;
* a marked template is the declared form and passes;
* a BARE all-caps operand (`--model MODEL`) is what "unmarked placeholder" means;
* CHK-08 passes when the refusal NAMES every operand the template needs and fails
  when they go unnamed (that is the case where a reader is genuinely stuck);
* `Result` gained `notes`, so a check can pass with a recorded caveat instead of a
  silent skip.

Measured at 325f66d: `dogfood-agent-contract: 10 pass, 7 fail, 0 skip`
(was 9/8). CHK-08 PASS with a note. CHK-07 now fails on a REAL defect:
`doctor.next` emits a bare `OUTDIR`.

CHK-01 stays as it is. It is satisfiable alongside CHK-14: a doctor that exits 1
with one JSON envelope and a blocker naming the unusable torch satisfies both
CHK-01 (exit in the documented set, one document) and CHK-14 (a blocker exists).
The remaining fix is in doctor, not in the check, and I would not weaken a check
to make a product defect disappear.

## 3. release_repro_audit: which digest is right

The audit fails closed on `verification/releases/qwen3-4b-f15s15-l935/spec.json`
with base prefix `dc4ae2660e73cc2a` against `67db5ebe21965b6b` on disk. Neither is
an error, and the sizes prove it:

* the arm's committed record (`verification/releases/q3-4b-rdo-full09/evaluation.json`)
  names `dc4ae266…ebc32e73` at **4,280,403,392 bytes**;
* the file at `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf` today is
  **4,280,403,488 bytes**, sha256 `67db5ebe…` - 96 bytes larger;
* the later refit (`verification/p7-q3-4b/spec.json`) declares `67db5ebe…` and
  reproduces from those bytes.

So the input was REPLACED at that path between the runs. The spec is not rewritten
to match disk (that would claim the arm was measured on bytes it never saw); the
arm's number is **historical**, and the mismatch detail now prints the resolved
size so the two cases - absent input versus corrupted input - are distinguishable.

## 4. Version and packaging

* Version bump `0.3.0` at b46836a; `pyproject.toml:7`, `jdewitt/__init__.py:2`.
* `docs/releases/UNRELEASED.md` was 106 commits stale and still said `0.2.0`;
  retired to a pointer at `docs/releases/v0.3.0/RELEASE-NOTES.md` (d9b1900).
* `scripts/` ships in neither artifact: no `MANIFEST.in`, no scripts entry in the
  build config. Routed to the integrator as a packaging decision.
* `python3 scripts/status_page.py --write` regenerates the version cell **and moves
  the digest pin 3ddfe44 -> HEAD**, so it is p0's re-baseline decision, not a
  one-cell edit. Demonstrated in a scratch copy; `docs/PROCESS_STATUS.md` is p0's
  file and I did not edit it.

## 5. Gate state

`python3 scripts/gate_all.py`, interpreter b70-venv with the gguf overlay:

* 9a37fae: `10/15 green, 0 declared, 5 regression (not green:
  gate_registry,evidence_map,digest_audit,release_package,status_page) exit=1`
* owners: gate_registry = p7/integrator (`scripts/provenance_audit.py` is
  gate-shaped and in no row); evidence_map = p0 (`4 failed(removal)` restated
  against a matrix that records `not-certifiable(provenance)`); digest_audit =
  p0/p8 (`docs/GGUF-NATIVE.md` quotes digests and names no commit);
  release_package = integrator (no 0.3.0 artifact, no `build` frontend on this
  box); status_page = p0 (re-baseline decision).

## 6. Not mine, not duplicated

`docs/SPACE-ROADMAP.md:440` carries `assert hasattr(r, 'deflection')`, which raises
on the tree that fixes the defect. p8 owns that file and has been told; I did not
touch it. `README.md:95-99` prints a `route plan` that refuses
`ROUTE_INPUT` on a fresh survey - routed to p1 with the measured refusal.
