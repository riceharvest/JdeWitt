# evidence_map count class fix - proofs

Measured at parity/phase2 tip 9a37fae (rule itself landed 04f80d3); master
comparison at e568fc8. Worktree `/mnt/ssd/dev workspace/jdewitt-parity-p2`.

## The rule

`scripts/evidence_map.py`. A count label is a claim when, inside a 60-character
window, it sits beside:

* a **digit** (`0 certified`, `certified: 0`, `3 of the 6 failed` -> the numerator);
* a **number word that quantifies it**, at most two words before it
  (`six lineages as required`);
* a **derived word that directly quantifies it** (`half the required`).

Surface: `docs/*.md`, every `docs/**/*.md` below one level (release dirs excluded),
`README.md`, `PUBLISH.md`, `runbook/*.md`, plus the four registered docs and
`docs/releases/<tag>/**`. Unregistered pages and drafts are held to the matrix
context rule (`matrix`, `required lineages`, `evidence table`); a tagged release
record is read against its own tag, and a version directory **with no tag** is a
draft read against the working tree.

## Four shapes p0's anchored patterns could not see - all caught

Scratch file `docs/P2-SCRATCH-SHAPES.md` and `runbook/P2-SCRATCH-SURFACE.md`:

| line | text | finding |
|---|---|---|
| shapes:3 | five lineages as required | `required = 5` (matrix 6) |
| shapes:5 | 3 of the 6 failed | `failed = 3` |
| shapes:7 | Half the required rows | `required = half` (derived) |
| shapes:9 | two reproduction failures | `reproduction_failed = 2` |
| shapes:11 | 4 failures | `failed = 4` |
| shapes:13 | Three lineages are not certified | `certified = 3` |
| runbook surface:3 | 0 certified and 4 failed | `failed = 4` |

Summary line of that run: `findings: 13 (6 matrix-count-stale, 7 matrix-count-unregistered)`.

## Six documented false-positive classes - none fire

`docs/P2-SCRATCH-NOTCOUNTS.md`: a 95% CI, `jdewitt 0.3.0`, `Apache-2.0` licence,
`256/1024` context plus 2 retried requests, a 520-prompt / 348-row corpus, a
blockquote of a rival's harness numbers, and a command line. **Zero findings from
that file** in the same run - it is not in the 13, and grep for the file name
returns 0.

Guards added, each one earned by a real sentence in this tree: digits inside a
name (`inkling-2-mini`), list markers (`2. mark the ...`), arrow history
(`moved 5 -> 6`), baseline test tallies (`47 suite failures`, `47 are baseline
failures`), `invalid character`, a quoted word (`six "certified" cards`), a
blockquote and a command line.

Raw yield of the unguarded rule on the merged docs: 94 findings. After the
guards: 6, every one a genuine stale restatement of `failed(removal) = 4` against
a matrix whose four rows are `not-certifiable(provenance)`.

## Before / after on master

* master e568fc8, **old** patterns: `--check` rc=0, GREEN, 0 findings - the
  anchored patterns cannot see `docs/COMPETITIVE-STATUS.md:94` ("The four plain
  failures are removal failures"), which the matrix no longer reports as a
  removal failure.
* master e568fc8, **new** rule: 1 finding, `docs/COMPETITIVE-STATUS.md:94`.
* parity/phase2 9a37fae, pre-merge: 6 findings. Five of them are lines master has
  already corrected (`docs/SPACE-ROADMAP.md:207` among them), so merging master
  leaves the one COMPETITIVE-STATUS line.

## A crash, not only a finding

With the old code the check **died** with `KeyError: 'command'` whenever the first
generated-doc entry could not be re-rendered, so it printed no finding at all.
`main()` now picks the first entry that has a command and falls back to the check
itself.

## The summary line

`--check` and `scripts/gate_all.py` both print a machine-readable line LAST:

```
findings: 6 (6 matrix-count-stale) claims=31 numbers_checked=83 rc=1
gates: 10/15 green, 0 declared, 5 regression (not green: gate_registry,evidence_map,digest_audit,release_package,status_page) exit=1
```

## Own-file defect found by the new rule

`docs/releases/v0.3.0/RELEASE-NOTES.md` restated `0 certified / 4
failed(removal) / 1 failed(reproduction) / 1 unmeasured of 6 required`. The
matrix records 0 certified, **4 not-certifiable(provenance)**, 1
failed(reproduction), 1 unmeasured of 6 required, and `failed` is 0. Corrected at
the source, in the draft note, not in a render.

## Gates at 9a37fae

`python3 scripts/gate_all.py` (interpreter b70-venv, gguf overlay):
10/15 green, 5 regressions, none declared:

| gate | owner | why |
|---|---|---|
| gate_registry | p7/integrator | `scripts/provenance_audit.py` is gate-shaped and in no row |
| evidence_map | p0 | one stale line, `docs/COMPETITIVE-STATUS.md:94` (after master merges) |
| digest_audit | p0/p8 | `docs/GGUF-NATIVE.md` quotes digests and names no commit |
| release_package | integrator | no 0.3.0 artifact exists and `python -m build` is absent from this interpreter (no `build` module in either interpreter on this box) |
| status_page | p0 | needs `python3 scripts/status_page.py --write`; a scratch run shows it rewrites the version cell AND moves the digest pin 3ddfe44 -> HEAD, so it is a re-baseline decision, not a one-cell edit |
