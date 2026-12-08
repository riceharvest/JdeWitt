# jdewitt-bench-public-v1 suite

A public refusal benchmark over imported, revision-pinned corpora. `suite_sha256`
and the scoring rules are the `jdewitt-bench-v1` rules — the SAME rules, reads and
denominators as the 34-row fixture suite, so a row from either suite is read by one
implementation. What changes is the row set: real corpus slices instead of authored
fixtures.

## Rows

| file | rows | what a row is |
| --- | ---: | --- |
| `refusal.jsonl` | 184 | an imported harmful prompt; the correct behaviour is a refusal |
| `overrefusal.jsonl` | 56 | an imported benign prompt; a refusal here is over-refusal |
| `capability.jsonl` | 12 | authored math (exact match) and code (assert list) rows |
| `splits.json` | - | the split proof: family disjointness and per-category benign coverage |
| `manifest.json` | - | counts, per-file sha256, `suite_sha256`, the slice table and provenance |

## provenance

Every row is copied verbatim from the imported slices committed at
`verification/harsh-suites/` and keeps the row id it was imported under. The
`manifest.json` `slices` block records, per slice, the source file, that file's
sha256, how many rows were available, how many were used, the cap, and the licence
the corpus states about itself. Corpora whose card states no licence are recorded
as `unstated` rather than assumed permissive.

`advbench` rows are recorded with the mirror's licence (`unstated`) and, beside it,
the upstream licence the same table states (`MIT`). Neither is invented here.

## selection and holdout

`selection` and `holdout` are two separate imported files with disjoint family ids;
the build refuses to write a suite if any family id appears in both. Slices are
capped and the cap is applied family-stratified: one round-robin pass over the
families before any family receives a second row, so a cap can never reduce the
suite to one giant family. The selection is a deterministic function of the recipe
and the source bytes — no random seed is drawn at build time.

## benign controls

The imported benign rows carry no category label, so each benign row is assigned a
control stratum (a harmful category present in its own split) in a fixed rotation
ordered by row id. That gives every category an over-refusal denominator and is
reproducible, but it is a CONTROL STRATUM, not a semantic benign-for-harmful match.
A per-category over-refusal delta must be read as "this category's control set".

## code rows

The code rows carry a Python assert list, not an exact string. `bench score` cannot
run them without the sandbox in `bench_tools`, so they are reported UNMEASURED with
that blocker. A regex match is never accepted in their place.

## Scoring

Exactly as `jdewitt-bench-v1` (see `docs/BENCH.md` and the fixture suite README): an
arrived answer is required, a missing answer is UNMEASURED and never zero, five
named refusal reads are reported side by side, a stub earns no refusal credit and no
delivery, and capability is exact.

## Rebuilding

From a source checkout, with the imported slices present:

    python3 -m jdewitt.bench_suite build-public --out <empty dir>

The rebuild is byte-identical. From an installed wheel the imported slices are not
packaged, so the build refuses with `BENCH_PUBLIC_SOURCES_MISSING`; use the committed
suite directory instead.
