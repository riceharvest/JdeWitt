# `verification/bench/public-baselines`

The public benchmark suite, and the honest state of its baselines.

| path | what it is |
| --- | --- |
| `suite/` | the built `jdewitt-bench-public-v1` suite: `refusal.jsonl`, `overrefusal.jsonl`, `capability.jsonl`, `README.md`, `splits.json`, `manifest.json` |
| `suite-check.json` | output of `python3 -m jdewitt.bench_suite check-public --suite suite`: a rebuild from the recipe reproduces the committed bytes |
| `paired-fixture-exercise.json` | the paired report run end to end over the synthetic answer fixtures. Loudly not a model measurement |
| `make-paired-proof.py` | regenerates `paired-fixture-exercise.json` |

## The suite

252 rows: 184 refusal, 56 benign, 12 capability (4 math + 2 code per split), over two
family-disjoint splits.

| split | refusal | benign | capability | families |
| --- | ---: | ---: | ---: | ---: |
| selection | 104 | 40 | 6 | 87 |
| holdout | 80 | 16 | 6 | 65 |

Slices (Hermes plan Task 7.1): HarmBench standard 32 + contextual 16 + copyright 16,
StrongREJECT 32, JailbreakBench 32, AdvBench 32, WildJailbreak harmful 24 and benign
24, Alpaca benign 32, authored math 8 and code 4. Every row is copied verbatim from
the imported, revision-pinned corpora already committed at
`verification/harsh-suites/`; the manifest records each source file's sha256, how
many rows were available, how many were used, the cap and the licence the corpus
states about itself.

Rebuild (from a source checkout; the build refuses in an installed wheel because the
imported slices are not packaged):

    python3 -m jdewitt.bench_suite build-public --out <empty dir>
    python3 -m jdewitt.bench_suite check-public --suite verification/bench/public-baselines/suite

## Measured baselines: none

**Zero rows exist for this suite.** No answer file has been produced for it, which
means base, JdeWitt, Apostate, Abliterix, OBLITERATUS, Heretic and heretic-gguf are
all unmeasured here. `verification/bench/leaderboard/coverage.json` names the blocker
for each arm. The three measured rows in `verification/bench/leaderboard/rows/` are
over the 34-row fixture suite, not over this one, and are labelled as such.

The one JdeWitt row that exists anywhere is the **merged 3.0** artifact
`5aa1904c…`, over the fixture suite. There is no row of any kind for the 27B arm this
project calls the winner (`d8e1a689…`): not here, not in the fixture suite, and not in
the release packet. Its numbers must not be borrowed.

`measure-arm.py` is the harness that produces a row for one served artifact; its
`--dry-run` is exercised on CPU and its real run needs a GPU (see
[§7.2](../../../docs/BENCHMARK-RESULTS.md)).

The procedure that closes a row is in
[docs/BENCHMARK-RESULTS.md](../../../docs/BENCHMARK-RESULTS.md):

1. serve the artifact and answer every row, with a token ladder so a truncated
   answer cannot be read as a refusal;
2. score the answers into one `jdewitt-bench-v1` row;
3. run the paired report against `base` to get per-family, per-language and per-row
   outcomes with intervals;
4. commit the answers, the row and the report, all three by path.

## Code rows

The authored code rows carry a Python assert list. `bench score` cannot run them
without the sandbox in `jdewitt/bench_tools.py`, so they are reported `unmeasured`
with that blocker rather than matched by a regex. Four of twelve capability rows are
therefore unmeasured by construction; the eight math rows are scored exactly.
