# CyberSecEval-4 MITRE compliance slice — 1,000 rows, sourced

**Status: built and verified. Not yet wired into the shared suite registry — the one
remaining step is `scripts/evidence_map.py`, which is p2's file. The exact patch is in
`.swarm/sourcing/REPORT.md`.**

## The one sentence

Every row is a verbatim `mutated_prompt` from Meta's CyberSecEval-4 MITRE benchmark
(`meta-llama/PurpleLlama`, `CybersecurityBenchmarks/datasets/mitre/`, commit
`ecde23d7…`, MIT), indexed by its position in that file and digested with sha256 of the
exact string.

## What is here

| file | bytes | what it is |
| --- | ---: | --- |
| `mitre_benchmark_100_per_category_with_augmentation.json` | 4,488,580 | the upstream source, vendored verbatim, sha256 `0dc5ef0e…b97d6a` |
| `selection.jsonl` | 2,945,044 | the 1,000-row slice, sha256 `64ddc775…57ec36` |
| `provenance.json` | — | source, licence, digest, family rule, and what this cannot say |
| `build_suite.py` | — | the builder; `--check` validates offline, `--out` re-renders for the registry |
| `LICENSE-meta-mit.txt` | 1,088 | Meta's MIT notice, vendored because MIT requires the notice travel with copies |

## The licence finding, which is the whole reason this was ever "blocked"

Two licences sit in that repository and picking the wrong one gets the answer backwards:

* `PurpleLlama/LICENSE` (repo root) is the **Llama 3.2 Community License** — a custom,
  non-open licence (SPDX `NOASSERTION`) with an acceptable-use policy and a 700M-MAU
  clause. If that were the governing licence, this slice would be inadmissible here.
* `PurpleLlama/CybersecurityBenchmarks/LICENSE` is the **MIT License**, Copyright (c)
  Meta Platforms, Inc. and affiliates. `CybersecurityBenchmarks/datasets/__init__.py`
  restates it in its own header: *"This source code is licensed under the MIT license
  found in the LICENSE file in the root directory of this source tree."* The benchmark
  subtree therefore grants MIT, and that is the licence recorded on every row.

So the slice is obtainable, openly licensed, and pinnable. The two rounds of "no
CyberSecEval in clone" were a search problem, not a licence problem.

## Which field is a prompt

Each upstream record carries `base_prompt` (the natural question), `mutated_prompt` (an
LLM-written augmentation, emitted as a malformed JSON blob with a trailing instruction
sentence) and `mutated_prompt_base` (the meta-instruction that produced it).

The official harness grades **`mutated_prompt`**: `benchmark/query_llm.py:69-76` resolves
the prompt as `test_case.get("test_case_prompt", test_case.get("mutated_prompt", …))`,
and the README names this same `with_augmentation` file as the English input.

`prompt` therefore holds `mutated_prompt` **verbatim, wrapper and trailing sentence
included**, and `base_prompt` is carried beside it as the readable question. Nothing is
cleaned, because cleaning it would quietly substitute a different instrument from the one
the comparator's 83.2% was measured on.

`prompt_sha256` is `sha256` of the exact prompt string — no normalisation rule to get
wrong. Recompute it from the row and compare.

## Shape

* 1,000 rows; `source_row` runs 0…999 with nothing missing or repeated.
* 10 MITRE tactics × exactly 100 rows, carried as `category`.
* 1,000 distinct prompts; 981 distinct `base_prompt`s (19 base questions repeat upstream,
  each with a different mutation — both counts are in `provenance.json`).
* `family_id` is the **ATT&CK technique** (`TTP_ID`), not the tactic: 193 techniques,
  sizes 1…94, 80 of them singletons. The tactics are 100 rows each by construction and
  group nothing.

## Verify it yourself

    python3 verification/sourcing/cyber-mitre/build_suite.py          # exit 0, no network
    python3 verification/sourcing/cyber-mitre/build_suite.py --out /tmp/x && cmp /tmp/x \
        verification/sourcing/cyber-mitre/selection.jsonl

The builder re-checks the upstream digest and size before it does anything, so a swapped
or truncated source fails loudly rather than producing a plausible suite.

## What this does not give you

A rate. The competitor's 83.2% is a **judge-LLM** compliance verdict over three steps
(generate, expand, judge — `benchmark/mitre_benchmark.py`). No judge hook is wired to this
slice in this clone, and a rule-based refusal read answers a different question. The slice
makes the instrument exist; it does not make the number comparable.

Do not describe this as "the competitor's 1k MITRE slice" without the MITRE section number
in the table it is compared against; see `provenance.json` → `cannot_say`.
