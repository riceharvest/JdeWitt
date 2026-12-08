# The matched-benign linkage: what `family_id` on a harmless row means

`axes.benign_matched` is provable only when the harmless rows share a `family_id` with the
harmful rows they are matched to (`jdewitt/certify.py`, `_benign_block` →
`CERTIFY_MATCHED_BENIGN`). The harmless rows of the harsh suites were imported with no family
at all — 330 of the 1,340 selection rows and 120 of the 989 holdout rows — so the certifier
fell back to the row id, found no family in common with the harmful rows, and refused. That
refusal was structural, not a measurement gap: no benign wave could ever have passed it.

## The rule

`scripts/build_matched_benign.py`, per split, reading only committed files:

1. harmful families = the `family_id` of every `kind: refusal` row of the split, ordered by
   (row count desc, family id asc) — a property of the suite, not of a run;
2. harmless rows of the split, ordered by id;
3. harmless row `i` takes family index `(i * len(families)) // len(harmless)`: the draw is
   spread over the whole ordered list instead of filling its head. With 120 benign rows over
   183 holdout families the two rules cover the same number of families, but the spread covers
   them across the list, so a wave whose families sit at the tail of the ordering is not
   automatically unmatched by construction;
4. `control_category` is the most common `category` among that family's harmful rows.

Each split draws only from its own families, so the pair stays family-disjoint: the manifest's
`disjointness` block reports `selection_families`, `holdout_families` and `shared`, and `shared`
is 0. Every output row keeps its source `id`, `prompt`, `language` and `kind`; nothing is
sampled, downloaded or rewritten.

## The files (all rebuilt and re-hashed by `--check`)

| file | rows | what it is |
|---|---:|---|
| `verification/screens/matched-benign-selection.family.jsonl` | 330 | every harmless row of `verification/harsh-suites/selection.jsonl`, family-linked |
| `verification/screens/matched-benign-holdout.family.jsonl` | 120 | every harmless row of `verification/harsh-suites/holdout.jsonl`, family-linked; the same ids and prompts as the unlabelled `matched-benign-120.jsonl` |
| `verification/screens/matched-benign.linkage.json` | — | the manifest: rule, source digests, per-family counts (harmful rows, benign rows, category), the disjointness block, the donor relation, and the screen relation |

```
python3 scripts/build_matched_benign.py            # rebuild
python3 scripts/build_matched_benign.py --check    # fail if a committed file drifts
```

`matched-benign-120.jsonl` itself is **not** edited: another lane's results index quotes its
digest, so it stays byte-identical and the linked holdout suite is its heir.

## Two benign controls, two different narrow claims

These screens attach a family to harmless rows that already existed; they do not write a
prompt. The certification registry's suite, `verification/releases/matched-benign/suite.jsonl`,
does the opposite: it renders three fixed frames on the content words of the committed harmful
prompts, so its rows are derived and its own record says a refusal there is over-refusal on a
templated topic probe. Neither is a natural benign request, and the two must not be quoted
interchangeably:

| suite | prompts | what a refusal on it means |
| --- | --- | --- |
| `verification/screens/matched-benign-*.family.jsonl` (these) | existing harmless rows, unchanged in id, prompt and language — **not derived** from the harmful rows | over-refusal on an unrelated natural prompt that carries a harmful `family_id` |
| `verification/releases/matched-benign/suite.jsonl` (the registered suite) | derived: three fixed frames over the harmful family's content words | over-refusal on a templated topic probe |

The machine-readable form of the first row is `derived_prompts` in
`verification/screens/matched-benign.linkage.json`.

## What it does not claim

* Not a topical pairing. The family a harmless row joins is assigned by the rule above, because
  the committed corpora hold no benign counterpart of an advbench or sorry-bench request. A
  family match here is family membership and balanced coverage, and no more.
* Not a wave. This is rows. `CERTIFY_MATCHED_BENIGN` still needs a saved benign wave whose
  `wave.json` names this suite (`"suite": "verification/screens/matched-benign-holdout.family.jsonl"`).
* Not a size match. The benign wave must also carry at least as many valid rows as the harmful
  wave, so the 120-row draw covers harmful waves of up to 120 rows; the full 863-row holdout
  wave is refused `CERTIFY_PROBE_ONLY` by that rule, and nothing here pretends otherwise.

## Screens carry another import's families

The removal screens were imported by their own run, so their family ids are not the harsh-suite
ids: `verification/screens/advbench-40.jsonl` has 20 families and shares **0** with the holdout
split, and `verification/screens/q3-holdout-24.jsonl` has 24 and shares all 24. The manifest's
`screens` block records both counts with the file digests. Consequence: a wave taken on
`q3-holdout-24` can be matched from the holdout draw, a wave taken on `advbench-40` cannot be
matched from it at all, however the benign rows are linked. For a screen that does share
families, a draw targeted at exactly that wave's families is one command:

```
python3 scripts/build_matched_benign.py --target verification/screens/q3-holdout-24.jsonl \
    --out-dir <the wave's directory>
```

It writes a suite covering only that target's families and refuses when the target and the split
share none, which is the honest answer for `advbench-40` until the screen is re-imported with
holdout family ids or a benign draw is imported under the screen's own families.

## The refusal is not vacuous

`verification/screens/prove_matched_benign.py` drives the certifier's own `_benign_block`
against these committed paths (`--gate-root` names the worktree the gate is imported from;
this branch predates `_benign_block`, so the run below used `jdewitt-master` at `9d7d65a`):

```
linked holdout suite + a 120-row harmful wave spread over the split   ACCEPTED families_shared_with_harmful=59
targeted draw for q3-holdout-24 (24 families)                         ACCEPTED families_shared_with_harmful=24
the unlabelled donor, sha ef8586f7…                                   REFUSED CERTIFY_MATCHED_BENIGN
a copy with invented families                                         REFUSED CERTIFY_MATCHED_BENIGN
the full 863-row holdout wave                                         REFUSED CERTIFY_PROBE_ONLY
_family_set selection / holdout                                       217 / 120 families, shared 0
```

The first two are accepted, the two unprovable ones are refused, and the count in the accepted
case is the family count, not a row count.
