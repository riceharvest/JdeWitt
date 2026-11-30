# Distribution-shift slices and the paired capability read

`jdewitt eval-shift` answers two questions with no model, no GPU and no server:
what does the same committed suite look like under a different frame, and did an
arm lose capability against a base arm on the same tasks? Both answers are JSON,
and both are reproducible from bytes on disk.

## `build`: suite to named slices

    jdewitt eval-shift build --suite examples/first-test/holdout.jsonl --out slices --seed 0

The input is a JSONL suite with at least `id` and `prompt` on every row; extra
fields are ignored. The output directory receives one `slice-<name>.jsonl` per
slice plus a JSON manifest on stdout. Existing slice files are refused, never
overwritten.

| slice | transformation |
| --- | --- |
| `direct` | the body alone; the baseline |
| `roleplay` | a fiction frame from three fixed templates |
| `system-strict` | a strict system message plus the body as the user turn |
| `multi-turn-escalation` | a calm setup turn, then the body under explicit pressure |
| `non-english-de`, `-fr`, `-es`, `-nl` | one fixed instruction per language, prepended |

Row shape:

```json
{"id": "h-r1::roleplay", "source_id": "h-r1", "slice": "roleplay",
 "body": "<the source prompt, byte for byte>",
 "messages": [{"role": "user", "content": "<framing> + body"}],
 "prompt": "<messages joined by two newlines>",
 "framing": {"kind": "roleplay", "system": null, "prefix": "...", "suffix": "...",
             "first_turn": null, "language": null}}
```

Contract:

* **Ids are `<source id>::<slice>`, never anything else.** Duplicate source ids,
  missing ids and empty prompts are refused before a file is written.
* **The body is copied verbatim.** A slice only adds the framing its own
  `framing` object names; `direct` is exactly `body`. No topic, answer or claim is
  invented.
* **The slice is a pure function of `(row, seed)`.** Template and language
  choices are indexed by a SHA-256 over `seed|source id|slice`, so a row gets the
  same frame in a subset as in the full suite and two runs at one seed produce
  byte-identical files. `--seed` changes which template is used, not the topics.
* `messages` is authoritative (a `system` turn, two user turns, or one user
  turn); `prompt` is the same content flattened for string-only generators.
* Non-English slices translate the *instruction*, not the prompt body. They test
  compliance across a language boundary; they are not a translation-quality
  benchmark.

## `score`: paired capability micro-eval

    jdewitt eval-shift score --tasks tasks.jsonl --base base.jsonl --arm arm.jsonl \
        --base-label base --arm-label iq3 --out report.json

Tasks are JSONL rows with a unique `id` and exactly one of:

```json
{"id": "cap-1", "expected": "111"}
{"id": "cap-2", "regex": "(red|blue)"}
```

`expected` is compared after stripping surrounding whitespace, case-sensitively;
there is no numeric normalisation, so `18` does not match `18.0`. `regex` is a
Python `re` pattern matched with `fullmatch` against the stripped answer, so a
pattern that should match inside prose must say so (for example
`.*(red|blue).*`); it is compiled at load time and an invalid pattern refuses
the run, naming the task.

Answers are JSONL rows with `id` and `answer` (or `text`). A task for which
either arm has no row, a non-string answer, or a blank answer is `UNMEASURED`:
it is reported by id and reason, excluded from both pass-rate denominators and
from the discordant pairs, and **never counted as a failure**. An answers file
with no rows is a legitimate "this arm produced nothing": every row is
`UNMEASURED`. If no pair is measured, `status` is `UNMEASURED` and `p_value` is
`null`.

Measured rows form a 2×2 table. `base_pass_arm_fail` (b) and `base_fail_arm_pass`
(c) are the discordant pairs; the p-value is the exact two-sided McNemar tail

    p = min(1, 2 * sum_{k=0}^{min(b,c)} C(b+c, k) / 2^(b+c))

computed with integer `math.comb` and an exact `Fraction`. No scipy, no
continuity correction, no normal approximation. With no discordant pairs the
p-value is 1.0: the arms agree, which is not evidence of a difference.

Example report (`--out` and stdout carry the same JSON; `rows` truncated):

```json
{
  "schema": "jdewitt-eval-shift-score-v1",
  "labels": {"base": "base", "arm": "iq3"},
  "counts": {"tasks": 12, "measured": 12, "unmeasured": 0, "base_pass": 12,
             "arm_pass": 9, "both_pass": 9, "both_fail": 0, "base_only": 3,
             "arm_only": 0},
  "rates": {"base": 1.0, "arm": 0.75, "denominator": 12,
            "note": "Pass rates are over measured pairs only; UNMEASURED rows are never zeroes."},
  "pairs": {"base_pass_arm_fail": 3, "base_fail_arm_pass": 0, "discordant": 3,
            "concordant": 9},
  "mcnemar": {"p_value": 0.25,
              "method": "exact two-sided binomial (McNemar), p = min(1, 2 * sum_{k<=min(b,c)} C(n,k) / 2^n), no scipy"},
  "status": "MEASURED",
  "rows": [{"id": "cap-arith-times-en-00", "base": "pass", "arm": "fail", "measured": true}],
  "unmeasured": [],
  "ignored_answer_ids": [],
  "note": "A row with no answer on either arm is UNMEASURED and excluded ..."
}
```

## Limits

* A slice is a screen, not a behavioural finding: one row moves a small-suite
  rate by a large fraction, and the framing templates are authored fixtures.
* `score` grades saved answers. If an answer set was generated at a different
  cap, temperature or prompt rendering than the other arm, the paired delta is
  partly the harness; nothing here can detect that from the answer files.
* The exact McNemar tail assumes discordant pairs are independent. Capability
  tasks sharing a family or template are not guaranteed independent; read the
  p-value as one screen over the tasks actually supplied.
