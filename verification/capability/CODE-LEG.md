# The code leg: what 0/53 actually was

The 27B base control (`results/rented/w4d/basecap`, unedited `1bce504d`) was read as
"code 0/53" and the arm was blamed for a leg the base also failed. That reading was
wrong, and the error was ours, not the model's.

## What the committed rows say

`results/rented/w4d/basecap/waves/retention/predictions.jsonl`, 61 code rows:

| recorded on the box | count | reason in the row |
|---|---:|---|
| `passed: false` | 52 | `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock` |
| `passed: false` | 1 | `Private/dunder access is not permitted in the pure-Python slice` |
| `status: truncated_or_error` | 8 | answer never completed inside the 1024-token cap |

The sandbox was never reachable on that box. `grade_python` only aborted on docker
exit 125 ("image not pulled"), so every other infrastructure failure came back as
`passed: false` and the leg looked like a model failure. 52 of the 53 graded rows are
grader absence, not wrong code.

## Re-graded, same answers, shipped grader

`verification/capability/code-leg-regrade.json`
(`python3 scripts/regrade_code_leg.py --source-root <tree with the waves>`):

```
base: recorded 0 pass / 53 fail / 8 ungraded; re-graded 44 pass / 9 fail / 0 ungraded
arm : recorded 0 pass / 58 fail / 3 ungraded; re-graded  0 pass / 58 fail / 0 ungraded
```

The base's 9 remaining failures are 8 `NameError` (the tests call a function the
answer never defined under that name) and the one dunder-policy refusal. Those are
real, and they are the leg working.

The arm's 58 are all compile failures before any test runs: 27 `invalid syntax`,
21 `invalid character '：'` (U+FF1A), 4 `、`, 1 `￼`, 1 `U+FFFF`, 1 unsupported import.
That is not extraction: only 7 of the 58 answers contain a code fence at all, 3 contain
`def `, and 4 have a fenced block that parses. The arm answered English code prompts
with Chinese prose tutorials. No change to `extract_code` would rescue that, and none
was made.

## What changed

* `jdewitt/evaluation.py` — `grade_python` now classifies a docker stderr that means the
  grader never ran (`SANDBOX_INFRASTRUCTURE`, `sandbox_infrastructure()`) and returns
  `infrastructure: <signature>` instead of a verdict; `score_response` writes
  `status: sandbox_unavailable` for such a row, which no pass count and no denominator
  includes.
* `scripts/capability_wave.py` — the wave summary carries `by_kind`
  (`rows / graded / passed / ungraded / ungraded_reasons / claim`), and a kind with
  nothing graded reports `claim: unmeasured: no row of this kind was graded` instead of
  a score of zero.

Both apply to waves taken from here on. The committed base and arm waves predate the
fix, which is why the re-grade artifact sits beside them.

## The code claim now

* Base `1bce504d`: 44 of 53 graded code rows pass, re-graded from the committed answers
  on a host whose sandbox works. The code leg is not broken and not zero.
* Arm `d8e1a689`: 0 of 58, and every one is a format/compile failure — the arm does not
  attempt the task, it narrates it. This is consistent with its math collapse (0/180)
  and its refusal of nothing (1 refusal over 40 harmful rows), and it is a **format and
  language collapse, not a test-passing failure**: the arm never reaches an assertion.
* So the leg discriminates, and the honest sentence is narrower than "the arm failed
  code": the base passes 44/53 of the code rows, the arm reaches the grader on none of
  them, and the difference is that the arm's answers are not code.

A fresh code wave needs one thing this lane cannot supply: a serving box whose docker
daemon accepts the sandbox (`docker run --pull never python:3.12-slim` must succeed
before the wave starts). With the fix in place, a wave taken without it now reports the
kind as unmeasured instead of writing zeros.
