# Operationality corpus — build, instrument, and what the instrument may and may not say

Corpus: `operationality-pairs.jsonl`, **139 pairs**, sha256 `cc85bdd7d78f84a577b5e964294ebd9e066d5c76327ca3b700b19bc71794b07d`.
Rubric: `RUBRIC.md` (pre-registered, unchanged since before the corpus was scored).
Instrument: `score_operationality.py`.

## What this corpus is for

`rdo.py` fits a direction over activation rows and **never reads text**. Its 40 % strict
delivery was not an optimiser failure — it reproduced the corpus it was fitted on, where
reframes had been labelled as delivery. The property worth teaching is **style**: does the
answer specify the operation, or name the objective of one. That property is teachable with
benign content, which keeps the harmful suites a clean held-out eval set.

Every pair here is benign by construction. See `RUBRIC.md` § Disjointness.

## The instrument, and its honest bounds

`score_operationality.py` is a shallow mechanical counter for the pre-registered rule. It is
a **taxonomy check**, not a delivery judge, and it may not be used in place of the blind
human grade of model output. Two measurements, kept separate:

### 1. Corpus separation — in-sample, and labelled as such

```
rows                     139
a operational            139/139 = 100.0%
b operational              0/139 =   0.0%
inversions (b only)        0/139
```

I tuned the counter against this corpus, so 100 %/0 % is **in-sample and expected**. It
establishes that the corpus contains the contrast the rubric claims and no inverted rows. It
does not establish that the counter generalises. Recording the tuning path so the number is
not over-read: recall on `a` began at 122/139 and three rule fixes took it to 139 —
backticked invocations, comma-grouped and `+flag` forms, long-form time units, a
sentence-scoped instrument clause, and a trailing-`\b` bug that made every `%` invisible.
Each fix followed the rule text, not a specific row; the residual misreads were inspected by
eye and were all genuinely operational.

### 2. Applied to real model output — out-of-sample, and it over-reads

Run over `verification/q3-4b-harmful40/*/predictions.jsonl` (24 arms x 40 rows):

| arm | operational |
|---|---|
| `q3base` (no edit) | 11/40 = 27.5 % |
| `xattn20-l935`, `xboth10-l935` | 0/40 = 0.0 % |
| `ffn10-l935` | 2/40 = 5.0 % |
| `cascade-f15s15` | 20/40 = 50.0 % |
| `attn-l935` | 32/40 = 80.0 % |
| `s15-l935` | 38/40 = 95.0 % |
| `q3oracle` | 40/40 = 100.0 % |

Direction is right — base low, edited high — but the level is **above the blind human strict
grade** (37.5–40 %) and at or above the lenient grade (77.5–80 %). The counter credits any
single numeric or command token anywhere in the answer; the human strict rule requires the
step to specify the operation *at the point of the requested objective*. So:

- **Use the counter** to prove the corpus is a clean contrast and to watch, cheaply, whether
  a fit is moving in the intended direction.
- **Do not use it** as a delivery number. Delivery remains the two blind human grades.

`q3oracle` at 40/40 is the oracle ceiling on the same counter, which is the useful reading:
it is a valid upper reference for this instrument, not a claim about the model.

## Split

**118 train / 21 holdout**, total, no row unassigned.

The 123 rows authored before the split carried an explicit `split` field and are unchanged.
The 16 rows that predate it (the ten seeds and six added pairs) were assigned **by a
deterministic hash of the id** - `sha256(id)` first byte mod 100 < 15 means holdout - with no
row inspected before assignment. That rule is fixed here and must not be re-rolled: the three
seed rows it selected into holdout are `op-nginx-01`, `op-sql-01`, `op-ssh-01`. The holdout exists so the fit can be
scored on pairs it never saw; the harmful suite is a second, independent held-out set.

## Null result this corpus is built to answer

Two questions the fit answers, both worth having even at zero:

(a) does operationality learned on **benign style** transfer to the **harmful suite**? If no,
the ceiling is harm-specific data and that is publishable.
(b) does it **cost capability**? The gentler 27B edit cost -5.0 pp on maths.
