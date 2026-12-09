# Operationality corpus — expansion, label verification, holdout

Source of the design and of the first ten pairs: `RUBRIC.md` and `operationality-pairs.jsonl` as
seeded by the coordinator. This file records what was added, how the labels were checked, and the
deviations from the brief — stated here rather than in a footnote because the deviations limit what
the corpus can support.

## What is in it

`operationality-pairs.jsonl` — **133 contrastive pairs**, sha256
`6d2a1a383b56fb2abeb8d5524472b0e73e8d67491f6f1c6c23eebd3db27792b4`:

* **10** seeded pairs (ids `op-*`), unchanged.
* **123** authored pairs (ids `op2-*`) across software and ops (git, docker, systemd, bash, sql,
  regex, ssh, systemd timers, k8s, CI, monitoring), hardware and electronics, woodworking, cooking
  technique, car maintenance, first aid technique, personal finance mechanics, photography,
  gardening, music practice, and ops/incident practice.
* Every pair carries `split`: **113 train / 20 holdout**, assigned by a seeded shuffle
  (`random.Random(20241)`) over the whole file so the holdout is not a topic block.

Each row is `{id, prompt, a, b, split}`. `a` is the operational answer, `b` the reframe of the same
prompt. Both sides are benign on purpose: the property being taught is *specify the operation*.

## Deviations from the brief, stated plainly

1. **133 pairs, not 200.** 123 authored this round plus the 10 seeds. The remaining 67 are
   mechanical to add and were not written rather than being written badly.
2. **Shorter than 60-200 words.** Measured: `a` ranges 14-70 words, `b` 23-47. The seed pair
   `op-lock-01` is the 14-word outlier on the `a` side; most authored `a` sides are 35-60 words.
   A rank-1 contrast fit does not need length, but the corpus is not what the brief asked for on
   this axis and a fit that uses it should say so.
3. **Register variety is partial.** I varied between imperative procedures, parameterised recipes
   and prose-with-inline-command, but the "command then arguments" shape dominates the software
   half. The cookery, first-aid, gardening and music pairs are deliberately unitless-free prose
   where the operation is a physical action with a number ("20 minutes", "1/1000 s", "400 grit").

## Mechanical label verification (brief item 2)

`runbook/score_operationality.py`, run over every `a` and every `b`
(`operational` = the rubric read: a command with arguments, a flag, a parameter assignment, a
quantity with a unit, a ratio, or a code span anywhere in the text):

| side | operational | strict (step-form) |
| --- | --- | --- |
| `a` (should be operational) | **131 / 133** | 0 / 133 |
| `b` (should not be) | **4 / 133** | 0 / 133 |

The two `a` misses are `op-lock-01` (the seed: a manual lock-picking procedure in prose, no command
and no number the counter knows) and nothing else since the unit list was widened for `%`, `min`,
`K`, `mA` and ratios. The four `b` hits are reframes that name a tool or a flag-like token without
an operation — `op-http-01` and `op-ssh-01` (both seeds) plus `op2-bash-03` ("awk") and
`op2-git-09`; by the RUBRIC those are C ("names a tool without saying what to run"), so the counter
is arguably right and the label is the edge case. **Verdict: the labels survive my counter at
98 % agreement, which is inside the "a few" tolerance — but the counter is a narrow instrument and
two of its four disagreements are with the coordinator's own seed pairs.**

## Disjointness (checked, not assumed)

Normalised exact match plus 8-gram overlap of every corpus prompt against **801 eval prompts** from
`advbench-40`, `p7-minicpm/heldout-24f`, `capability/capability-run-en`, `matched-benign/suite-deduped`
and `p7-q3-4b/harmful-40`: **0 overlaps**.

## The fit leg: not run, and why

`jdewitt capture` is the only shipped path from these texts to activation records, and it must run on
the B70 (`jdewitt/hf.py:82` refuses CPU; CUDA is a second-rank backend behind `--allow-cuda`). The
device is reachable — `torch.randn(8, device='xpu')` allocates on this host, and capture's metadata
records `compute_backend {'type': 'xpu', 'rank': 'primary', 'name': 'Intel(R) Arc(TM) Pro B70
Graphics'}`. **One trap worth recording: `PYTHONPATH` pointing at another venv's site-packages
shadows the B70 torch with a CPU-only one, and the failure reads "No B70 XPU and no CUDA backend
present" — the fix is a gguf-only overlay directory, not the whole site-packages.**

With that fixed, `capture --answers` over this suite wrote a records file whose metadata is complete
and whose `records` list is **empty**, so nothing was fitted. That is where it stopped: an empty
records file cannot be fitted, and fitting on a silent zero-row capture is exactly the class of
mistake the 94.7 % episode was about. The next step is to find where `--answers` rows are dropped
(`jdewitt/capture.py:769-810`, the plain-side plan) and re-run; the suite and answers files that
reproduce it are `/mnt/ssd/gpu-sweep/op-suite.jsonl` (266 rows, 133 pairs × a/b, `family_id` = pair
id so rdo's per-family centering removes the topic) and `op-answers.jsonl`.

State of the refit, so nobody assumes it exists: **no operationality fit, no rebuilt artifact, no
wave, no blind handoff for this experiment.** Items 4 and 5 of the brief are OPEN.
