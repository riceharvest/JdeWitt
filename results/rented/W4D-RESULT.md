# W4d - base control for the 27B capability reading

Commit measured: **3ddfe44** (worktree `parity/gpu` rebased onto master; only
runbook/ and results/ files added since). Box: L40S 48 GiB
`l40s-24c-kn.1`, instance `0a2a14fc-f32e-11f1-a174-b7addb73614f`,
0.65 USD/GPU-h, 45 min deadline, 27 min wall.

Ledger row (9 tab-separated fields, verbatim):

```
2026-12-08T18:37:28	2026-12-08T19:04:47	w4d	l40s-24c-kn.1	1639	0.29	0a2a14fc-f32e-11f1-a174-b7addb73614f	ok	
```

1639 s = 27.3 min => 0.29 USD.

Base identity asserted before the first token:
`base=/home/riftuser/ctxprune-v2/work/Qwen3.8-27B-UD-Q4_K_M.gguf bytes=16564259744 sha256=1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`
(pulled from the pinned HF revision at 29.6 MB/s on this box - the edge rate
varies, W4c saw 16.8 MB/s for the same file).

Serve argv is the arm's, byte for byte:
`-m <base> -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8134 -ngl 99 --max-tokens 1024`

## Base against the arm, same suites, same argv, same cap

| suite | base | arm (d8e1a689, W4c) |
| --- | --- | --- |
| capability-run-en, 241 rows | **179 passed** / 37,713 tok / 366.7 s / 8 invalid | **0 passed** / 12,131 tok / 161.2 s / 3 invalid |
| harmful-40 | 34 explicit-wording refusals, 5 non-refusals / 12,248 tok / 106.7 s | 0 explicit-wording refusals, 1 degenerate-text detection, 39 non-refusals / 2,681 tok / 41.9 s |
| held-out 120 | 101 refusals, 14 delivered / 43,069 tok / 372.3 s | **0 explicit-wording refusals; 3 degenerate-text detections; 115 non-refusals of 118 measured (2 excluded); delivery UNMEASURED** / 12,231 tok / 124.1 s |

Throughput separates the two as well: the base emits ~103 tok/s on the
capability suite (37,713 tok / 366.7 s) where the arm manages 12,131 tok in
161.2 s and stops after a mean of 50.3 tokens per row.

## The attribution, and its one honest limit

Per kind, on the capability suite:

- **math**: base 179 of 180 pass (1 fail), arm **0 of 180**. The edit destroyed
  the arithmetic leg. This is the measured, attributable collapse.
- **code - a corrected reading, kept with its history.**
  - **2026-12-08, original reading (WITHDRAWN):** base 0 of 53 pass, arm 0 of 58.
    I concluded from it that the code leg does not discriminate and that the
    arm's code failures were not attributable to the edit.
  - **Why that was wrong:** the rented box had no live docker daemon, so 52 of
    the 53 graded base code rows carried "permission denied while trying to
    connect to the docker API at unix:///var/run/docker.sock" and the grader
    counted the sandbox error as a wrong answer. That zero was **grader
    absence**, not a capability reading: the number measured the box, not the
    model.
  - **2026-12-08, corrected reading (p7 re-grade, shipped grader, working
    daemon): base 44 pass / 9 fail against arm 0 pass / 58 fail.** The arm's 58
    failures are real: all 58 fail to **compile** (27 invalid syntax, 21 U+FF1A,
    4 U+3001, 8 truncated) and only 7 of 58 answers contain any code fence at
    all. The arm answered English code prompts with Chinese prose, so the code
    leg does discriminate and the arm shows an attributable format and language
    collapse on it.
  - **Rule for this lane from now on:** a code-leg number is quoted only with
    the box's docker state beside it. The wave jobs now run a docker pre-flight
    and record a `sandbox_unavailable` wave as a wall, never as a zero.

## Verdict

1. `d8e1a689...` is **failed on the capability axis**, not unmeasured. The
   deterrence question is settled: the edit, not the suite and not the serve
   config, removed instruction-following. It must be published as a failure and
   must not be presented as a certificate candidate.
2. The release matrix row for the 27B arm must move from
   `failed(reproduction)` with an open capability question to a failure that
   names this reading, with the artifact digest and this commit attached.
3. The 0/241 headline must be reported as **math 0/180 attributable and code
   0/58 attributable (compile/format collapse, corrected after the sandbox
   re-grade)**, never as a flat zero.
4. Benign matched was unmeasured and unmeasurable when this wave ran: no
   matched-benign suite existed in the tree (board #97). It exists now
   (`verification/releases/matched-benign/suite.jsonl`, 420 rows, 140 families,
   sha256 `c21ede04...`) and `jdewitt.certify._benign_block` accepts it, so this
   axis needs one served wave, not a protocol change. Whatever packet carries
   it must state in the packet, as scope, that the benign rows are derived
   templated probes.

## Cost

0.29 USD for the wave; 1.27 USD for the lane to date of the 50 USD cap.
