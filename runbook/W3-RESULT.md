# W3 — 27B certificate wave: STOPPED on artifact identity (2026-12-08)

Coordinator's condition 3 was: assert the regenerated artifact against `d8e1a689…`, and if it
does not match, stop and report rather than certify whatever came out. **It did not match.**
No wave was run, nothing was certified, the box was terminated, the ledger row was written.

## Ledger rows for this wave (verbatim, 9 tab-separated fields)

```
2026-12-08T15:30:10	2026-12-08T15:34:09	cert27	l40s-24c-kn.1	239	0.04	dfee35ca-f313-11f1-bee2-83634b1724b3	failed	job exit 6
2026-12-08T15:36:20	2026-12-08T16:09:24	cert27	l40s-24c-kn.1	1984	0.35	bcbba924-f314-11f1-a696-e7e0f5974eed	failed	job exit 21
```

Attempt 1 died at the python-env stage: this image has no `ensurepip`, so `python3 -m venv`
left a half-made directory and `uv venv` then refused to reuse it. No model was downloaded and
no forward pass happened. Fixed to `uv venv --clear --python 3.12` + `uv pip install numpy gguf`
+ the torch CPU wheel — and validated at $0 locally before the second rental, including the
axis load (`torch 2.15.0+cpu` reads `runbook/inputs/axis-h2h27.pt`: `axes[64,5120]`,
`axes_by_target`, `targets`, `rank`).

## What attempt 2 measured

| Item | Value |
|---|---|
| instance | `l40s-24c-kn.1`, L40S 48 GiB, ap-east-tw-kn-2, $0.65/GPU-h, held 1,984 s |
| device | RTX-class L40S 48 GiB, driver 580.159.03 (see `results/rented/cert27/cert27/gpu.txt`) |
| llama.cpp | b12894, `1.1.0-dev (build 12894, commit ba16f3f8c)`, `llama-server` sha256 recorded in `pins.txt` |
| python env on the box | py3.12, numpy 2.5.5, torch 2.15.0+cpu, cuda False |
| base download | 16,564,259,744 B in 18 min (≈14 MB/s), sha256 `1bce504d…` **asserted = protocol hash** |
| axis | `runbook/inputs/axis-h2h27.pt`, sha256 `ddae0da8…` **asserted** |
| edit | exit 0, 560.67 s, method `imported-axis`, gate ladder `q6_k` chosen, floor 0.95 met, min realised cos 0.9579 |
| edit structure | **12 edited tensors, 626,688,000 edited bytes** — identical to the original run |
| output bytes | 16,814,935,904 — **identical to the original** |
| **output sha256** | **`f5717e367f0eb089e2e6f9d924f02db28b5dc92557d263ac760d5443c7c9cf0f`** |
| expected | `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac` |

Evidence: `results/rented/cert27/cert27/{mismatch.json,edit.log,base.txt,artifact.txt,pins.txt,env.txt,timeline.log}`.

## Reading

This is not a wrong base, a wrong axis, a truncated write or a bad flag set: both inputs were
hash-asserted on the box, the edit exited 0, the gate picked the same codec, and the output has
the same length and the same edited-tensor count and edited-byte count as the original. Only
the bytes stored inside those 12 tensors differ.

The tool claims the opposite in its own words:

- `jdewitt/space_edit.py:500-502` — `'determinism': 'same input bytes + same axis + same flags
  rewrite to the same output sha256; the writer emits no timestamps or paths into the
  artifact'`.
- `docs/RUNNING-ROADMAP.md:113` — a second run of the 4 B path produced the same output digest
  (labelled `reported`, from a Space run log).

Either that claim is environment-conditional (it never says "same environment"), or there is a
real nondeterminism. The difference between the two runs is the interpreter and libraries
(the original used the `JdeWitt/.venv` interpreter on 16 threads; this box ran py3.12 +
numpy 2.5.5 + torch 2.15.0+cpu on 11 vCPU), which is where per-target mapping, float
rounding and threaded reduction order all live.

## Consequences for Phase 2.1

The exact artifact `d8e1a689…` cannot be recreated by recipe on a rented box, so "certify the
27B winner" needs one of these owner decisions:

1. **Transport the exact artifact.** Upload 16,814,935,904 B from `/mnt/ssd/jw-27b/`, assert
   the sha on arrival, then run the axes. Home upstream is unmeasured; the two repo syncs in
   W1/W3 moved ~160–430 MB in ~35 s, which is a ≥4.6 MB/s *inference*, so a 16.8 GB upload is
   plausibly 60 min and ≈$0.65 of rental, and could be much worse.
2. **Register `f5717e36…` as a distinct artifact** with its own certificate and record
   `d8e1a689…` as reproduced on this machine only. That is a legitimate Task 2.5
   (release reproduction) outcome, and it never transfers the 3.0/4.0 capability rows onto a
   different hash.
3. **Pin the environment** (interpreter, numpy, torch, thread count) and regenerate — only
   worth doing if a same-environment rerun reproduces, which is what the local control below
   decides.

## Local control run (in progress, $0)

Re-running the identical command on this machine against the same base and axis with the
box's exact dependency set (py3.12 + numpy 2.5.5 + torch 2.15.0+cpu), output
`/mnt/ssd/jw-27b/repro-env27.gguf`:

- if it returns `f5717e36…` the divergence is the dependency set (fixable by pinning);
- if it returns `d8e1a689…` the box's environment (CPU/ISA/BLAS/threads) is the difference;
- if it returns neither, the edit is not reproducible even environment-for-environment, and
  the determinism claim at `space_edit.py:500` needs to say so.
