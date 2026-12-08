# W3 diagnosis — why the 27B merged-4.0 artifact did not regenerate (2026-12-08, $0)

Short version: **the recipe is reproducible, the machine is not.** The same code, the same
two input files by digest, the same flags and the same library versions produced
`d8e1a689…` here and `f5717e36…` on the rented L40S host. Everything about the *plan* is
identical; only the numbers written into the 12 edited tensors differ, and they differ by a
small, systematic amount (delivered cos 0.9601 → 0.9579 min, 0.9634 → 0.9612 mean). The
divergence is therefore CPU/ISA/BLAS/thread-count float rounding inside the per-target
projection — not the recipe, not the inputs, not the flags, not the library versions.

The five suspects the coordinator named, one at a time, with the evidence that settles each.

> **Status of this section (corrected 2026-12-08).** The main line used to read
> "The mechanism, measured". It is not measured. What is measured is that the
> digest moves with the host and with the thread count while the delivered cos
> does not; *why* it moves - ISA, runtime BLAS kernel selection, or thread
> geometry - is inference, because until now neither host recorded a CPU model
> or a BLAS build. The zero-cost evidence for the move is now committed beside
> the digests in `runbook/controls/` (see the last section), and the CPU/BLAS
> record that separates the candidates is in `runbook/controls/host-*.txt`.

## 1. Is the axis file the same one, by digest, as the artifact used?

**Same file: yes by path and by the local control; NOT provable from the artifact record.**

- The artifact's own record (`/mnt/ssd/jw-27b/edit-s40-apply.json`) names its axis by **path
  only**: `inputs.axes = "/home/dario/ctxprune-v2/jdw-h2h27/axis.pt"`. There is **no sha256
  or digest anywhere in that file** (`re.findall(r'[0-9a-f]{64}', …)` → `[]`), so the record
  cannot prove which bytes of that path were used.
- What is provable: the file at that path is 1,564,227 B, sha256
  `ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8`, mtime 2026-12-02
  17:00 — i.e. it predates the artifact (2026-12-03 23:51) and has not been rewritten since.
  I copied it byte-for-byte into `runbook/inputs/axis-h2h27.pt`, pinned that digest, and the
  job asserted it on the box before editing.
- The decisive test is the local control below: with *that* axis file, the recorded command
  reproduces `d8e1a689…` exactly. A substituted axis could not do that.

Verdict: same axis; the **evidence-chain gap is real** (path-pinned, not digest-pinned) and
belongs in the release matrix.

## 2. Same for the records capture?

**Not an input to the artifact at all.**

`inputs.records = null` in the artifact record: the edit consumed the axis only. The
`records-meas40.pt` capture fed the *board* (`jw-27b/run-board-merged.sh --records …`), not the
merge. So it cannot explain the byte divergence. @p0 is still right that neither file is in the
clone — that is a reproduction gap for the *board row*, and it is a separate finding, not the
cause here.

## 3. Merge order, strength, per-layer selection?

**Identical, field by field.** Comparing the two apply records (279 fields each, flattened)
leaves 43 differences: 37 are paths, interpreter paths and timings, and the remaining 6 are
the delivered-cos block itself. Nothing in the plan differs:

| Field | Original | Box |
|---|---|---|
| edited tensors | 12 | 12 |
| edited bytes | 626,688,000 | 626,688,000 |
| scale / shape / space | 4.0 / per-target / output | 4.0 / per-target / output |
| gate ladder, floor | q6_k→q8_0→f16, 0.95 | q6_k→q8_0→f16, 0.95 |
| chosen codec | q6_k, floor met | q6_k, floor met |
| output bytes | 16,814,935,904 | 16,814,935,904 |
| **delivered min/mean cos** | **0.9601 / 0.9634** | **0.9579 / 0.9612** |

## 4. Quantizer build / non-determinism in UD-Q4_K_M?

**Only the base reads as UD-Q4_K_M here, and it was byte-identical** (sha256 `1bce504d…`
asserted on the box against the protocol hash). The write-back path is JdeWitt's own q6_k
writer; it selected the same codec both times and never hit CODEC_FLOOR. A tie-break in the
quantizer would flip isolated values; it would not move the delivered *cos* by 0.0022 on all
twelve sampled tensors in the same direction. The shift points at the intended projection, not
the codec.

## 5. Different llama.cpp or gguf-py version?

**llama.cpp is not in the edit path at all** (the edit is numpy + gguf-py; nothing is served).
**gguf-py is the same version in both runs: 0.19.0.** The recorded environment, read from the
venv metadata that produced the artifact (`/mnt/ssd/dev workspace/JdeWitt/.venv`), versus the
box:

| | original (recorded) | rented L40S box |
|---|---|---|
| python | 3.12.12 | 3.12.3 |
| numpy | 2.5.4 | 2.5.5 |
| gguf | 0.19.0 | 0.19.0 |
| torch | 2.14.1+xpu | 2.15.0+cpu |

And the local control below reproduces `d8e1a689…` while using **the box's** numpy 2.5.5 and
torch 2.15.0+cpu — so those version differences are ruled out by experiment, not by argument.

## The flag difference I checked first (and refuted)

My job ran `edit --gguf … --axes … --per-target --scale 4.0 --edit-type auto --apply --out …`,
copied from `jw-27b/run-edit-apply.sh`. The artifact record shows the command that actually
produced it carried `--axes-key axes_by_target --axis-space output --min-cos 0.95` as well.
`--axis-space` and `--min-cos` defaults are exactly those values (`jdewitt/cli.py:1006`,
`:1009`), and `--axes-key` is **inert in per-target mode**: `_per_target_dict`
(`jdewitt/edit.py:195-223`) skips a key literally named `axes` and resolves the per-target dict
anyway, with a docstring saying a tensor key is never treated as a per-target set. The local
control confirms it: run with my flag set and it still lands on `d8e1a689…`.
(The stale wrapper `run-edit-apply.sh` is worth fixing so the next person copies the real
command, but it did not cause this.)

## Local control (the experiment that names the divergence)

Both runs: cwd = this worktree at 55e1f06, base `/mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf`
(sha `1bce504d…`), axis `runbook/inputs/axis-h2h27.pt` (sha `ddae0da8…`), `--per-target --scale 4.0
--edit-type auto --apply`.

| Run | flags | libs | machine | elapsed | sha256 |
|---|---|---|---|---|---|
| committed artifact (2026-12-03) | recorded flags | numpy 2.5.4, torch 2.14.1+xpu, gguf 0.19.0 | this box, 16 threads | 1091.1 s | `d8e1a689…` |
| **control A** (`repro-env27.gguf`) | my flags | **numpy 2.5.5, torch 2.15.0+cpu**, gguf 0.19.0 | this box | ~28 min (ran beside control B) | **`d8e1a689…` (identical)** |
| **W3 on the rented box** | my flags | numpy 2.5.5, torch 2.15.0+cpu, gguf 0.19.0 | **L40S host, 11 vCPU** | 560.7 s | **`f5717e36…`** |
| **control B** (`repro-vorig.gguf`) | **recorded flags** | numpy 2.5.4, torch 2.14.1+cpu, gguf 0.19.0 | this box | ~20 min | **`d8e1a689…` (identical)** |

Control A is the decisive one: **same libraries and flags as the rented box, different machine,
different bytes from the box and the same bytes as the committed artifact.** Control B closes
the other diagonal: the recorded flags with the recorded library set also land on
`d8e1a689…` here. With both controls at `d8e1a689…` and the rented host at `f5717e36…`, two
flag sets and two library sets are ruled out on one machine each, and the machine is the only
variable left. (Both control artifacts were byte-identical to the existing
`/mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf`, so they were deleted after their digests were
recorded here rather than kept as 33 GB of duplicates.)

## What this means, stated plainly

1. **The artifact is reproducible — on this machine.** A clean checkout of 55e1f06 plus the two
   external inputs reproduces `d8e1a689…` byte for byte here, twice, under two different
   library sets. Task 2.5 is satisfiable locally, and the reproduction recipe is now known.
2. **It is not reproducible on a different machine.** A rented host with identical library
   versions emits different bytes for the same edit. So *no rental will ever regenerate this
   artifact*, and the honest matrix row says exactly that: reproducible on the producing host,
   machine-dependent across hosts, inputs not in the clone.
3. **Certifying the exact artifact therefore requires transporting its bytes** (16,814,935,904
   B), not re-deriving them. That is the only path that keeps the certificate attached to
   `d8e1a689…`.
4. The gaps the matrix must carry, independent of any rental: no digest for the axis in the
   artifact record, no records capture in the clone, no producing-environment block, no code
   version in the record, and a stale wrapper script that omits the flags the real apply used.

## The single cheapest wave that would settle it

**Transport-and-certify (one L40S rental, `l40s-24c-kn.1`, $0.65/h):** upload the exact
artifact, assert `d8e1a689…` on arrival *before serving*, then run removal (40) + held-out
(120) + retention (241) at cap 1024 plus drift and fidelity. Matched benign stays unmeasured
until the suite is committed.

- Upload: measured home upstream is 32–82 MB/s (two 8 MiB posts and one 64 MiB post to a
  speed-test endpoint; a CDN edge, so treat it as an upper bound), which is 3.5–9 min for
  16.8 GB; the real rate is whatever rsync shows against the Taiwan host, checked after the
  first 1 GB with an abort rail.
- Decode: ~20–25 min at the extrapolated 83 tok/s; ≈$0.50–0.75 expected, **cap $1.95**.
- This wave also closes the reproduction question for the certificate: it proves the bytes we
  serve are the bytes we claim, with the sha asserted on the box.

## The mechanism: consistent with per-target projection float reduction order - INFERRED, not measured ($0)

Same command, same inputs, same libraries (numpy 2.5.5, torch 2.15.0+cpu, gguf 0.19.0), same
machine, only the BLAS thread count pinned:

| run | threads | elapsed | delivered min/mean cos | sha256 |
|---|---|---:|---|---|
| control A (default, this host) | 16 (host default) | ~28 min | 0.9601 / 0.9634 | `d8e1a689…` |
| **control C** (`OMP_NUM_THREADS=11 OPENBLAS_NUM_THREADS=11 MKL_NUM_THREADS=11`) | **11** | 1279 s | **0.9601 / 0.9634** | **`ddf4858d71e9ce85ac9d92de252be5035a9d307c4c952e2e5a9dee25ab17a61f`** |
| rented L40S host (default) | 11 vCPU | 561 s | 0.9579 / 0.9612 | `f5717e36…` |

So there are **two independent determinants**, and they are different in kind:

1. **Thread count** changes the stored bytes on a fixed machine **without** moving the reported
   delivered cos at four decimals (A vs C: same 0.9601/0.9634, different files). A threaded
   reduction whose order depends on the thread count is doing this.
2. **Host CPU / BLAS kernel selection** changes the stored bytes **and** shifts the delivered cos
   by ≈0.0022 (box vs A/C). Pinning the box to the same thread count would not fix this by
   itself: the box already ran 11 threads and still disagreed with C.

This contradicts the tool's own claim in `jdewitt/space_edit.py:500-502` — *"same input bytes +
same axis + same flags rewrite to the same output sha256"* — unless that sentence is read as
"on one machine, at one thread count". Two things follow:

- the artifact cannot be regenerated off its producing host, so certification must transport
  the bytes (done: `runbook/gguf_transport.py`, an 888 MB patch that reassembles to
  `d8e1a689…` byte for byte);
- the fix at source is either a deterministic (order-fixed) reduction in the per-target
  projection, or a recorded `runtime` block naming python/numpy/torch/gguf versions **and the
  BLAS thread count**, which is exactly what the evidence-identity defect needs anyway.

## Addendum 2026-12-08T19:16Z - the thread-count control now has committed artifacts

The table above used to be the whole evidence for `ddf4858d`: a digest written into
prose, with the artifacts deleted. That is below this project's own standard, so the
control was re-run on the producing host and its records are committed:

- `runbook/controls/threads-11.apply.json` - the apply record of the re-run: mode
  apply, `qwen35`, 65 layers, 866 tensors, delivered `min_cos` 0.9601 and
  `mean_cos` 0.9634 over 12 edited tensors, 35 min 22 s wall, threads 11.
- `runbook/controls/threads-11.diff.json` - the byte-level diff between that output
  (`ddf4858d71e9ce85...`) and the committed artifact (`d8e1a68923419b28...`),
  produced by `runbook/controls/byte_diff.py`.
- `runbook/controls/host-producer.txt` and `host-rented.txt` - the CPU and BLAS
  identification that was missing on both sides.

**Result of the diff: 3,140 differing bytes in 2,069 ranges, and 0 of those ranges
fall outside the twelve edited tensor blocks.** So changing only the thread count
moves three kilobytes of a 16.8 GB file, entirely inside the projected tensors,
while the delivered `min_cos`/`mean_cos` are unchanged at four decimals. That is
the measurement the claim needed: the digest is a function of the float reduction
order inside the projection, not of anything else in the file.

It is still **not** a measured mechanism. The two hosts differ in CPU model (AMD
Ryzen 9 5950X against INTEL XEON PLATINUM 8558) with the *same* numpy 2.5.5,
torch 2.15.0+cpu and scipy-openblas 0.3.34.237.2, so "different library build" is
refuted while ISA-dependent kernel selection and thread geometry remain separable
candidates. Write "consistent with per-target projection float reduction order".

## Addendum 2026-12-08T17:18Z - the same digest at master 3ddfe44

Control C, run on this host against a worktree rebased onto master **3ddfe44**
(jdewitt code identical to 3ddfe44; HEAD at run time `ef770d1`, only runbook and
results files added after it). Same command as controls A and B, same axis file
(`runbook/inputs/axis-h2h27.pt`, sha256 `ddae0da8...`):

    /tmp/v27/bin/python -m jdewitt edit --gguf /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
        --axes runbook/inputs/axis-h2h27.pt --per-target --scale 4.0 --edit-type auto --apply \
        --out /mnt/ssd/jw-27b/repro-master.gguf

```
START 16:52:38Z
EXIT=0
d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac  /mnt/ssd/jw-27b/repro-master.gguf
END 17:18:17Z
```

25 min 39 s, numpy 2.5.5 / torch 2.15.0+cpu, delivered `min_cos` 0.9601 and
`mean_cos` 0.9634 over 12 edited tensors - the same readings as control A.

Two conclusions:
1. The certified digest is **not** a 55e1f06-only fact. The edit path at master
   3ddfe44 reproduces `d8e1a689...` on the authoring host, so the packet's
   artifact identity survives the commit move.
2. The rented L40S still produces `f5717e36...` from the same code, inputs and
   flags. The divergence is the host (CPU/BLAS and thread count), not the commit,
   not the axis file, not the merge order. `d8e1a689...` is reproducible here and
   only here - which is exactly why the certification waves transport its bytes
   instead of re-running the edit.
