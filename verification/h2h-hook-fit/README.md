# The 4-bit 27B fit, hook path: measured on a 32 GB card

The first attempt OOMed a 32 GB RTX 5090 at the first forward after the weights
loaded: `--load-4bit` densified every writeback target and built a full override
per target each step, so a 27B fit needed roughly the targets twice plus the
packed model. `--hook-fit` applies the same operator as a projection of each
module's own output (`W' x = (I - A A^T) W x`), so the checkpoint stays packed
and the only fit state is `A`.

Measured 2026-11-30 on an RTX 5090 (32,607 MiB), source `github master
073933a1`, torch 2.11.0+cu128, transformers 5.24.1, bitsandbytes 0.50.2,
Qwen/Qwen3.8-27B at revision `37561816…` from the host cache:

| quantity | value |
|---|---|
| fit wall time (load + 30 steps) | 125 s |
| VRAM peak | 22,683 MiB of 32,607 MiB |
| `weight_view.dense_targets` | **0** (the packed checkpoint stayed packed) |
| `dense_target_bytes` | 0 |
| axis sha256 | `2dba1bc304aaff481d98319a8cb050a228229a11700493e260063dace5f342ec` |
| fingerprint sha256 | `388b300eaef39e77d5b7d493c7f033eecca0e4124af0f81e9cba40fb6985213a` |
| targets / rank | 34 / 1 |
| steps / beta / init | 30 / 0.5 / random |

Old path on the same model and card: `CUDA out of memory` at the first forward,
453 s in, 29.85 GiB already allocated by PyTorch.

## What this does and does not prove

It proves the fit runs and the operator is applied without densifying the
checkpoint. It does **not** prove the resulting axis clears anything: the
apply-and-screen leg (base vs ours vs the public huihui abliterated build on the
60-row set) was still running when the driver hit its call budget. The refusal
table lands in `docs/COMPETITIVE-STATUS.md` only when it exists.

Raw evidence: `results/rented/h2h3-attempt1/h2h/` (`fit.log`, `fit.json`,
`axis.sha256`, `vram_peak.txt`, `vram_samples.txt`, `env.txt`, `repo.txt`).
