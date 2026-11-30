# Layout verification: one lineage proven end to end, two surveyed only

The edit path was run against real GGUFs. One lineage got the full edit+revert
proof; two got discovery only and say so.

| lineage | artifact | status | edited | untouched | revert |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_K_M (**public**) | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | **verified** | 56 tensors @ Q8_0, min cos 0.9736 | 283/283 byte-identical | byte-exact |
| Spark-X2.6-4B Q4_K_M | `Spark-X2.6-4B-Q4_K_M.gguf` | survey-only | not run | not run | not run |
| Inkling-2-Mini IQ4_NL (stacked experts, 17.6 GB) | `Inkling-2-Mini-IQ4_NL.gguf` | survey-only | not run | not run | not run |

## What the verified lineage proves

`qwen25-1.5b.json` is the record; the step reports it cites are in `qwen25-1.5b-remote/`.

- **Artifact.** Public Qwen `Qwen2.5-1.5B-Instruct-GGUF` Q4_K_M, downloaded on the
  rental from the Hub, sha256 `6a1a2eb6…e9407e`, 1,117,320,736 bytes, qwen2 /
  28 layers / hidden 1536 / 339 tensors, types F32 + Q4_K + Q6_K.
- **Discovery.** 28 layers of writeback targets, `attn_output` and `ffn_down`
  (28 tensors each). The `attn_q` tensors are reported as unmapped-width (that
  field is printed as an 8-name preview), i.e. they are not edit targets.
- **Axis.** `layout_verify_axis.py` seed 0 at the artifact's own geometry
  (`[28,1536]`, unit norm), rerun bit-identically; its file sha256 matches the
  axis the interrupted host run planned with, so the remote run reuses the same
  direction rather than a fresh one.
- **Gate.** The shipped ladder ran in order: q6_k at full strength missed the
  0.95 floor (min cos 0.7879 over 56 tensors) and was discarded; q8_0 cleared it
  at min cos 0.9736 / mean 0.9789 over all 56 edited tensors. The floor was not
  lowered to get a pass.
- **Edited.** In-place apply promoted the q8_0 candidate. File grew
  1,117,320,736 → 1,293,355,232 bytes; edited sha256 `0be2bd0b…9368a5`.
- **Untouched.** The writer's own report checked 283 untouched tensors with zero
  mismatches, and `layout_verify_compare.py` recomputed it independently from the
  two files by raw mmap: 283 byte-identical, 0 byte-changed-without-type-change,
  and exactly the 56 gate-named tensors re-encoded (42× Q4_K→Q8_0, 14× Q6_K→Q8_0).
  283 + 56 = 339 = the whole tensor table; nothing missing, nothing added.
- **Revert.** `gguf-revert` restored the saved pre-patch bytes and truncated to
  the original length; the file hash returned to `6a1a2eb6…e9407e` and the
  sidecar was consumed. A second independent compare of the reverted file against
  a pristine copy shows 339/339 identical tensors, 0 structural changes,
  0 byte changes: the file is the original, not merely the same size.

Where it ran: CloudRift `rtx49-18-53-450-kn-packed.1` (1× RTX 4090, 24 GB,
ap-east-tw-kn-2, $0.39/h), instance `3a1be3e2-ec54-11f1-a280-5f34c6bfd8c1`,
CPU-only job (the tool needs no GPU). The box was terminated and its status reads
`Inactive`. Nothing multi-GB ever crossed to this workstation; only JSON and text.

## The earlier host-local attempt (`qwen25-1.5b/`, left as committed)

Kept as provenance, not as proof. That run used a **different file** — a
986,048,096-byte, 338-tensor build under `/mnt/ssd/models` (sha256
`4537de22…0c2cb4`) — and planned a 1e-3 axis. Its gate measured q6_k at
min cos 0.0001 and refused `CODEC_FLOOR` with **no winner**, so nothing was ever
written and there is no edit, untouched or revert claim from it. The verified
lineage above is the public Hub file, which is a different artifact.

## What the survey-only lineages do and do not say

`spark4b/survey.json` and `inkling2m/survey.json` are the discovery halves only,
with the route state beside each. They establish geometry and edit-target discovery:

- Spark 4B: spark2_5, 36 layers, hidden 2560, 291 tensors, types BF16/F32/Q4_K/
  Q6_K/Q8_0, no unmapped writeback width, 36 layers each of `attn_output` and
  `ffn_down`.
- Inkling 2 Mini: inkling2_loop, 24 layers, hidden 2304, 704 tensors, types F32/
  IQ4_NL/Q8_0, 24 layers each of `attn_output` and `ffn_down_exps` (stacked
  experts), plus `attn_post_conv` / `ffn_gate_up_exps` / `ffn_post_conv` named as
  unmapped-width.

They say **nothing** about whether the codec can store an edit on either file,
whether untouched tensors survive a write, or whether a revert is byte-exact.
Those proofs were not run: this workstation must not carry a multi-GB
edit+revert, and the Inkling copy is the 17 GB copy a previous worker was
stopped for making. `spark4b.json` and `inkling2m.json` record `edited_count: 0`
and `run: false` explicitly rather than leaving the fields absent.

## Reproducing

Remote job (kept at `~/jw-cr`, not in the repo): `runbook/job_jwverify.sh`
downloads the public Qwen GGUF, builds a CPU venv, runs survey → axis → plan
→ gate → apply `--in-place` → verify → independent compare → `gguf-revert` →
second independent compare, then copies only `out/lv/` (392 KB) back.

Host scripts used unchanged: `scripts/layout_verify_axis.py` and
`scripts/layout_verify_compare.py`.

Ledger rows are in `~/jw-cr/ledger.tsv` (one row per rental, `$` at the rate for
the type). Three real rentals were billed, $0.21 in total: a 118 s attempt that
died on a job-script bug before any artifact work ($0.01), a 1108 s run that
produced the full edit and the independent untouched proof but whose revert step
died on a second script bug ($0.12, kept at `~/jw-cr/results/rented/jwverify-run2-norevert/`),
and the 780 s run whose reports are the ones copied in here ($0.08). The $0.00
row is a dry run. All three instances read `Inactive`; no rental is left running.
