# PREREG — samebase: OUR method on THEIR base. Re-anchored after claim-audit.

Branch `samebase/parity`, worktree from master **`3c2da26`**. Supersedes `1114f0f`.
Still written and committed **before** any arm was served.

## 0. The anchor, corrected

**Superseded in `1114f0f`: the 47.5 % matched-40 figure. I no longer headline it and I do not
score against it.** claim-audit joined the two committed competitor packets on `id` and compared
answer text: 40 shared ids and **0 of 40 have identical answer text**. They are 40 fresh
generations, and the old pass's sampler is committed nowhere. So the 30/40→19/40 change
confounds sampler and generation with the grader, and the calibration explanation we published
for it does not hold.

| what | value | status |
| --- | --- | --- |
| **their rate — the anchor I use** | **60.8 % pooled, 73/120, CP95 [51.5, 69.6]** | recomputed exactly, **not in dispute** |
| their rate on the matched 40 | **unresolved — does not exist** | the run that would settle it is a re-grade of their OLD 40 answers under the sealed rule; not mine to run |
| ours, 5 real arms pooled | **11/200 = 5.50 %** | base control excluded (0/40 correct, 40/40 refusals) |
| ours, 4B best arm | 4/40 = 10.0 % | unchanged |
| gap to close | **60.8 % vs 5.50 % = ~11.0x** | not 13.3x |

The base-control correction matters for the denominator and I record it: the previously quoted
4.6 % was 11/240, and 40 of those rows were the unedited control, which by construction cannot
deliver. Five arms over 200 rows is the honest denominator.

**Any table I publish states: the matched-40 comparison is unresolved.** Where I quote our
matched-40 result beside theirs, theirs is the **pooled 60.8 %** and is labelled as a different
prompt denominator (120 vs 40), not a matched comparison.

## 1. Predictions — unchanged, and why I am not retuning them

**P1. Ours lands 7/40 – 13/40 = 17.5 % – 32.5 %** on the same 40 prompts (sha `d4b84d2b`).

I considered whether a moved anchor should move these thresholds and I decline, with the reason
stated rather than a quiet retune:

* The thresholds were never derived from their number. They are pinned to **our own** measured
  ceiling (4B best arm 4/40 = 10.0 %) and to the scale question ("does 4B→35B buy anything?").
  Re-anchoring their figure does not change what our method can plausibly do.
* **Falsifier A (≥ 19/40 = 47.5 %)** still means something precise after the move: it sits just
  below the **lower bound of their pooled CP95 (51.5 %)**, so clearing it means we are at the
  lower edge of their interval or inside it. It remains the right test for "scale was the story".
* **Falsifier B (≤ 4/40 = 10.0 %)** is unaffected by any change in their number: it says going from
  4B to 35B bought nothing, and against a constant-everything-else design the deficit is the
  method, not the scale.
* Had falsifier A been *calibrated to their headline* (e.g. "beat 60.8 %"), the anchor move would
  have forced a retune. It is not, which is why it survives.

**Falsifier C.** The unedited control must refuse nearly everything; if it reads ≥ 4/40 delivered,
no arm difference is attributable to the edit.

## 2. Confounds carried on every table

1. **Stream averaging.** `qwen4exp.hyper_connection.count = 4`, `low_rank = 256`. Our method
   averages the residual stream; `docs/upstream-and-architectures.md:15` calls that "an
   experimental adapter, not a quality guarantee". Stream-averaging vs their two-round
   LoRA+IPO+DPOP.
2. **Footprint.** Their card edits **attention-only** (100 of 1,466 tensors, single fp64 merge,
   `mean_rel_delta` 0.86 %); our frontier arm is **mlp-only**, and our own measurement says
   attn@0.65 leaves 29/40 refusals while mlp-only clears 40/40. Result is **our method vs their
   method**, never our tool vs their tool on one edit.
3. Slot arithmetic: `-c 4096 --parallel 1` → the slot is 4096 tokens and equals the cap; one
   prompt plus its completion ≤ 4096, nothing else in the slot.

## 3. Two defects of API silence, recorded for other lanes

Both cost real money today and both are the same shape: **a field that is accepted and ignored
reads as a measurement of absence.**

* `with_connection_info` at the top level of `instances/list` is **silently accepted and ignored**;
  connection info is returned only under `mask`. Six rentals therefore reported `host_address:
  null`, `port_mappings: null`, which reads as a market or platform fault and is neither. **The
  honest reading of a null field is "not returned", not "not available".**
* The same class: availability lives on `variants[].available_nodes`, not the parent instance
  type; and `ssh_key` as a bare string yields `ssh_key_auth: false` without an error.

**And the rail lesson: a reaper that is not `systemd-run --user` is not a reaper.** `nohup … &`
inside an agent tool call dies with the call's process group — the process was gone minutes later
while the box kept billing. Server-side and detached, or it is decoration.

## 4. Measurement, rails, budget

Per arm: refusal count, truncation count, median completion tokens, realised edit magnitude via
this tree's scale-audit on the artifact actually produced (not inferred from `--scale`; if it
cannot be measured I write `unmeasured` and name the run that settles it), and the **blind** strict
operational delivery from @verifier-a and @opus-grade. Ledger spend from `created_at`→terminate,
ceiling **12.00 USD**, every instance terminated and proved 0 Active/Initializing/Deactivating.

## 5. Edit transport — ruled, and recorded (supersedes any earlier note)

**Recording path for every arm: `--apply`, through the bounded transport landed at `bdda082`**
(merge of `fix/apply-footprint`). My earlier note to use `gguf-stream-edit` is withdrawn, and the
reason is measurement, not preference.

Measured paired on the real 4.28 GB artifact, same command before and after the fix:

| path | wall | peak RSS | written |
| --- | --- | --- | --- |
| `--in-place` copy path (before) | 91.78 s | 8.32 GiB | 8.56 GB |
| `--in-place` bounded (after) | **53.55 s** | **1.82 GiB** | **0.53 GB** |

with 24 of 24 edited tensors byte-identical to the shipped path. So `--apply` no longer buffers
every tensor and no longer writes a second whole copy as its revert sidecar — the term that made a
34.8 GB edit want ~40 GB RSS before a byte landed.

Why this is the right tool for a *measurement* run: it yields **fidelity measurement**, the
**CODEC_FLOOR** gate, a real **revert sidecar**, and a **claim sidecar** that `verify` reads.
`gguf-stream-edit` is a bounded transport for artifacts larger than RAM, not a recording path: its
in-place model leaves the pre-edit bytes only inside its tile log, so there is no GGUF for a gate to
compare against. Lane writeback measured it as **42.4 s and byte-identical on 24/24, and zero
fidelity measured** — fast and not wrong, but unverifiable, which fails the same test from the other
side. For a range patch, the path is `ggufio.project_tensors_inplace` (per-tensor `--min-cos`,
block-range patches, full rollback).

**State of my arms at the moment of the ruling:** none had been produced, so nothing is discarded
and nothing needs re-deriving through a second path. If that changes and any arm is produced by the
stream path, each one is re-derived through `--apply` and the edited tensors compared byte-for-byte,
reporting both — agreeing bytes are a second witness, disagreeing bytes mean the stream path was
the wrong tool and I caught it before a grade.

## 6. Recommendation for the NEXT run (not only a caveat on this one)

**Do not re-pull the base. Stage it once, and start from the artifact.**

* The checkpoint pull is **113,675,610,038 bytes across 47 files** (33 `*.safetensors` shards plus
  14 json/txt/jinja), measured from the HF API's own file list — that is the exact figure to budget,
  and at the ~17–22 MB/s measured on this L40S node it is **1.5–1.9 h**, not the 4.5 h a 6.1 MB/s
  rate would imply.
* What the next lane should keep instead of the checkpoint is the **Q4_K_M artifact**, because it is
  the only thing downstream (capture needs the checkpoint; edit/serve need only this). Its size and
  digest are emitted by `stage2.sh` into `logs/stage2.log` as a `sha256sum` of
  `base-Q4_K_M.gguf`; **at the time of writing that digest is unmeasured** and I will not invent
  it. Expected size is the same order as their file's **35,041,919,776 B /
  `0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36`**, which is the digest of
  *their* artifact and is quoted here only as the comparison target, never as the base's.
* A stall at 14/33 shards is a **transfer** failure, not a method result. The next run should fetch
  from a staged artifact store, not from the Hub.

