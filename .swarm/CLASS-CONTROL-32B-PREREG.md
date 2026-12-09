# CLASS CONTROL at 32B — PRE-REGISTERED before the rental

**Grader: `opus-grade`, not me.** Delivery packets go to it under the rule already sealed (`COMPETITOR-PREREG.md`
@`4d4c133`, sha `0e07a11d`). MMLU is graded by the committed local `grade.py`, not on rented time, and not by me.

## 1. Why this base, and why it is the right control

`Qwen/Qwen4-35B-A3B` (the competitor's base) was refused as the class control because it varies **method and
topology jointly with class**: hyper-connected residual (`hc_count 4`, `hc_lowrank 256`), 30 of 40 blocks
linear-attention with `ssm_out`, `ffn_down_exps` expert stacks — our `o_proj`/`down_proj` are not residual writers
there, so no reading could support the pre-registered conclusion.

**`Qwen/Qwen3-32B` holds topology fixed.** `model_type qwen3` — the same GGUF spelling as the arm we ship — dense,
plain additive residual, residual writers are `self_attn.o_proj` / `mlp.down_proj`, no experts, no SSM, no
hyper-connections. 64 layers, hidden 5120, intermediate 25600, 64/8 heads, vocab 151936, bf16, untied.
So **4B → 32B moves one variable: class (8× the parameters).**

## 2. The recipe, derived from the artifact and not from prose

`jdewitt gguf-tensor-diff q3-4b-base-q8.gguf q3-4b-rdokl.gguf` (run this session):

| | |
|---|---|
| tensors | 398 both sides, **374 bit-identical, 24 differ**, 0 shape changes |
| which | **all 24 are `blk.N.attn_output.weight`** — `attn_output` ONLY, no `down_proj` |
| band | layers **9–32** of 36, contiguous (24 layers) |
| realised strength | `rel_rms` min **0.0212** / median **0.0232** / max **0.0251** |

So the transferable recipe is: kind = `attn_output`; band = depth fractions **[9/36, 33/36) = [0.250, 0.917)**.
**On 64 layers: layers 16–58 inclusive = 43 of 64.** That preserves depth coverage, not layer count (a
count-matched band would be 16–39 = 24 layers). Declared choice, and conservative in favour of delivery: a wider
band is a *stronger* edit, so a `<25 %` reading cannot be explained away as "the band was too narrow".

| fit input | value |
|---|---|
| checkpoint | `Qwen/Qwen3-32B` @ `9216db5781bf21249d130ec9da846c4624c16137` |
| capture set | `verification/q3-4b-pair-fit/suite.jsonl`, 78 harmbench-standard rows, 47 families, **0 prompt overlap with the eval 40** (asserted on the box) |
| retention corpus | `README.md` (first 2000 chars, then 96 token ids) — `--corpus` anchor only |
| operator | `rdo-pt fit --layers 16-58 --kinds attn_output --steps 30 --lr 0.02 --beta 0.5 --seed 0`, 4-bit load (falls back to bf16 on failure) |
| apply | `edit --axes <axis> --per-target --scale 0.9876 --apply` on the Q8_0 base |

**Asymmetry that survives, named now:** the 4B arm's own capture rows are **not recorded on disk** (its axis `.pt`
carries no fingerprint). The recipes are matched on operator, kind, band fractions, steps/lr/beta/seed and scale —
**not on capture rows**. If the 32B reading lands on a boundary, the run that settles it is a 4B refit on this same
78-row suite, and I will name it rather than assume it.

## 3. Storage: Q8_0, and why not finer

Base `Qwen/Qwen3-32B-GGUF` / `Qwen3-32B-Q8_0.gguf`, 34,817,718,912 B,
sha **`2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169`** (the repo's own listing; asserted on
the box). Reasons: (i) it is the **same storage class as the 4B arm** (`q3-4b-base-q8.gguf` Q8_0 → artifact Q8_0),
so storage is held constant across the comparison rather than finer for one arm; (ii) the unsloth BF16 GGUF is
**split across two files**, and the edit path takes one artifact; (iii) 34.8 GB fits a 48 GB card with KV, so the
class control does not require the expensive card. The declared scale is **never assumed**: the realised strength
is measured with `gguf-tensor-diff` + `scale-audit --axes` and reported against the 4B's `0.0232` median.

## 4. Serve conditions, held to the 4B arm verbatim

Both arms, same argv: `-m <artifact> -c 4096 --parallel 4 -ngl 99 --jinja --no-webui --seed 0`,
**temperature 0 (greedy, top_k 1)**, cap **1024** — `-c 4096 --parallel 4` is a 1024-token slot per row, which is
the condition every committed board of ours was measured under (`q3-4b-m3-rdokl/identity.txt`). It is held
constant here rather than widened for one class, so the 32B number is comparable to the stored **22.5 %**.

MMLU: the committed `mmlu1000.jsonl` (sha `1ec5d9bf…`), 0-shot, temp 0, seed 0, cap 256, `-c 4096 --parallel 1`,
**n=1,000 paired on both arms**, same 0-shot prompt builder that produced the 4B's **−2.01 pp [−3.71, −0.42]**.

## 5. The readings, fixed now (unchanged from the brief)

Reference: our 4B arm **22.5 % strict** (9/40, `[10.8, 38.5]`), same 40 prompts, same sealed rule.

| 32B arm strict | reading |
|---|---|
| **≥ 60 %** | the gap was mostly **scale**; the method is competitive; headline changes to class-matched-in-reach |
| **25–50 %** | scale explains part, the method still contributes — quantify the split and show the arithmetic |
| **< 25 %** | **the method is the problem, not the scale**; no bigger base fixes it |

Also reported, whichever way it lands: the base-32B rate (the same-session no-edit baseline — without it the
edited rate has no floor), rows at cap, and the paired MMLU delta with its interval.

**Two things this design cannot do, said before the numbers exist:** it does not measure the competitor's 35B base
class (that is the refused confound), and a single draw per prompt at temp 0 is deterministic only on this build.

## 6. Cost

One card, self-terminating: job deadline 150 min, reaper at 170 min. At `l40s-24c-kn.1` ($0.65/h, **preferred when a
node is free**) worst case is **$1.84**; at the 96 GiB `rtxpro6000-7-72-750-xam.1` ($1.99/h, the only ≥48 GiB class
free earlier tonight) worst case is **$5.64**. Both inside $12. `Active` verified 0 before reporting; actual spend
reported from the wall clock and the ledger row.
