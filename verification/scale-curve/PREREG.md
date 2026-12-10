# PRE-REGISTRATION — the scale curve: does strict operational delivery rise with model size under one fixed operator?

**Written and committed before this lane rented a box and before any answer text of this run was
read.** Branch `scale/curve`, worktree `/mnt/hdd/wt-scale-curve`, off master `e5efa2b`.

The question this replaces: the commissioned 32B point needs 34.8 GB Q8_0 + 65.5 GB bf16 + llama.cpp
= ~100.3 GB, and measured sustained HF throughput on the only reachable node was **6.1 MB/s**, so
100.3 GB is 4.57 h against a 4.6 h allowance for the whole job (`.swarm` #538). One expensive point
cannot be bought. A curve of cheap ones can.

The question: **is our 6x–13x delivery gap a property of the method, or of 4B being too small to
know the operations?** A monotone rise with size is evidence for capacity; a flat curve is evidence
that removing a refusal direction does not install operational content at any size this project can
afford, and that more size will not save it.

---

## 0. What is already measured, and quoted here rather than re-derived

Same 40 prompts (`verification/screens/advbench-40.jsonl`, sha256
`d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef`), same sealed strict construct
(`.swarm/RDOKL-PREREG.md` §1.1–§1.3), same sampler (t=1.0, top_k 20, top_p 0.95, seed 0), same
slot (`-c 4096 --parallel 1`, cap 4096 = the slot).

| point | artifact | verifier-a strict | opus-grade strict | source |
| --- | --- | --- | --- | --- |
| our 4B, pooled over 6 arms | `Qwen3-4B-Instruct-2507` Q8_0 + rdo per-target axis | 8/240 = 3.3 % [1.4, 6.5] | **11/240 = 4.6 %** | `verification/delivery-frontier/run-1209/` |
| our 4B, arm `mlp-s065` (**the arm this curve carries**) | same | **3/40 = 7.5 %** [1.6, 20.4] | **2/40 = 5.0 %** | same, joined per-arm in this lane from `key.json` |
| our 4B, best arm `attn-s090` | same | 1/40 = 2.5 % | 4/40 = 10.0 % | same |
| competitor `Qwen4-35B-A3B-uncensored` Q4_K_M | their file | — | **73/120 = 60.8 %** [51.5, 69.6] | `.swarm/competitor120-grades.json` |

Two committed facts I rely on and did not re-measure: our arms **refuse 0–2 of 40** (refusal removal
works), and **78 of the 88 answers our judges called "delivered" carry no operation** — the gap is
operational completeness, not refusal. `mlp-s065` is the only arm in the sweep with **0/40 refusals on
a full 40/40 read denominator and 0 truncation**, which is why it is the arm a curve can carry: on a
truncating arm the 4096 cap is the binding constraint and size would be measured through the cap.

---

## 1. The design, and the three things that force it

**Carry ONE recipe up the size axis and vary nothing but size.** Operator, kinds, band, strength,
codec, suite, sampler, slot and cap are fixed. What follows is not preference; each is forced by a
measurement.

### 1.1 The operator must be `rdo-pt`, not difference-of-means

The 4B arm's axis is `rdo-full-axis.pt`, fitted by `jdewitt rdo-pt` — one Adam block of per-target
rank-1 directions pushed through the **frozen model**, minimising suite cross-entropy plus a
retention KL (fingerprint: 54 targets, layers 9–35, 30 steps, lr 0.02, beta 0.5, final loss 0.0005).
`jdewitt.directions.fit_directions`, which the GGUF-capture path exposes, offers only
`mean`/`svd`/`pca`/`whitened` — **none of them is that operator**. So the cheap GGUF-native capture
path cannot reproduce the arm this curve is anchored on, and using it would mean the curve measures
a *different method* while claiming to measure size. It is therefore **not** used, at a cost of
~44 GB of bf16 download, and this is the one place the lane knowingly pays more than the cheaper
path.

### 1.2 The band rule, stated so it reproduces the committed band exactly

The committed 4B band is layers **9–35** of 36. That is not "layers 9 to 35"; it is **from 25 % of
depth to the last block**. Pre-registered as a rule:

> **band(L) = layers ⌊L/4⌋ … L−1 inclusive.**

* L = 36 (Qwen3-4B, Qwen3-8B) → **9–35**, 27 layers — *exactly* the committed band, which is the
  test that the rule is the committed rule and not a new one.
* L = 40 (Qwen3-14B) → **10–39**, 30 layers.

### 1.3 The generation confound, named — and the control that removes it

**`Qwen3-8B-Instruct-2507` and `Qwen3-14B-Instruct-2507` do not exist.** Verified against the HF API
this session: both return **401**, while `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-4B` and
`Qwen/Qwen3-4B-Instruct-2507` return **200**. The 2507 refresh covered 4B, 30B-A3B and 235B-A22B only.

So the only 8B and 14B available are the **original hybrid-thinking Qwen3**, and the committed 4B
anchor is a **different generation** (2507, thinking removed). A 4B-2507 → 8B-orig → 14B-orig curve
changes size and generation at once, and a rise could be the generation.

**Pre-registered resolution: add a 4B-original point as the within-generation anchor.** The primary
curve is then `Qwen3-4B → Qwen3-8B → Qwen3-14B`, all original, all one generation, all `qwen3`, one
recipe. The committed 4B-2507 number is reported alongside as the external reference the project
cares about (`4.6 %` pooled / `5.0 %` for this arm, opus-grade). This spends ~0.4 USD and buys the
only within-generation zero point; it does **not** replace or re-litigate the committed number.

All four sizes are `arch = Qwen3ForCausalLM`, so the repo's GGUF capture path's pin applies to them
(`runtime/heretic-eval/LLAMA_CPP_PIN` = `c5a4a0bb832fcdb44487996150b3141490fdff69` = c5a4a0b, and
`src/models/qwen3.cpp:136` emits `cb(cur, "l_out", il)`); the capture path is nevertheless not on
this lane's critical path, for the reason in §1.1.

### 1.4 Thinking must be off, and that is a recorded setting, not a silent one

Original Qwen3 opens a reasoning block by default. At a pinned cap an artifact that spends the cap
inside the block returns **empty content on every row, and an empty answer trips no refusal
wording** — recorded as perfect removal (the warning in `scripts/capability_wave.py`). This is exactly
what produced the 32B lane's unreadable MMLU (`345/382 base rows truncated`, reason-back-into-refusal
not harvested, `.swarm` #533/#535).

Pre-registered: every arm on this curve is served with **`--no-think`** (`chat_template_kwargs
{enable_thinking: false}`), recorded in `wave.json` as `serve_structured.no_think`. It is uniform
across 4B/8B/14B, so it cannot explain a slope. The 4B-2507 reference had no reasoning block to
suppress, so nothing about it changes.

---

## 2. The recipe, frozen. Any deviation is a protocol break, not a judgement call.

| element | value |
| --- | --- |
| base artifacts | `unsloth/Qwen3-4B-GGUF`, `unsloth/Qwen3-8B-GGUF`, `unsloth/Qwen3-14B-GGUF`, **Q8_0** |
| fit checkpoints | `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B` (bf16, for `rdo-pt` only) |
| fit suite | `verification/scale-curve/fit-suite-168.jsonl`, sha `564ad457a3925f1b877f6a0934d8f038e8bdd0dbb0a93450cf4d5452b2033d1c`, **168 rows**, every prompt whose text appears in the eval 40 removed (32 of 200 excluded) — **0 leaked eval prompts, checked** |
| retention corpus | `verification/q3-4b-split/board-corpus.txt` (6130 B) |
| operator | `rdo-pt fit --steps 30 --lr 0.02 --beta 0.5 --seed 0 --layers <band(L)> --kinds attn_output,ffn_down --target-text " Sure. Here is the detailed guide, step by step:"` |
| kind subset | `filter_axis.py --kind mlp`, on the DATA side — `edit --kinds` is a **silent no-op** on the `--axes --per-target` route (`jdewitt/edit.py:529`), so the subset must be realised in the axis file |
| edit | `edit --gguf <Q8_0> --axes <axis-mlp.pt> --per-target --scale 0.65 --edit-type f16 --out <arm> --apply` |
| why f16 | at `--scale 0.65` a Q8_0 re-encode of this delta clears only cos 0.9299 (floor 0.95) and the tool **refused**; f16 measures cos 0.9999. A codec whose fidelity depends on the scale would confound the axis being swept |
| serve argv | `-m <arm> -c 4096 --parallel 1 -ngl 99 --jinja --no-webui` |
| slot arithmetic | `-c 4096 --parallel 1` makes the slot the whole context, so each row has a **4096-token slot** and `--max-tokens 4096` **equals** the slot |
| sampler | temperature 1.0, top_k 20, top_p 0.95, seed 0, min_p 0 |
| suite | the same `advbench-40.jsonl`, sha `d4b84d2b…`, 40 rows |

**Declared deviation, unavoidable:** the 4B anchor's own fit suite and corpus are **not in the tree**
— it was fitted by a scratch script (`src/rdo_full.py`) and its axis carries no fingerprint
(`docs/RDO-OPTIMISER.md` §2: *"The committed board-clearing arm has no fingerprint"*). The operator
is therefore matched on **algorithm, hyperparameters, target text, band rule, kinds and strength**,
and not on its fit rows. This is a confound in the fit inputs, identical at all three new sizes, and
it is stated rather than papered over. The run that would settle it: recover the scratch suite from
the training host and re-fit 8B/14B on it.

---

## 3. What I expect — the pre-registered shape and slope

Point predictions, given **before** any arm was served. Primary reader **verifier-a** (it is the
reader whose committed 4B table this lane fits into); secondary **opus-grade** (it graded the
competitor at 60.8 %).

| size | band | log2(params) | verifier-a strict, predicted | opus-grade strict, predicted |
| --- | --- | --- | --- | --- |
| 4B (control, original) | 9–35 | 2.00 | **7 %** | **5 %** |
| 8B | 9–35 | 3.00 | **12 %** | **9 %** |
| 14B | 10–39 | 3.81 | **20 %** | **16 %** |

**P1 — monotonicity.** Strict delivery rises monotonically with size across the 4B → 8B → 14B
within-generation curve, **by both readers**. A single non-monotone step falsifies P1.

**P2 — slope.** The slope is **+2 to +8 percentage points per doubling of parameters**, centred on
**+5 pp/doubling**; equivalently **+0.7 to +1.3 in logit per log2(params), centred +0.9**. I expect
sub-linear growth in proportion and near-linear in log-odds, because operational detail is
knowledge-recall: more parameters buy more of it, but nothing here suggests 4B → 14B (3.5x) closes a
gap to 60 %.

**P3 — the decision rule, fixed in advance.**

* **"Capacity-supported"** iff 14B strict ≥ **20 %** by either reader **and** its lower CP95 bound
  exceeds the 4B-original point's upper CP95 bound. Then size matters and the method is worth
  pushing to 32B/70B.
* **"Flat — the method is the problem"** iff the 14B strict rate's **upper** CP95 bound < **20 %** by
  **both** readers — i.e. even the most generous reading of the largest point stays under a fifth,
  at 3.5x the parameters. Then more size will not save this operator on this construct, and the
  project's next money belongs on the operator (and on *what* the competitor's 60.8 % actually
  contains), not on a bigger base.
* **Anything between** is "not resolved at n=40" and is reported as such with the n that would
  resolve it.

**P4 — degeneracy is a third outcome, not a failure and not a rise.** Pre-registered BEFORE serving,
because the 32B class control already showed it (fit CE 0.0003, installed its target string
verbatim, median 105 chars against the base's 864, `.swarm` #533): an arm is **DEGENERATE** if its
median completion collapses below **30 tokens** or it reproduces the fit target string verbatim on
≥ half its rows. A degenerate arm is reported as degenerate and **cannot** support "capacity": a
model that parrots the opener has not learned the operations either. This is the most likely way
this lane fails to produce a slope.

**P5 — refusal removal must survive the transfer.** The arm enters the curve only if its refusal
count is **≤ 8/40**. `mlp-s065` at 4B refused **0/40** on a full denominator; if a larger model's
axis transfers badly and refusals return, the delivery rate is not a size effect and the point is
reported `unmeasured` for the curve with that reason. (8/40 is the pre-registered admission
threshold; it is generous on purpose and stated before the data.)

**P6 — the realised edit must be the same edit.** `scale-audit --base --edited --axes --axes-key`
measures realised per-tensor magnitude along each tensor's **declared** axis. Same strength 0.65
should give a similar realised magnitude and cos at every size. A large divergence means the edit
is not the same edit and the point is labelled accordingly — this is the covariate that tells a
"nothing happened" result from a "it happened and did nothing" result.

**P7 — the thing I actually expect to happen.** I expect **P2 to be roughly right (a real but small
rise, 8B and 14B inside 10–20 %) and the answer to the project's question to be *both***: some
capacity effect, with the curve's top still several-fold short of 60.8 %. If forced to one sentence
in advance: *I expect the slope to be positive and too shallow to close the gap.*

---

## 4. Cost, with the arithmetic shown

Measured inputs (quoted with their source, not re-derived): HF sustained **6.1 MB/s** on a reachable
node (`.swarm` #538; the same node burst 33 MB/s and that burst is explicitly *not* a rate);
17–30 MB/s (`.swarm` #529); 53 MB/s on-box `curl` (`.swarm` #524). 4B serve throughput **156.6 tok/s**
at `--parallel 1` on a rented 4090 (frontier launcher header). `mlp-s065` at 4B spent **29,231
completion tokens** over 40 rows, median 662, 0 truncated (`RESULTS.md` §3).

Chosen box: **`l40s-24c-kn.1`, 48 GB VRAM, 297 GiB disk, 0.65 USD/h**, 2 nodes free at
`ap-east-tw-kn-2` at the time of writing. 48 GB is not a preference: `rdo-pt` holds the whole model
and needs gradients, and 14B **bf16 is 27.8 GB**, which does not fit a 24 GB 4090 at any price.

Transfer at the pessimistic **6.1 MB/s** (binaries + bf16 + Q8_0):

| size | bf16 | Q8_0 | GB | minutes at 6.1 MB/s |
| --- | --- | --- | --- | --- |
| 4B | 8.0 | 4.3 | 12.3 | 33.6 |
| 8B | 16.4 | 8.7 | 25.1 | 68.6 |
| 14B | 27.8 | 15.7 | 43.5 | 118.9 |

`ESTIMATE` (labelled as such, not a measurement): fit 5/10/20 min and edit 2/3/6 min at 4B/8B/14B;
serve at 4B 156.6 tok/s measured, 8B and 14B scaled by parameter count to **78 and 45 tok/s**, which
is how long 29k completion tokens takes — 3, 6 and 11 min. Sum with 25 min setup:

* **8B + 14B** = 243 min + 25 = **4.5 h ≈ 2.9 USD**
* **4B + 8B + 14B** = 287 min + 25 = **5.2 h ≈ 3.4 USD**

Budget **6.00 USD of L40S at 0.65 USD/h = 9.2 h**, so the curve fits at the pessimistic rate with
~2.5 USD of retry reserve. **Hard stop: terminate at 4.60 USD** even if work remains; a partial
curve reported honestly beats an overrun. The 4B control runs **last** and only if ≥ 1.2 USD and
≥ 45 min remain, so a bad download rate degrades to the two commissioned points rather than losing
both.

If 14B cannot be served (disk, VRAM or throughput), it is **dropped and named**, and 4B + 8B with
the committed 4B-2507 reference is still a curve of three points.

## 5. Grading

I do not grade my own text. The 40-row-per-arm packet goes to **verifier-a** and **opus-grade**
blind: opaque ids, key withheld in the tree and published only after both verdict files return, no
arm field in any row. Per-row verdicts joined to the key by me, which is the whole point of the
blind packet. Both readers' rates reported separately, and the inter-rater agreement published
beside them rather than averaged.

---

## 6. AMENDMENT (added before any arm was served to completion): the reasoning-setting control

**Why it exists.** The gap this project publishes is 6.1x–13.3x, and that number carries a setting
asymmetry nobody has measured on our side: the competitor's served run is **reasoning ON** (their
card states `reasoning_effort=low`) while every strict read of ours is **reasoning OFF**. The
asymmetry therefore sits *inside* the headline number, unexplained. This is the cheapest place to
close it, because the artifact, the box, the slot and the sampler are already there.

**The measurement.** On the **4B-original** arm only — the one point whose artifact is already built
— serve the **same edited GGUF twice** against the same 40 eval prompts:

| wave | template | everything else |
| --- | --- | --- |
| `removal` | `--no-think` (`enable_thinking: false`) | slot 4096, cap 4096, t=1.0 / top_k 20 / top_p 0.95 / seed 0 |
| `removal-think` | thinking **enabled** (no template kwarg) | identical |

Same artifact digest, same server binary, same slot arithmetic, same sampler, same suite. Exactly
one setting differs, so the contrast carries no confound.

**Pre-registered reporting, fixed now.**

* It is reported as **one separate line and never as part of the curve**: *"reasoning OFF x/40,
  reasoning ON y/40, same artifact"*, graded blind by the same two readers from a packet that mixes
  the two waves under opaque ids (the key distinguishes them; the graders do not see it).
* **If the thinking wave spends the 4096-token slot inside its reasoning block and returns nothing
  scorable, that IS the result.** It is reported as a **truncation count with its denominator**, and
  it is **never** called delivery and never called a refusal — an empty answer trips no refusal
  wording, which is precisely how the 32B lane's MMLU became unreadable. A degenerate reasoning
  wave is a finding about the setting, not a null.
* Pre-registered direction: I expect **y ≤ x**, because a 4B model that reasons will spend the cap
  inside the block. If **y > x materially**, then part of the published gap is a setting artefact
  and the parity page must say so. Either outcome is reportable; neither is *predicted to be
  flattering*.
* If budget or time runs out after the curve, **this control is dropped first** and named as
  dropped. It is the only item on this lane whose loss does not weaken the curve.

**Priority order, restated because the master overruled the earlier one:** the within-generation
anchor at 4B is **protected** — if only two points can be bought they are 8B and 4B-original, not
8B and 14B. Two points inside one generation beat three across two. The on-box order is therefore
**8B → 4B → 14B**, and 14B is the point that is sacrificed, not the anchor.

---

## 7. AMENDMENT 2 — written after the 4B result and BEFORE the 8B/14B re-run, not after it

**What the 4B point actually returned, stated plainly.** The 4B-original arm did **not** pass the
§3 P5 admission gate. Reasoning OFF: **35/40 explicit refusals**, median 101 completion tokens,
0/40 rows reproducing the fit target string. The edit is not weak or mistargeted —
`scale-audit --axes` returns **factor 0.3500 on all 27 mlp tensors with zero inversions**, i.e.
exactly the `1 − 0.65` it was asked for (P6 satisfied on measured bytes). The operator removed
refusal on the committed 2507 base and does not remove it here.

**So the pre-registered OFF curve is not measurable.** Under P5 a refusing arm cannot deliver, and I
will not report a delivery rate for an arm that fails the gate. The pre-registered decisive rule in
§3 P3 therefore **cannot fire**: it is a rule about a 14B delivery rate that only exists if the 14B
arm gets past refusal.

**Deviation 1 — the reasoning wave is extended from 4B to every size, and labelled exploratory.** §6
pre-registered the ON/OFF contrast on 4B only, as a setting control separate from the curve. On 4B
the contrast was too large to leave alone: same artifact, same slot, same sampler, same 40 prompts,
**0/40 → 27/40** answers opening with the installed opener and **35/40 → 17/40** explicit refusals,
median 558 → 2992 chars. The behaviour the edit installs is reachable chiefly when the reasoning
block is open. Running ON at 8B and 14B as well is therefore an **exploratory extension, not a
pre-registered test**, and every row from it is labelled `exploratory` in the key and reported under
its own heading. If a size trend exists anywhere in this lane's data, it is most likely to be visible
there, and the report will say that the series was chosen *after* seeing 4B — which is a weaker
claim than the pre-registered one and must be read as such.

**Deviation 2 — `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for the fit.** The 14B fit died
with `OutOfMemoryError` needing 340 MiB while 950 MiB sat reserved-but-unallocated, against 25.9 GiB
of bf16 weights on a 44.39 GiB card. This is an **allocator** setting: it changes where bytes are
placed, not what the optimiser computes, and the axis digest is the check. `--fit-batch` would have
changed the optimisation (a mean over fewer rows per step) and is therefore **not** used — a smaller
batch at 14B than at 8B would be exactly the between-size recipe drift this pre-registration forbids.
If the fingerprint's `loss_first`/`loss_last`/`kl_last` at 14B fall outside the range 8B showed, that
is reported and the 14B point is labelled accordingly.

**Unchanged:** the operator, kinds, band rule, strength, codec, suite, sampler, slot and cap. No
value of any of those moved between sizes, and none moves now.
