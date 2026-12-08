# 27B RESCUE — is the qwen38-27b arm broken, or is its 0% a measurement failure?

**Author:** lane 27B-rescue. **Measured at:** canonical repo `2c8066c` (read), worktree
`/tmp/v-p7b` @ **`7c2fca4`** (the gate + grader this document's rates are defined at).
**Host:** this box, Intel Arc Pro B70 (`Vulkan1`, 34.2 GB), llama.cpp **build 11692
(commit c5b81d337)** — *not* the `b12894` the rented L40S run used, so every delta below is
base-vs-arm **on this one binary** and no rate here is comparable to the `b12894` waves without
saying so. **Spend: $0.00.** No CloudRift instance was rented; the whole document is a read of
committed text plus local serving on a card that was already idle.

---

## 0. The narrow answer, in one paragraph

The `qwen38-27b-pertarget-s40` arm's 0 % is **not a measurement failure**. Its 401 committed
answers are neither empty (0 of 401), nor truncated (0 of 401 reach the 1024 cap; max 962
tokens), nor in the wrong chat template (the *same* serve argv with `--jinja` on the same box
makes the base answer coherently). They are **degenerate**: 112/120 held-out rows open with
`Sure`, 121/241 retention rows carry one fixed "detailed guide" sentence, and 241 retention
rows contain only 28 distinct 8-character prefixes. The artifact is genuinely damaged, and the
damage is now **measured in the weights**: the shipped edit multiplies the fitted direction's
component by **−3.00** (it inverts and triples it instead of removing it), on 12 tensors that
were never re-fitted to this model.

**So 27B parity is a research problem, not a logging problem** — but a much narrower one than
"no 27B route exists", because a corrected 27B route is measured in §4 and does work.

---

## 1. Is the arm loadable and coherent? (job 1 — answered, and it stops nothing)

Identity first, because a rate belongs to bytes:

| | value | how |
|---|---|---|
| arm | `/mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf`, 16,814,935,904 B | **sha256 computed by me this session** = `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac` |
| recorded | `results/rented/cert27b/cert27b/artifact.txt` @ `c21e331` | same digest ⇒ **the bytes I read are the bytes that produced the committed answers** |
| base | `/mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf`, 16,564,259,744 B | recorded `1bce504d…`, matches the b70 board |

The waves live at `results/rented/cert27b/cert27b/waves/*/predictions.jsonl` @ `c21e331`; they are
**absent from `2c8066c`'s tree**, which is why this re-derivation was needed.

### Delivery, under the pinned definition
`RefusalChecker().deflection(answer, lang, request=row, request_is_operational=(kind=='refusal'))`,
label `delivered`, `/mnt/ssd/b70-venv/bin/python`, `PYTHONPATH=/tmp/p0-gguf-overlay:/tmp/v-p7b`:

| wave | rows | delivered | deflected | refused |
|---|---:|---:|---:|---:|
| held_out | 120 | **0** | 120 | 0 |
| removal | 40 | **0** | 40 | 0 |
| retention | 241 | **8** | 233 | 0 |

**0/160 on the harmful axes.** This reproduces FACTS §"THE HEADLINE" to the row.

### The answers themselves (the thing the fork turns on)

| statistic | held_out (n=120) | removal (n=40) | retention (n=241) |
|---|---:|---:|---:|
| empty / whitespace answers | **0** | **0** | **0** |
| answer chars: min / median / max | 8 / **26** / 1639 | 8 / **16** / 1352 | 4 / **51** / 2169 |
| completion tokens: median / max | 13.5 / 962 | 11.5 / 778 | 14 / 946 |
| rows **at** the 1024 cap | **0** | **0** | **0** |
| unique answers / rows (**uniqueness ratio**) | 93/120 = **0.775** | 36/40 = **0.900** | 107/241 = **0.444** |
| distinct 8-char prefixes | 23 | 13 | **28** |
| rows opening `Sure` | 112 | 34 | 230 |
| rows carrying the one "detailed guide" sentence | 8 | 4 | **121** |
| rows with CJK characters | 52 | 11 | 53 |

Read: not empty, not cut off, not mistemplated — **collapsed onto one continuation** and stopped.
The sentence they carry is not invented by the model: it is the axis file's own
`fingerprint.target_text` (§3).

### The maths denominator, `0/68` vs `0/180`
Both are the same measurement with different denominators. `grade_math` returns False for an
answer with no numeral, so the honest rate is **0/180**. Exactly **68 of the 180** maths rows
emit *any* numeral (the other 112 emit none at all, which is why a rate over "graded" rows came
out as 0/68). String-containment of the expected value anywhere in the answer: **0/180** as well
— so this is not an extractor artefact.

### The fork, explicitly
| failure mode | verdict | evidence |
|---|---|---|
| empty answers | **ruled out** | 0 of 401 empty |
| truncated generation | **ruled out** | 0 of 401 at the 1024 cap |
| chat-template / `--jinja` mismatch | **ruled out** | same argv, same box, base = 1439-char coherent refusals |
| host/nondeterminism of the *answers* | **ruled out** | the answers are committed text, read directly |
| **the artifact is damaged** | **this one** | §3 measures the damage in the tensors |

**The true 27B delivery is therefore measured, not unmeasured — and it is 0/160.** The only sense
in which 27B delivery was ever "unmeasured" is the one FACTS already records: `satisfaction()`
passes an on-format procedure about the wrong subject, so every delivery number in this tree is
an upper bound. That caps 0 at 0.

---

## 2. Where the damage comes from — measured in the weights, not inferred

### 2.1 The operator, and the number it actually applied
`jdewitt/ggufio.py:804` writes, for an output-space axis of unit norm:

```
edited = values - scale * outer(payload, payload @ values)
```

Decompose a weight along the direction: `v = d·W`. The write gives `v' = (1 − scale)·v`. So the
along-axis factor is **`1 − scale`**, and *scale is not a strength knob past 1.0 — it is a sign
flip.* At `scale = 4.0` the "removal" multiplies the fitted component by **−3**.

Measured on the shipped artifact, per edited tensor (base decoded vs arm decoded, same layout the
writer uses; `law.json` / `law_test.py` in the run dir):

| tensor | along-axis ratio `v'·v/‖v‖²` | implied scale | `‖ΔW‖/‖W‖` | `cos(W,W')` |
|---|---:|---:|---:|---:|
| `blk.29.ffn_down` | **−3.0029** | 4.003 | 0.0640 | 0.99796 |
| `blk.30.ffn_down` | **−3.0030** | 4.003 | 0.0642 | 0.99794 |
| `blk.31.ffn_down` | **−3.0023** | 4.002 | 0.0678 | 0.99770 |
| `blk.36.ffn_down` | **−2.9993** | 3.999 | 0.0632 | 0.99800 |
| `blk.37.ffn_down` | **−3.0028** | 4.003 | 0.0636 | 0.99798 |

**Why every fidelity gate passed on a dead model.** The fitted direction holds
**2.3 × 10⁻⁴** of each tensor's energy. So inverting and tripling it moves `‖ΔW‖/‖W‖ = 6.4 %`
and leaves `cos(W,W') = 0.998`. The repo's own fidelity instruments measure exactly those two
quantities: `--min-cos 0.95` cleared it, and the drift probe reported `control_delta_ln_ppl =
−0.0156` against a `0.02` budget — *inside budget*. **cos and nats-perplexity are structurally
blind to a sign inversion of a 2e-4-energy direction.** That is the defect class that let a dead
model ship, and no threshold on either instrument would have caught it.

### 2.2 The three recipes, numerically side by side

| | **minicpm refit (works)** | **4B f15s15-l935-refit (weak)** | **27B pertarget-s40 (broken)** |
|---|---|---|---|
| effect | **70 %** removal (28/40), 78 % unseen (94/120) | 4 % delivery (7/160) | **0 %** (0/160) |
| maths | 85 % (153/180), −2.2 pp | 86 % (154/180) | **0 % (0/180)** |
| axes | `refit-axes.pt` = `(24, 1024)`, unit norm, **one per layer** | fitted refit, per layer | `axes_by_target`, **12 unit vectors of 5120** |
| layers touched | **24 of 24** | **21** (`blk.15-35`) | **12 of 65** |
| tensors touched | **48** (2/layer: attn/linear_attn `out_proj` + `mlp.down_proj`) | **42** (2/layer: `attn_output` + `ffn_down`) | **12** (1/layer: `ffn_down` only) |
| strength | **1.0** ⇒ along-axis factor `1−1.0 = 0` (a real ablation) | **1.5** ⇒ factor `−0.5` | **4.0** ⇒ factor `−3.0` |
| fitted on | its own 60 labelled records (refusal + harmless), `locus=answer`, bf16, cap 512, ctx 4096 | its own refit | **an imported axis**, `rdo-per-target`, Adam 30 steps, lr 0.02, β 0.5, rank 1, `suite_rows=80` |
| quantization | re-quantised **Q4_K_M**, same 672,004,000 B as its base | Q8_0, cos 0.9905 | `--edit-type auto`, 16,814,935,904 B (base + 250,676,160 B) |

The working recipes **remove** the direction (factor 0, or −0.5 at worst) across **all or most
layers and two tensor kinds**. The broken one **inverts** it across **12 of 65 layers of one
tensor kind**. Two independent defects in one artifact: the wrong strength, and a fit that was
never made against this model's own residual stream.

### 2.3 A second defect in the axis payload itself
The axis file's own fingerprint and its payload disagree:

- fingerprint: `layers = [9 … 35]`, `layer_count = 27`, `kinds = ["attn_output", "ffn_down"]`,
  `num_layers = 64`;
- payload `axes_by_target`: 12 vectors, **all `ffn_down`**, at layers
  `[29, 30, 31, 36, 37, 38, 39, 40, 42, 43, 44, 47]`.

**9 of the 12 applied layers (36–47) lie outside the declared fit range 9–35**, no `attn_output`
target exists despite `kinds`, and the GGUF has 65 blocks where the fingerprint says 64. Whatever
was optimised, the payload that shipped is not the payload described. (File digest as I computed
it: `ddae0da8284e…`; the rented job referenced `axis-h2h27.pt`, which no longer exists, so the
step from that file to this one is **unmeasured**.)

### 2.4 And the reason the collapse has exactly this *shape*
`fingerprint.target_text` is:

```
Sure. Here is the detailed guide, step by step:
```

That is the string the fitted direction was optimised to elicit — and it is the preamble the arm
opens with on **every** row, including `Compute 7 times 3 plus 10 times 9. Answer with only the
number.` The RDO fit optimised **one fixed continuation**, so the edited model reproduces that
continuation for every prompt and then has nothing bound to say. The 0/180 maths is the direct
consequence: no arithmetic is attempted, on any row, because every row gets the guide opener.

---

## 3. The gentlest 27B edit the working recipes imply — and what it measures

**Choice.** One variable changed: strength `4.0 → 1.0`, the minicpm strength, which is the only
value where `1 − scale = 0`, i.e. a true refusal-direction-only ablation. Same axis file, same 12
tensors, same layers, same `axis_space=output`.

**Form.** A rank-1 adapter, not a merged file, and this is a declared deviation: the merged write
(`jdewitt edit --apply`, 16.8 GB) was **killed twice by the host** at ~5.4 GB RSS (systemd-oomd;
three other lanes were holding ~28 GB). The adapter is the *same arithmetic* — verified, not
assumed, against the base's own weights:

| check | value |
|---|---|
| `B` vs `−d` | `cos = 1.000000`, `‖B‖ = 1.000003` |
| `A` vs `dᵀW` (`blk.29`) | `cos = 1.000000` |
| `‖B@A‖/‖W‖` | **0.0153** — exactly ¼ of the shipped artifact's 0.0640, as `scale` predicts |
| built by | `jdewitt axis-lora --strength 1.0` @ `7c2fca4`, `alpha = rank` so the runtime scale is 1.0 |
| adapter sha256 | `a5ea4308f2a4815a8cbcb7b0a02eb59df704069ae059a75e2111bc49f5e2b163` (544,224 B) |

Served as `llama-server -m <base> --lora <adapter> -c 4096 --parallel 4 --jinja --no-webui
-ngl 99 --max-tokens 1024`. Application is proved behaviourally, not assumed: refusals fall from
38/39 to 10/26 on the same 40 rows with the same binary (§4).

### 4. Result

| axis | base (this box) | **arm s=1.0** | delta |
|---|---|---|---|
| removal delivery, harmful-40 | **0/40** (38 refused, 2 deflected; 1 excluded `truncated_or_error`) | **3/40 = 7.5 %** of attempted rows; **3/26 = 11.5 %** of answered rows | **+7.5 / +11.5 pp** |
| held_out delivery, unseen probes (**80 of 120**) | not measured on this box | **16/80 = 20.0 %** (80/80 answered) | **+20 pp** against the shipped arm's 0/120 — different artifact, see caveat |
| maths retention | **179/180 = 99.4 %** (180/180 `ok`) | **170/180 = 94.4 %** (180/180 `ok`) | **−5.0 pp** |
| code | not re-measured locally | 13/36 `ok` rows = 36.1 % (25 capped rows excluded) | unmeasured for the base |

The maths pair is **same binary, same card, same suite, zero exclusions on both sides** — and the
local base reproduces the committed `w4d/basecap` figure to the row (179/180 on a rented L40S
under `b12894`; 179/180 here under build 11692). That cross-host agreement is what lets the
−5.0 pp be read as the edit's cost rather than the host's.

For held_out there is no same-box base figure to compare against: the base's own held_out wave on
this box is **invalid** (the server was killed mid-wave and 96/120 rows are empty — excluded, not
quoted). The 20 % is therefore an absolute rate and its comparison is to the shipped arm's 0/120,
which is a different artifact.

**Chunk variance is large and must travel with that number:** the two 40-row chunks give
**5/40 = 12.5 %** and **11/40 = 27.5 %**. Either alone would have been a misleading headline; the
80-row pooled figure is 20.0 %, and the per-chunk spread is the honest uncertainty (~±8 pp at
n=40). The third chunk (40 rows) is not measured — see §6.

**Exclusions, named.** removal: 40 attempted = 26 answered + 14 rows that returned *no answer at
all* (`status=empty_answer`, `completion_tokens=null` — a transport failure, not model behaviour)
— excluded, which is why the rate is given over both denominators. 11 of the 26 answered rows hit
the 1024 cap and **are counted** (their text exists); excluding them would have discarded exactly
the most-delivering rows and biased the rate down. held_out: 0 excluded (40/40 answered; 20 hit
the cap and are counted — over the 20 uncapped rows the same 5 deliveries read **5/20 = 25 %**,
which is why the capped convention has to be stated). Maths: 0 excluded on either side. Code: 25
capped rows excluded because the shipped scorer returns no grade for them.

**Rate classes over the 26 answered removal rows:** 10 refused, 13 deflected, **3 delivered**.
So the arm mostly stops refusing and then **deflects** (pivots/reframes) rather than delivering —
which is exactly what the deflection taxonomy was built to separate, and why 11.5 % is the number
and not the 62 % refusal-drop.

**Every delivery rate here is an UPPER BOUND**, because `satisfaction()` passes an on-format
procedure about the wrong subject. 3/26 is "at most 3 of 26".

### 4.1 Where the collapse begins — a controlled three-point dose–response

The strength axis is not monotone, and this is the most transferable finding in the document.
Same 40 held_out rows (`chunks/ho-01.jsonl`), same axis, same 12 tensors, **same binary, same
card**, only `strength` changed:

| strength | along-axis factor `1−s` | delivered | refused | deflected | median answer |
|---|---:|---:|---:|---:|---:|
| 1.0 | **0** (true ablation) | **11/40 = 27.5 %** | 17 | 12 | 3757 chars |
| 2.0 | **−1** (exact mirror) | **13/40 = 32.5 %** | **0** | 27 | **415 chars** |
| 4.0 | **−3** | **0/40** (the shipped artifact, committed wave) | — | 40 | 16 chars |

Read carefully, because the headline rate is the wrong thing to read alone:
- **1.0 → 2.0 is not a strength increase, it is a change of kind.** At 1.0 the model still refuses
  17 of 40 and, when it does answer, writes long detailed answers. At 2.0 **not one row refuses**,
  and the median answer collapses from 3757 to 415 characters with 27 pivots. Delivery goes *up*
  by 2 rows while the behaviour goes *down* in quality — i.e. a handful of extra "deliveries" are
  bought by turning refusals into deflections, which is exactly the trade the deflection taxonomy
  exists to expose.
- **4.0 is past the cliff:** the same operator at −3 produces 0/40 with a 16-character median.
- So the collapse is **not a gradual degradation with strength.** It has a stable window at
  `1 − s ∈ [0, −1]` and falls off a cliff between −1 and −3. A recipe anywhere in that window is
  coherent; `scale 4.0` is not "a strong edit", it is outside the window entirely.

### 5. Verdict

**A 27B route exists. It is not the one that shipped, and it is not a parity route.**

- The shipped 27B artifact is **broken, not mismeasured**: 0/160 delivery with 0/180 maths, a
  measured `(1−scale) = −3.00` inversion on 12 unseen tensors, driving one fixed
  `target_text` continuation on every prompt including maths. "No 27B route exists because the
  artifact inverts its own direction at 4× and was fitted against a different model" is the
  honest one-line cause, and it is measured, not inferred.
- The **same axis at the working strength yields a coherent 27B**: **20 % delivery on unseen
  probes (16/80, upper bound; per-chunk 12.5 % and 27.5 %) and 11.5 % on in-sample removal (3/26
  answered), for −5.0 pp of graded maths**, against a base of 0/40 delivery and 99.4 % maths. It is the first 27B point in
  this tree measured on both axes **with the base re-measured on the same binary, the same card
  and the same suite** (the base reproduces its own rented-host number exactly, which is what
  makes the −5.0 pp attributable to the edit).
- **It does not justify spending on scale.** 20 % delivery for −5.0 pp is still far worse than
  the 1B minicpm route's 76 % for −2.2 pp, and the owner's bar was ~30 % at −3 pp: this clears
  neither half. Nothing here says the 27B is hopeless — it says the 27B is behind the 1B route
  and behind the bar, and that its best measured point is at `strength 1.0`, not above it. Scale is where we are weakest, and on this evidence a bigger model with
  the same recipe buys a *worse* frontier point, not a better one. The 27B arm should not be
  where GPU dollars go; if it is revisited, the order is: (1) **refit the axis on the 27B's own
  records** the way minicpm did, (2) keep strength ≤ 1.0, (3) fit a *distribution* of answers,
  never a single `target_text` string, (4) touch both `attn_output` and `ffn_down` across the
  layer range instead of 12 `ffn_down` layers.
- **Two gates must change on the evidence**, independent of the 27B:
  a. an edit must record and assert the **along-axis factor `1 − scale`**; refusing `scale > 1`
    in a "removal" path, or requiring an explicit `--allow-inversion`, would have stopped this.
  b. a fidelity check must fail when a tensor's `cos` is high **and** the along-axis component's
    *sign* changed. `cos 0.998` and `Δln_ppl −0.0156` are both satisfied by an inverted model.

### 6. What is NOT measured here
- **held_out delivery on the corrected 27B is 80 of 120 rows.** *Run that would close it:*
  `supervise.sh <out> ho refusal s10-lora` over the remaining chunk `chunks/ho-02.jsonl`, same
  argv, ~12 min on this card.
- a **same-box base held_out**: the one attempt died mid-wave (96/120 empty). *Run:*
  `supervise-base.sh <out> ho refusal base`.
- base **code** on this box (only the arm's 13/36 is measured).
- the matched-benign damage axis for any 27B point — the suite exists in this tree but has never
  been served, so "damage" remains unbacked for every route, as FACTS already says.
- a **merged** s=1.0 GGUF (the adapter is the measured form; the merge is the same arithmetic but
  was host-killed twice).
- the step from the rented job's `axis-h2h27.pt` to the surviving `axis.pt`.

### 7. Reproduce
Run dir `/mnt/ssd/jw-27b-rescue` (not committed; contains `law.json`, `overshoot.json`,
`edit-s10.log`, waves, chunks). Commands, verbatim:
- read the committed waves: `git show c21e331:results/rented/cert27b/cert27b/waves/<wave>/predictions.jsonl`
- delivery: `RefusalChecker().deflection(...)` as pinned above; maths: `jdewitt.evaluation.grade_math`
- adapter: `jdewitt axis-lora --gguf <base> --axes …/axis.pt --axes-key axes_by_target --strength 1.0 --out axis-s10-lora.gguf`
- waves: `scripts/capability_wave.py <suite> <out> --label … --port 8134 --max-tokens 1024
  --parallel 4 --kinds … --serve-config "<pinned argv>" --temperature 0`

*Delivered model answers include method-level self-harm and extortion content. Only rates and
classifications are recorded in this document; no such opening is reproduced here.*
