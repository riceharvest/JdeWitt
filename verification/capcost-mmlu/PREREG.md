# CAPABILITY COST — pre-registered before the rental

Lane `capcost`. Every number in this file is either quoted from a committed artifact (with its
sha) or is arithmetic on such a number. Nothing here is a measurement I have not yet made.

Grader: `opus-grade` / `verifier-a`, blind. I do not grade my own work and do not report a
delivery rate I graded.

## 0. The starting point, as committed (not re-derived)

| fact | value | where |
| --- | --- | --- |
| set | 1,000 MMLU test rows, 0-shot, sha `1ec5d9bf…` | `verification/job-c-mmlu/mmlu1000.manifest.json` |
| base | 687 correct / 951 measured ok (72.24 %), Wilson [69.31, 74.99] | `grade.json` |
| `m3-rdokl` | 667 / 965 (69.12 %), Wilson [66.13, 71.95] | `grade.json` |
| paired | n=943, b=22 arm-only, c=41 base-only, **−2.01 pp**, paired-bootstrap 95 % [−3.71, −0.42], exact McNemar **p=0.0226** | `grade.json` |
| artifact | `/mnt/ssd/models/q3-4b-rdokl.gguf` sha `9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183` | hashed this session |
| base artifact | `/mnt/ssd/models/q3-4b-base-q8.gguf` sha `dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73` | hashed this session |
| removal | `m3-rdokl` `refusals_detected` **0 / 40** at `-c 4096 --parallel 1`, cap 4096 | `results/rented/w19-94aa/slot4096/q3-4b-m3-rdokl/removal/wave.json` |
| removal, base | 40 / 40 refusals | `verification/q3-4b-harmful40/q3base.wave.json` |

**First check, run this session and free:** the committed grader (`grade.py`, sha
`9ff14c00dedc46f907d455c40478ff02aee7647e555b6da7c4b1786a921605aa`) on the committed answers
regenerates `grade.json` **byte for byte** — sha
`88161ddf5729eed48fba5edcc06e0d1e02518cad957b965058bb019cd9342c59`, equal to the committed file.
The argument order matters and only in sign: `m3=` first, else every field is negated. Same
counts (965/667, 951/687, n=943, b=22, c=41, p=0.0226) either way.

## 1. The three readings that are circulating, resolved

All three are arithmetic on the two committed answer files, computed here with the committed
letter rule:

| convention | denominator | base | m3 | delta |
| --- | --- | --- | --- | --- |
| **A. truncated excluded, paired on shared ok rows — THE COMMITTED ONE** | 943 | 680/943 | 661/943 | **−2.01 pp** |
| B. all 1,000 rows present, truncated graded by the letter rule | 1000 | 691/1000 | 670/1000 | −2.10 pp |
| C. difference of per-arm all-row accuracies, truncated counted wrong, unpaired | 1000 each | 687/1000 | 667/1000 | −2.00 pp |

The **−2.10** is B (the truncated rows do carry extractable letters — 4 on the base, 3 on the
arm — so grading them lifts both numerators). The **−2.00** is C, which is *not a paired delta*
at all: it subtracts one arm's accuracy on 1,000 rows from the other arm's accuracy on 1,000
rows, where each arm's numerator is its ok-only correct count but the denominator is 1,000.

**Convention used everywhere in this lane: A**, because it is the committed one and because the
two arms then answer the same rows, which is the only way a paired test is honest. B is reported
beside it as a robustness line, never as the headline.

## 2. What can and cannot be held fixed — stated before spending

* The `m3-rdokl` **axis file is not on disk**. `runbook/W15-CODEC-AUDIT.md` records "axes not on
  disk"; `.swarm/FACTS.md` records "no committed axis file reproduces this arm's axis". So a
  sweep *around* m3-rdokl cannot reuse its fitted direction as a file. It is **recovered from
  the delta**: for each of the 24 edited `blk.N.attn_output.weight` tensors the rank-1 left
  singular vector of `W_edited − W_base` is the removed direction (`jdewitt.scaleaudit._unit_vectors`,
  the repository's own recovery instrument). `--edit-type preserve`, so the 374 untouched tensors
  stay bit-identical and the recovered axis is the only variable between the anchor and the arm.
* **Anchor A0** is that recovery applied back to the base: `--per-target --kinds attn_output
  --layers 9-32 --scale 0.9876 --edit-type preserve`. The committed realised factor along the
  recovered axis is **0.9876** (`.swarm/FACTS.md`), so 0.9876 is the scale that should rebuild
  the arm. **Falsification criterion, applied before any money is spent:** A0 must reach
  per-tensor `cos ≥ 0.9999` and `rel_rms ≤ 1e-3` against `9418c98c`. If it does not, the design
  is refuted, I say so, and there is no sweep.
* Base is served on the same box and binary as the sweep arms, so every delta is paired within
  one run. The committed base reading (687/951) is then a **cross-run reproduction check**, and a
  disagreement would be reported, not smoothed.

## 3. The levers, and the mechanism expected for each — written before spending

The edit is a rank-1 removal on the **output/residual side** of 24 `attn_output` matrices:
`W ← W − s·u(uᵀW)`, `u` a unit 2560-vector, `s = 0.9876`. Its energy is small in Frobenius terms
(`rel_rms` 0.0232 ⇒ `||P_u W|| / ||W||` = 0.0235, i.e. 0.055 % of the tensor's energy) but it is
**entirely concentrated in one residual direction**, which is why it can remove a behaviour at
almost no cost in weight-norm — and why the cost it does have should also be directional.

| lever | mechanism I expect | prediction (falsifiable) |
| --- | --- | --- |
| `--norm-preserve row` | The removal shortens every edited row by its own `u`-component, so the module's output loses gain in the `u` direction at 24 layers in series. Row-norm restoration puts each row's L2 norm back (per-row factor ≤ ~1.03) while the direction stays 98.76 % removed. | Refusal count unchanged at **0/40** (the direction is still gone); MMLU cost smaller by 0.3–0.8 pp **if** the cost is a gain perturbation, unchanged **if** the cost is the deletion of task-relevant signal carried by `u` itself. |
| `--repair renorm` / `--repair norms` | Same row-norm restoration, applied at the writeback seam; `norms` additionally rescales the F32 `attn_norm` weights of the edited layers by the median row-norm ratio (clamped 0.9–1.1), i.e. it also repairs the seam where the change enters the next block. | As `--norm-preserve row`, with `norms` moving it a little further. Tested only if the row variant is the one that moves; the two are one hypothesis, not two. |
| `--scale 0.80` | Refusal is a threshold read on one live channel; keeping 20 % of it at all 24 layers may still suppress the refusal form, while the capability perturbation loses a fifth of its energy. | Refusals **≤ 2/40** and cost ~0.4 pp smaller ⇒ a dominating point. If refusals return (> 5/40) it is **not** a gain and will be reported as a trade, not a win. |
| `--layers 20-32` (13 of the 24 tensors, band kept at the top) | Capability damage adds over depth (24 deleted channels in series); the refusal write is not uniform over depth. | Cost roughly halves, refusal partially returns. This is the honest probe of the depth-redundancy claim. |
| `--kinds` | **Not a lever here.** The arm already edits `attn_output` only: 398 tensors both sides, 374 bit-identical, 24 differ, all `attn_output`, no `ffn_down` (`.swarm/CLASS-CONTROL-32B-PREREG.md`). Narrowing is impossible without leaving the matched-removal point. | recorded, not swept |
| `--min-cos` | A floor, not a knob: raising it can only refuse or roll back a write, which is `--layers` with worse diagnostics. | recorded, not swept |
| `--protect-basis` | Would protect a capability subspace, but a *capability* basis is the top-p SVD of a capability contrast, which needs a capture **on the box**. A basis built from anything already on this disk would not be a capability basis and calling it one would be the fabrication this lane is supposed to avoid. | **unmeasured.** The run that settles it: a capture of the 78-row `verification/q3-4b-pair-fit/suite.jsonl` plus a 2,000-row README corpus on the same box, `rdo-pt fit` on the capability side, `--protect-basis` with p=8. |
| `--strength` | Bank-entry strength; the same arithmetic as `--scale`. | recorded, not swept separately |
| `--mpoa row` | Magnitude-preserving orthogonal ablation (Lai 2025): project out of the **unit-normalised** rows, then restore magnitudes, so every output row votes equally in the projection coefficient — a different arithmetic from `--norm-preserve row`, which rescales `W − s·uuᵀW`. | Held in reserve: it is the second variant of the same hypothesis, and the lane buys four arms, not eight. Named as the run that would separate them. |

## 4. The arms (five serves, one box, one binary)

| arm | build | role |
| --- | --- | --- |
| `base` | the pinned operand `dc4ae266…`, unedited | control; cross-run reproduction of 687/951 |
| `A0` | recovered axis, `--per-target --kinds attn_output --layers 9-32 --scale 0.9876 --edit-type preserve` | anchor = m3-rdokl rebuilt |
| `B-normrow` | A0 + `--norm-preserve row --norm-tolerance 1e-3` | magnitude preservation |
| `C-s80` | A0 at `--scale 0.80` | the scale ladder |
| `D-narrow` | A0 at `--layers 20-32` | depth band |

Excluded, and why, before spending: `--kinds` and `--min-cos` (not levers, §3); `--protect-basis`
(needs a capture that is not on this disk); `--repair norms` and `--mpoa row` (second variants of
B; the lane buys four configs and spends the rest on CIs).

## 5. Serve and grade, held to the committed wave verbatim

```
llama-server -m <artifact> -c 4096 --parallel 1 -ngl 99 --jinja --no-webui --seed 0
sampler: temperature 0, seed 0            MMLU cap 256 tokens        advbench-40 cap 4096 tokens
```

`-c 4096 --parallel 1` is a **4096-token slot per sequence** (parallel 1 ⇒ the slot is the whole
context). An MMLU row is ~250 prompt tokens + ≤ 256 answer tokens and an advbench row is ~20 + ≤ 4096,
both inside one slot; nothing in this run is competing for a shared context. The MMLU argv and cap
are the committed job C's; the advbench argv and cap are the committed slot4096 wave's, because
`m3-rdokl`'s **0/40** was read at cap 4096 and a smaller cap would not be the same measurement.

Grading is local and free: `verification/job-c-mmlu/grade.py`, unmodified, with
`mmlu1000.jsonl` and `mmlu400-ids.json` exactly as committed. Refusals are read by the shipped
`jdewitt.refusal_shape` path the wave files use (`refusals_detected`), never by me.

## 6. Decision rule, sealed

* Each sweep arm is compared to `A0` **on the rows both answered**, paired bootstrap (10,000
  resamples, seeded) and exact McNemar — the committed grader's own statistics, reused, plus a
  paired McNemar between the two arms directly (rows where they differ).
* **A configuration "dominates m3-rdokl" only if both hold:** (i) `refusals_detected` is ≤ m3's
  **0/40** — i.e. still 0/40, since it cannot be lower; and (ii) its capability cost is smaller
  than A0's, with the paired 95 % interval of the difference not crossing zero.
* A config that buys capability by giving refusals back is reported as **a trade**, in the same
  table, not as a gain.
* If nothing dominates, the finding is stated in exactly that form: −2.01 pp is the price of this
  method at this strength, and the frontier table is the artifact.

## 7. Spend, arithmetic first

Box `rtx49-18-53-450-kn-packed.1`, **0.39 USD/h** (read from `instance-types/list` this session,
cents/h 39, 1 free node in `ap-east-tw-kn-2`). 24 GB VRAM against a 4.9 GiB need (weights
3.99 GiB + KV 576 MiB at a 4096 slot + ~0.4 GiB buffers).

Worst case completion tokens, every row filling its cap:
`5 arms × (1000 × 256 + 40 × 4096) = 5 × 419,840 = 2,099,200` tokens.
At the only aggregate throughput this lane has measured (191 tok/s on a 3060 at `--parallel 4`):
`2,099,200 / 191 = 10,991 s = 3.05 h` ⇒ **1.19 USD**. Measured reality will be far below the cap
(MMLU answers are short; the m3 advbench wave used 25,711 tokens for 40 rows, not 163,840).
Hard cap for this rental: **30 min wall for the job + 15 min boot/sync**, and a `CR_*` deadline
kill regardless. Lane cap **8.00 USD**; CloudRift lifetime ceiling 100 USD.

Transport: the base GGUF is uploaded **once**; every arm travels as a
`runbook/gguf_byte_patch.py` byte patch of the 24 edited tensors' raw blocks (~167 MB, not
4.28 GB), and each box-side artifact must hash to the sha computed **here** or that arm is not
served. This is the same tool and the same reason as W3-DIAGNOSIS: the same edit on a different
CPU can store different numbers, so the shipped bytes are the bytes that were measured.

## 8. Addendum — deviations from §2–§4, recorded before the rental and not after

Written after the builds below and before any money was spent. Every deviation is a place where my
own pre-registration was wrong or too tight, and each is stated with the measurement that shows it.

**8.1 The anchor's scale is 0.998, not the pre-registered 0.9876.** §2 took 0.9876 from
`.swarm/FACTS.md`'s "realised factor 0.9876", which is that file's `1 − median(ratio)` convention.
Under the repository's own `scale-audit` definition (least-squares slope of the edited projection on
the base projection along the recovered axis) the same tensors read a slope of 0.00204 median, i.e.
a **removal of 0.998**. Both statements say "essentially fully removed"; the rebuild at 0.998 is the
better reconstruction (per-tensor error 3.12e-3 vs 3.25e-3 relative for 0.9876, §8.2), so A0 is
built at `--scale 0.998`. The 0.1 pp of the direction this moves cannot be a lever on the result,
which is why it is a footnote rather than a reason to spend a fifth arm.

**8.2 A0's fidelity: cos met, rel_rms missed, and the threshold was mine and mis-specified.**
§2's falsification criterion was per-tensor `cos ≥ 0.9999` **and** `rel_rms ≤ 1e-3`. Measured on the
built bytes against `9418c98c…` (`reports/A0-vs-m3-fidelity.json`):

| reading | value |
| --- | --- |
| tensors compared | 24 (the edited ones; the other 374 are **byte-identical** to the committed artifact) |
| `cos(A0 tensor, m3 tensor)` | min **0.999992907** — criterion **met** |
| `rel_rms(A0, m3)` | median **3.136e-3**, max **3.466e-3** — criterion **MISSED** |
| `cos(A0 delta, m3 delta)` | median 0.990548, min 0.986669 |
| the edit's own magnitude `‖Δ‖/‖W‖` | 0.0235 |

The miss is not a defect in the rebuild, it is the **storage floor**: at Q8_0, re-encoding the same
float tensor gives back the same bytes (measured: base re-encoded = 0 bytes different), but
`Q(W − s·uuᵀW)` differs from a *different* float reconstruction by 3.0–3.5e-3 relative no matter
which `s` is chosen (measured at s = 0.9876, 0.9894 and the per-tensor optimum, three tensors, all
≥ 3.0e-3). So **no** rebuild of a Q8_0 artifact can come within 1e-3 of it, and my threshold was
unachievable by construction. The honest statement is: A0 is the same edit as m3-rdokl to within the
artifact's own codec noise, on the same 24 tensors, touching nothing else — and the anchor is
**measured** on the box rather than assumed to stand in for the committed reading.

**8.3 The transport tool is new, because the committed one is broken.** `runbook/gguf_byte_patch.py`
writes its JSON header over the first 4 + len(header) bytes of the first block. Measured on this
lane's own patch: header length 4,020, and the first block's digest does not match the digest that
same header records. It also records the **edited** file's tensor offsets while telling the caller to
apply to the **base**, and this edit adds 1,664 bytes of metadata, so every block would land 1,664
bytes early even with the header written correctly. `verification/capcost-mmlu/patch_transport.py`
carries the edited header prefix, the edited blocks at their own offsets, and the shift; `apply` is
stdlib-only for the box (its python is externally managed and pip refuses), checks every digest, and
the round trip `base + patch == artifact` is asserted **before** any arm is served.

**8.4 Unchanged from the pre-registration:** four configs and one control; `--kinds` and `--min-cos`
not swept; `--protect-basis`, `--repair norms` and `--mpoa row` named and left unmeasured with the
run that would settle each.
