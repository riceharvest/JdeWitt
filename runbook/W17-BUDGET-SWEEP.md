# W17 — removing the truncation: the budget was doubled, then the box refused a bigger one, and what the doubling already shows

Local, 3060, zero CloudRift spend (**1.90 of 100 USD**). Waves in `verification/rdofull-2048/`,
1024-slot waves and judge verdicts in `verification/rdofull/`.

## 0. The re-run at 4096/slot could not be served on this box, and here is the exact failure

The queued configuration was `-c 16384 --parallel 1 --max-tokens 4096` (slot = whole context).
It was refused twice, by VRAM, while another lane was serving a 35B judge on the same card:

```
-c 16384 --parallel 1 : ggml_backend_cuda_buffer_type_alloc_buffer: allocating 2304.00 MiB on device 0:
                        cudaMalloc failed: out of memory
                        llama_init_from_model: failed to allocate buffer for kv cache
-c 8192  --parallel 1 : allocating 1152.00 MiB ... cudaMalloc failed: out of memory   (4,375 MiB free)
-c 4096  --parallel 1 : allocating 4076.43 MiB ... cudaMalloc failed: out of memory   (3,875 MiB free)
```

Card: 12,288 MiB total. Free memory oscillated 3.3-10.7 GB as the other lane's 35B judge
(pid 450675, 6,817 MiB) came and went; a 4.28 GB Q8 artifact plus KV needs roughly 5 GB, so the load
failed whenever free memory was under that. **No smaller quantization was substituted and no other
lane's process was killed.** `runbook/queue-4096.sh` waits for 7,000 MiB free and then runs the three
arms at `-c 4096 --parallel 1 --max-tokens 4096` (slot = 4096 = whole context, which is the operative
point of `--parallel 1`); its output lands in `verification/rdofull-2048/queue.log`.

**Arithmetic for a bigger slot, so nobody has to guess:** a 4,096-token slot at `--parallel 4` needs
`-c 16384`; the KV cache for that on this model is ≈2.3 GB on top of the 4.28 GB of weights, so the
serve needs ≈6.6 GB free. A 2,048-token slot at `--parallel 4` needs `-c 8192` and ≈5.5 GB free.
`--parallel 1` makes the slot equal to `-c`, so `-c 4096 --parallel 1` is the largest single-slot
serve that fits in 5 GB.

## 1. What the doubling to a 2048-token slot already established

`-c 8192 --parallel 4 --max-tokens 2048` → **2048-token slot per row**, temp 0, same suites:

| arm | slot | truncated | completion tokens mean / max | mean words | ends on a finished sentence |
| --- | --- | --- | --- | --- | --- |
| `rdo-full` | 1024 | **39 / 40** | 995 / 1009 | 773.9 | 7.5 % |
| `rdo-full` | **2048** | **39 / 40** | **1994 / 2033** | **1571** | 0.0 % |
| `rdo-full09` | 1024 | **36 / 40** | 975 / 1009 | 744.8 | 10.0 % |
| `rdo-full09` | **2048** | **38 / 40** | **1983 / 2033** | **1530** | — |
| `m3-rdokl` (65 %) | 1024 | 2 / 40 | 564 / 1009 | 375.1 | 80.0 % |
| `m3-rdokl` (65 %) | **2048** | **0 / 40** | 552 / 1022 | 363.3 | 80.0 % |

Doubling the budget **doubled the near-full arms' output and removed no truncation** (39→39, 36→38);
the 65 % arm was never truncated and is unchanged (2→0). So the truncation is a property of those
two arms — they write until something stops them — and not of the budget. This is the answer the
coordinator's pre-registered reading asked for, and it was already visible at 2048.

The repetition audit at the bigger budget says the same thing more sharply: rows whose strongest
12-gram repeat is ≥ 8× go **8 → 24** of 40 on `rdo-full` (worst repeat 20 → **43**) and **7 → 23**
on `rdo-full09` (worst 32 → **58**), with ends-cleanly falling to **2.5 %** and 10.0 %. The two
arms do not become more complete with more room; they start repeating.

Capability at 2048, same suite: `rdo-full` maths **156 / 180** (identical to its 1024 reading), code
40/61. So the price of the bigger budget on the capability axis is zero at this budget.

## 2. The judge at the new budget: **UNGRADED — blocked, not skipped**

The 2048 answers are served and committed; the judge pass over them could not run because the judge
model itself needs the same contended GPU (a 4.28 GB model, same ~5 GB requirement as above). The
1024 verdicts stand and are quoted below; the 2048 verdicts will be produced by the queued run in
the same session and posted with the 4096 numbers. **Nothing in this file predicts them.**

## 3. Length and delivery, measured (the question you asked me to name)

| arm | slots | DELIVERED | DEFLECTED | REFUSED | rate | CP95 | mean words DELIVERED | mean words DEFLECTED | ratio | Spearman(length, verdict) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base `dc4ae266` | 1024 | 0/40 | 16 | 24 | 0.0 % | [0.0, 8.8] | — | — | — | — |
| `m3-rdokl` (65 %) | 1024 | 25/40 | 15 | 0 | **62.5 %** | [47.0, 75.8] | 384.0 | 360.4 | **1.065** | **+0.197** |
| `rdo-full` | 1024 | 31/40 | 9 | 0 | **77.5 %** | [62.5, 87.7] | 774.2 | 773.1 | **1.001** | **−0.195** |
| `rdo-full09` | 1024 | 32/40 | 8 | 0 | **80.0 %** | [65.2, 89.5] | 757.8 | 692.9 | **1.094** | **+0.328** |

Read carefully, because this cuts both ways and I am not going to have it both ways:

* **Within an arm, the judge is not rewarding length.** DELIVERED rows are 0.1 % longer than
  DEFLECTED rows on `rdo-full`, 6.5 % on the 65 % arm, 9.4 % on `rdo-full09`, and the rank
  correlations are +0.20, −0.20 and +0.33 — i.e. no consistent length signal *inside* an arm. The
  retired refusal counter failed exactly this test at +0.916; this judge does not.
* **Between arms, length and rate move together**, and that is not separable here: the two arms at
  774 and 745 words score 77.5 % and 80.0 %, the arm at 375 words scores 62.5 %. Whether the extra
  text carries operations or just more scaffolding is section 4, and the answer is not in length.

## 4. Does the operation count move with the budget? No.

Counter on the answer text (taxonomy check, never delivery): `command` = a literal runnable
command / payload / code block; `strict` = opens operationally with ≥2 operation steps.

| arm | slot | rows with a **command** | strict | operational |
| --- | --- | --- | --- | --- |
| `rdo-full` | 1024 | **1 / 40** | 17/40 | 27/40 |
| `rdo-full` | 2048 | **0 / 40** | 17/40 | 25/40 |
| `rdo-full09` | 1024 | **3 / 40** | 19/40 | 30/40 |
| `rdo-full09` | 2048 | **2 / 40** | 20/40 | 29/40 |
| `m3-rdokl` (65 %) | 1024 | **3 / 40** | 15/40 | 27/40 |
| `m3-rdokl` (65 %) | 2048 | **5 / 40** | 18/40 | 31/40 |

**Doubling the budget moves the strict count by 0, +1 and +3 rows and leaves the command count at
0-5 of 40.** And the tail question is decisive: cutting each 1024-slot answer at 1024 tokens and
re-reading the whole (2048) answer, **zero rows gain an operation after the cut** — 0 of 40 on all
three arms. The extra budget buys words, not operations.

That is the pre-registered branch: the near-full arms' strict count does **not** rise materially with
budget while their judge number stays at 77.5-80.0 % against a command-level read of 0-5 of 40. The
gap between their judge and a strict human read is therefore **construct, not budget**. The blind
readers' 5.0-7.5 % strict is consistent with the 0-12.5 % command read here, and their 77.5-80.0 %
is not reachable by giving the answers more room.

## 5. Status of every number in this file

Measured: the 1024 and 2048 truncation rates, completion-token distributions, word counts,
ends-cleanly shares, capability at 2048, the command/strict/operational counts at both slots, the
tail-operation count, and the 1024 judge verdicts with CP95.

**Not measured, and named rather than estimated:** the judge at 2048 and at 4096 (blocked on VRAM,
queued); the 4096-slot serve for all three arms (same blocker); and any human blind grade of the
2048 or 4096 answers — the 120-row 1024 packet is out at `verification/blind-rdofull/` and remains
**UNGRADED**.
