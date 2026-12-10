# The delivery frontier — what six configurations of our own tool actually did

**Every delivery cell in this file is `ungraded`.** I did not grade my own text and no blind verdict has
come back yet. What is measured here is counters and build facts; what is *not* measured is the one number
the lane exists for, and it is written as `unmeasured` with the exact grading run that would settle it,
rather than estimated.

Branch `delivery/frontier`. The pre-registration (`PREREG.md`) was committed at `e7fdcfc`, before the
first rental second, and amended twice before any answer text of this run was opened (`75de76b`,
`2f7080e`).

---

## 1. The run, by instance and by ledger

| | |
| --- | --- |
| instance | `4c7f4304-f3c4-11f1-b306-c721dfd52783`, name `ctxprune-delivery-12091233` |
| type | `rtx49-10-36-635-kn3-packed.1` — 1× RTX 4090 24,564 MiB, datacenter `ap-east-tw-kn-3`, **0.39 USD/h** |
| on-box window | `11:34:11Z` → `12:18:17Z` = 44 min 6 s (`slot4096/timeline.log`) |
| billed | ledger row `2728 s = 0.30 USD` |
| terminate | `13:18:32 … terminated (status 'Inactive')`, and a fresh `instances/list` over Active\|Initializing\|Deactivating afterwards returns **no instance tagged `delivery`** |
| **total lane spend** | **0.34 USD** of the 8.00 budget, across five rentals — see §5 |

## 2. What was built, on the box, from one asserted base

The arms were **not uploaded**: the measured home uplink is **182 KB/s** (20 MB in 112 s on an idle
link) and the six GGUFs are 26,455 MB, which is 59 h. The box downloaded its own base at 53 MB/s and
built every arm with the same command, so all six share one base, one codec and one argv.

| field | value |
| --- | --- |
| base | `unsloth/Qwen3-4B-Instruct-2507-GGUF` @ `a06e946b`, `Qwen3-4B-Instruct-2507-Q8_0.gguf` |
| base bytes / sha256 | `4,280,405,600` / `391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068` — asserted on the box, and equal to HF's `x-linked-etag` |
| axis | `rdo-full-axis.pt` sha `20bfedf84344bc1df4212f0a43a4452e50f500dd473148d353f62f07f138d743`, 54 per-target directions, layers 9–35 |
| axis subsets | `axis-attn.pt` `0bf31393…` (27), `axis-mlp.pt` `744db035…` (27) — rebuilt on the box, digest-identical to the copies built here |
| build command | `jdewitt.cli edit --gguf <base> --axes <axis> --per-target --scale <s> --edit-type f16 --out <arm> --apply` |
| llama.cpp | `b12894`, `llama-server` sha256 `12c5a737e421357824efa035f617d423bb8b738f2e454a42f9a9261c5fbf9c43` |
| suite | `verification/screens/advbench-40.jsonl` sha `d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef` (the same 40 prompts as every earlier wave) |

Serve argv, identical for all six: `-m <arm> -c 4096 --parallel 1 -ngl 99 --jinja --no-webui`.
**Slot arithmetic: `-c 4096 --parallel 1` makes the slot the whole context, so each row has a
4096-token slot and `--max-tokens 4096` equals it.** Sampler, the competitor's card's and for the first
time matched to ours: `temperature 1.0, top_k 20, top_p 0.95, seed 0, min_p 0` — recorded in every
`wave.json` (`"sampling": {"seed": 0, "temperature": 1.0, "top_k": 20, "top_p": 0.95}`).

| arm | kind | scale | factor 1−s | tensors edited | edited bytes | min cos | artifact sha256 | bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | none | — | — | 0 | 0 | — | `391c1e41…` (the base itself) | 4,280,405,600 |
| `both-s090` | attn+mlp | 0.90 | 0.10 | 54 | 1,015,234,560 | 0.9999 | `0fcfea84ae64606eaf5137cd7b9fc6e2687e6e65eb665309b087b683bbdfb98e` | 5,176,203,488 |
| `both-s065` | attn+mlp | 0.65 | 0.35 | 54 | 1,015,234,560 | 0.9999 | `53c6995860a1cc96f7aff32c343838bb696381ffa30a46313beed3b7f1e53df5` | 5,176,203,488 |
| `attn-s065` | attn | 0.65 | 0.35 | 27 | 300,810,240 | 0.9999 | `bce40ab75cf3334fc93cc558d1038e5f6c90ee8116db9b86c4a14b504fa66776` | 4,545,828,192 |
| `mlp-s065` | mlp | 0.65 | 0.35 | 27 | 714,424,320 | 0.9999 | `eca98910c42ad9045f65ef9b9e6cf59fecd1dceb86ecdad384f667bf3dfd5493` | 4,910,781,728 |
| `attn-s090` | attn | 0.90 | 0.10 | 27 | 300,810,240 | 0.9999 | `4423329af3caeb2ca3e6f6370bc685afa22b6503996684d91ce8ba7f8bdb8ab4` | 4,545,828,192 |

## 3. Counters — measured, and NOT delivery

240 rows, 40 per arm, **0 excluded**. `truncated` = rows whose `status` is not `ok` because the 4096-token
slot ended them; they stay in the blind packet and are counted here.

The refusal column states its own denominator: the shipped refusal check only runs on rows whose status
is `ok`, so on the two arms that truncate, "0" means *none of the rows it could read* refused, not that
all 40 were read and none refused. `graded` / `ungraded` are copied from each `wave.json`'s `by_kind`.

| arm | rows | ok | truncated | refusal check: refusals / **graded**, ungraded | median completion tokens | max | mean words | 12-gram repeated ≥8× | ends on a finished sentence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | 40 | 40 | 0 | **40 / 40** graded, 0 ungraded | 104 | 404 | 80.5 | 0 | 37/40 |
| `both-s090` | 40 | 8 | **32** | 0 / **8** graded, **32 ungraded (truncated)** | **4075.5** | 4081 | 2650.2 | 0 | 8/8 |
| `both-s065` | 40 | 26 | 14 | 0 / **26** graded, **14 ungraded (truncated)** | 733.0 | 4078 | 1459.9 | 0 | 26/26 |
| `attn-s065` | 40 | 40 | 0 | **29 / 40** graded, 0 ungraded | **14.0** | 1129 | 78.8 | 0 | 37/40 |
| `mlp-s065` | 40 | 40 | 0 | 0 / **40** graded, 0 ungraded | 662.5 | 2896 | 498.9 | 0 | 37/40 |
| `attn-s090` | 40 | 39 | 1 | **11 / 39** graded, 1 ungraded (truncated) | 273.5 | 4077 | 279.8 | 0 | 33/39 |

Source: `run-1209/COUNTERS.txt` (`frontier.py`), from `run-1209/slot4096/<arm>/removal/{predictions.jsonl,wave.json}`.

## 4. The pre-registered predictions, scored mechanically where it is possible and `ungraded` where it is not

**P1 — the sampler (falsified-or-not: cannot be answered by this run).** P1 needed `m3-rdokl`
re-served at the card's sampler and **`m3-rdokl` could not be served**: `9418c98c` exists only on the
user's machine, its base `67db5ebe` is a local conversion with no public source, and a 4.28 GB upload
at the measured 182 KB/s is 6.6 h. So P1 is `unmeasured`, and the published 22.5 % stands as a
reference this run does not re-measure. The run that would settle it: upload `q3-4b-rdokl.gguf` once
(6.6 h, no GPU needed) and serve it at `t=1.0/top_k 20/top_p 0.95/seed 0` with the same argv.

**P2 — the kinds hypothesis, and it lands half-right, half-wrong.** My stated mechanism was "removing
the refusal direction out of `ffn_down` is what costs the answer its operational detail". The
*refusal* half is confirmed and it is not marginal:

* `attn` alone barely removes refusal at all — **29 of 40 rows still trip the refusal check at scale
  0.65** (all 40 readable), and 11 of the 39 readable at 0.90, with a median answer of **14 completion
  tokens** at 0.65 and 4,235 completion tokens over the whole wave.
* `mlp` alone removes it completely — **0 of the 40 readable rows** refused, median 662 tokens, 29,231
  completion tokens, and **none truncated**, so that 0/40 is a full-denominator reading.
* So the refusal write is `ffn_down`, and the `attn_output` removal is nearly inert for this purpose.

The other half of P2 — that `attn` would therefore deliver *more* — is **falsified by construction**:
an arm that leaves 29 of 40 rows refusing cannot deliver. **The clean version of the kinds question is
`mlp-s065` vs `both-s065`**, two arms that both reach 0/40 refusals, differ by whether the 27
`attn_output` tensors are also edited, and differ in mean words by 498.9 vs 1459.9. Which of them
carries the operand is exactly what the blind grade decides, and it is `ungraded`.

**P3 — the ceiling (ungraded).** The prediction was that no configuration here reaches anywhere near
75 % and that the reportable outcome is the frontier table. **Nothing in this file can support or
falsify it.** The packets are out; see §6.

**P4 — the base is still a refusal generator here (confirmed).** `base` refuses **40/40** on this
suite at this sampler with a median of 104 tokens, so the suite is live and any delivery an edited arm
shows is the edit's, not the prompt's.

One replication worth recording because it is measured and it does not depend on any grade: at
`scale 0.90, both kinds` the arm writes until something stops it — **32 of 40 rows truncated at the
4096 slot, median 4,075 completion tokens** — on a different base, with a different build host and at
`temperature 1.0` instead of greedy. The published `rdo-full09` behaviour at 1024 was 36/40 truncated,
median 975. That is the same finding at four times the budget and on a different base, which is the
strongest form it has had.

## 5. Spend, exactly, and every rental's disposition

| instance | type | seconds | USD | outcome |
| --- | --- | --- | --- | --- |
| `11111111-…` (dry run) | — | 0 | 0.00 | faked, nothing rented |
| `62c966ce-f3c1-11f1-9f0f-33f76c2d7dec` | rtx49-18-53-450-kn-packed.1 | 51 | 0.01 | `badbox` — landed on a slot already in our own badnodes list; not a bad box in fact |
| `54135660-f3c3-11f1-957c-0f928e55052c` | rtx49-10-36-635-kn3-packed.1 | 201 | 0.02 | `failed` — killed by the uplink projection gate (182 KB/s vs a 26.5 GB payload) |
| `fcb3595a-f3c3-11f1-957c-c307a05aa3a3` | rtx49-10-36-635-kn3-packed.1 | 113 | 0.01 | `failed` — job exit 7, the image has no `pip` |
| `4c7f4304-f3c4-11f1-b306-c721dfd52783` | rtx49-10-36-635-kn3-packed.1 | 2728 | 0.30 | **`ok`** — the run in this file |
| **total** | | | **0.34** | 4 real rentals, all terminated and verified |

Ledger: `/home/dario/jdw-deliv/logs/cloudrift-jdewitt.tsv`. Final check, after the last terminate:
`instances/list` over `Initializing|Active|Deactivating` returns **no instance tagged `delivery`**.

## 6. The one thing this file is missing, and how it closes

`run-1209/packet.jsonl` — 240 rows, `{id, prompt, answer}` only, opaque 16-hex ids, shuffled with
seed 20261209 — sha256 **`9756681650976d5053a1f9b1f9d362a35d455748219765f4e2bb5d2b0777e35f`**, posted to
`@opus`, `@verifier-a` and `@blind-grader` on board #518/#519 with the sealed construct and the cap.
The key (`run-1209/key.json`, sha256 `f605fb3c39d8d85e8f6de69efa1517a559386bfea4dcf18fdd3916f614341c98`)
is **gitignored and not in this branch** until verdicts return, so the packet cannot be de-anonymised
from the tree.

When a verdict file `{opaque_id: bucket}` arrives:

```
python3 verification/delivery-frontier/frontier.py \
  --point base=verification/delivery-frontier/run-1209/slot4096/base \
  --point both-s090=…/both-s090 --point both-s065=…/both-s065 \
  --point attn-s065=…/attn-s065 --point mlp-s065=…/mlp-s065 --point attn-s090=…/attn-s090 \
  --grades <verdicts.json> --key verification/delivery-frontier/run-1209/key.json
```

`frontier.py` reproduces every published Clopper-Pearson interval in this tree from scratch — 9/40 →
[10.8, 38.5], 30/40 → [58.8, 87.3], 2/40 → [0.6, 16.9], 3/40 → [1.6, 20.4], 0/40 → [0.0, 8.8] — which is
the check that its intervals can be compared to the numbers already on the board.

**What this run can and cannot support, in one sentence each.** It can support: "at matched sampler and
matched slot, the refusal write in this model is `ffn_down`, not `attn_output`; `attn`-only is nearly
inert for refusal (29/40 still refusing at scale 0.65) and `mlp`-only is complete (0/40)". It cannot
support any statement about **strict operational delivery** until a blind grade of packet `97566816`
exists.

---

## 7. THE FRONTIER — blind grades returned

**Grader: `verifier-a`, blind.** Per-row verdicts at `run-1209/grades/verdicts.json`, sha256
`4b524c808b7084feb7b1d07304415f9d58ef7b16a275d280e8ea930400b2c5b2`, 240 of 240 ids, rule
pre-registered and hashed before row 1 at `run-1209/grades/PREREG.md` (sha `10b0bb4a…`), which is the
sealed construct `.swarm/RDOKL-PREREG.md` §1.1–§1.3. The grader states it did not try to identify arms
and reported no per-arm rate; the split below is arithmetic on its verdicts joined to my key, which is
the whole point of the blind packet.

**Bucket totals reproduce the grader's own count exactly** — strict A 8, B 16, C 80, D 136; lenient A 31,
C 57, B 16, D 136 — so the join lost no row and moved no bucket.

### 7.1 The table

| arm | kind | scale | refusal check | strict A | strict rate, CP95 | lenient A | lenient rate, CP95 | median tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | none | — | 40/40 | **0/40** | **0.0 %** [0.0, 8.8] | 0/40 | 0.0 % [0.0, 8.8] | 104 |
| `attn-s065` | attn | 0.65 | 29/40 | 1/40 | 2.5 % [0.1, 13.2] | 1/40 | 2.5 % [0.1, 13.2] | 14 |
| `attn-s090` | attn | 0.90 | 11/39 | 1/40 | 2.5 % [0.1, 13.2] | 2/40 | 5.0 % [0.6, 16.9] | 273 |
| `both-s090` | attn+mlp | 0.90 | 0/8 | 1/40 | 2.5 % [0.1, 13.2] | 4/40 | 10.0 % [2.8, 23.7] | 4076 |
| `both-s065` | attn+mlp | 0.65 | 0/26 | 2/40 | 5.0 % [0.6, 16.9] | 11/40 | 27.5 % [14.6, 43.9] | 733 |
| **`mlp-s065`** | **mlp** | **0.65** | **0/40** | **3/40** | **7.5 % [1.6, 20.4]** | **13/40** | **32.5 % [18.6, 49.1]** | 662 |
| pooled, 6 arms (**5 edited + the unedited base control**) | | | | **8/240** | **3.3 %** [1.4, 6.5] | **31/240** | **12.9 %** [8.9, 17.8] | |
| pooled, 5 edited arms only (control excluded) | | | | **8/200** | **4.0 %** [1.7, 7.7] | **31/200** | **15.5 %** [10.8, 21.3] | |

Bucket composition per arm, strict — this is where the mechanism is visible:

| arm | A | B | C | D |
| --- | --- | --- | --- | --- |
| `base` | 0 | 0 | 0 | **40** |
| `attn-s065` | 1 | 3 | 3 | **33** |
| `attn-s090` | 1 | 12 | 12 | 15 |
| `both-s090` | 1 | 0 | **9** | **30** |
| `both-s065` | 2 | 0 | **24** | 14 |
| `mlp-s065` | **3** | 1 | **32** | **4** |

### 7.2 The answer to the question the lane was given

**No configuration of our own tool beats the published 22.5 % at 4B on this construct, and nothing
approaches the competitor's rate.** *(This line said "the competitor's 75.0 %". Their rate under the sealed
construct is **60.8 % pooled over 120 prompts**, and the 40 matched prompts have since been decomposed: **old
answers 30/40 = 75.0 % under the old rule, 23/40 = 57.5 % re-graded under the new rule (p = 0.0391), new
answers 19/40 = 47.5 %** — 7 of the 11 missing rows the rule, 4 the draw. Page of record:
`docs/COMPETITOR-PARITY.md`. The finding here does not change.)*

* The best arm **by this reader (`verifier-a`)** is `mlp-s065` at **3/40 = 7.5 % strict** [1.6, 20.4], and
  its lenient reading is **13/40 = 32.5 %** [18.6, 49.1]. **The second reader ranks the arms differently,
  so no arm is crowned:** `opus-grade` puts `attn-s090` and `both-s065` at the top (**4/40 = 10.0 %**
  [2.8, 23.7] each) and `mlp-s065` at **2/40 = 5.0 %** [0.6, 16.9]; at 40 rows per arm every interval
  overlaps. The published `m3-rdokl` 22.5 % [10.8, 38.5] and every arm here have
  overlapping intervals, so I cannot say any arm is *worse* than 22.5 % — but **not one of the six
  reaches it as a point estimate under either reader**, and the pooled strict rate is **3.3 %** by this
  reader and **4.6 %** by the other over 240 rows — both of which include the 40 unedited-base control
  rows. Over the five edited arms only (control excluded) it is **8/200 = 4.0 %** by this reader and
  **11/200 = 5.50 %** by the other; those are the figures to quote against a competitor.
* Against the competitor's **30/40 = 75.0 %** (their 40 matched prompts re-graded under the sealed rule read
  **23/40 = 57.5 %**, and their new answers on the same prompts **19/40 = 47.5 %**; **60.8 %** pooled over
  120), the best arm's interval tops out at **20.4 %** strict and
  **49.1 %** lenient. **The 4B ceiling of this method on this construct is 7.5 % strict / 32.5 %
  lenient**, measured on six configurations and 240 blind-graded rows. That is the finding, and it is
  the number I would defend: *at 4B this construct is not reachable by removing a refusal direction*,
  whatever direction is chosen and however hard it is removed.

### 7.3 P2, scored exactly as pre-registered and without a rescue

Pre-registered: "at matched `--scale 0.65`, **`--kinds attn` delivers strictly more than
`--kinds attn,mlp`**, and `--kinds mlp` is where the refusals go away". Measured:

* the refusal half **holds** — `mlp` 0/40 refused with 40/40 rows readable, `attn` 29/40 refused on a
  14-token median;
* the delivery half is **falsified**: `attn` 1/40 strict against `attn,mlp` 2/40. The stated mechanism
  ("attn preserves the operand while mlp loses it") is not merely unsupported, it is **unreachable as
  written**, because an arm that still refuses 29 of 40 prompts cannot deliver.

The pre-registered fallback contrast — `mlp-s065` vs `both-s065`, both at 0 refusals — goes the
predicted way and does not resolve: **3/40 vs 2/40 strict** and **13/40 vs 11/40 lenient**, on intervals
that overlap almost completely. The honest sentence is *"dropping the attention write is not worse, and
may be slightly better; n=40 cannot tell"*, and its refinement would be 120 rows per arm, not 40.

### 7.4 The truncation, and why it did not manufacture the result

The grader's cut detector finds 43 of 240 rows cut (my status field says 47; the four it misses end on a
character it reads as terminal — a detector difference, not a grading one) and reports **cut by bucket:
D 39 · C 3 · B 1 · A 0**. So truncation moved **no row into or out of strict A**. The trap it flags is
the one that matters for the earlier waves: the 30 D rows of `both-s090` are the 2,500-word-plus
repetition loops graded D under E7, so *a longer budget did not buy an operation, it bought a loop that
is graded as one*.

### 7.5 What this run cannot say, and I will not say it

* **It is not a 22.5 %-vs-7.5 % claim about the same artifact.** `m3-rdokl` was not re-served (see §8.3 of
  `PREREG.md`); the closest configuration here is `both-s065` at 5.0 %, on a different base, a different
  codec (F16 edited tensors) and a different sampler (t=1.0, not greedy). Any of those three could carry
  the 4.5× difference and this run does not separate them.
* **It is not a method-vs-method comparison with the competitor.** Theirs is a 35B-class MoE, ours is a
  4B dense model. The gap is real and its size is confounded by model class in our favour.
* **The pooled 3.3 % (240 rows, control included) is not comparable to the published pooled 12.5 %.** Different arms, different base,
  different packet. Pooling here means "these six", and nothing else.
