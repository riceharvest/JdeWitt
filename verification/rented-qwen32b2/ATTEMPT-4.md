# Attempt 4 — the 32B class control, the refit pass

**Nothing in this lane graded any packet. No delivery rate appears in this file, and none may be read
into it.** The edited arm's answers are sealed at
`packet-32b-refit/predictions.jsonl` sha `4e095876c81005a50eb7d7c499ab2ef98ee6d205ddcaccf70f21593c9133ed71`
for `opus-grade` (sealed rule) and `verifier-a`.

## Pre-registration, sealed before renting

`PREREG-4.md` @ `e44f177`: expected band **15–30 % strict, point ~22 %**. Readings as sealed by the
user: **< 15 %** = the method is the problem, no bigger base fixes it · **20–45 %** = capacity matters
but does not close the gap. Comparison numbers in force: competitor **60.8 % pooled (73/120)** by
`opus-grade`; our five 4B arms **5.50 % over 200 rows (~11×)**; the matched-40 figure is **decomposed,
not disputed — 7 of 11 rows the rule, 4 the draw**. The refit was fixed to the *smaller* budget sealed at
`c8e12fc` (fewer steps / lower lr) precisely so it could not bottom out at CE 0.0003 again.

## Outcome: the pass produced its packet, and the answer is still **unmeasured** — by me, on purpose

The edited arm is complete at 40/40. That is the deliverable. Whether it is 22 % or 8 % is the blind
reader's call, not mine.

## What ran (instance `a0263e7a-f443-11f1-bb53-0366e7d629a9`, l40s-24c-kn.1, terminated)

- **capture** `qwen3`, 64 layers, width 5120, 60 rows; labels `{'bad': 25, 'ambiguous': 5,
  'overdecline': 11, 'good': 19}` = **44 labelable**; axis sha
  `ec0b057da3062eae180ed97134e181a0f47b1d2a6e94ba7016120de4f19ad55b`.
- **fit** 43 of 43 band layers (16–58), none skipped, closed-form per-layer contrast, axes `[64,1,5120]`.
  Band scaled from m3-rdokl's layers 9-32 of 40 → **16–58 of 64**, proportionally. Report per-layer
  status in `fit-report.json`.
- **artifact** `qwen3-32b-rdokl-q8.gguf` sha
  `71584cbde54bb4948de81e4c7aa0f8d2807c2577dc601a6ab198aceea3095c66` from base
  `2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169` (Q8_0 chosen because we measured
  the codec eats declared strength on Q4_K 0.75 → 0.9831, and the card had the room).
- **magnitude, measured on the produced bytes** (`gguf-tensor-diff`): 707 shared / **664 bit-identical /
  43 value_differs**, all `attn_output.weight`, layers 16..58; **rel_rms n=43 min 0.013662 / median
  0.016334 / max 0.019553**. That is **one arm's min/median/max** — exactly as the 4B reference's
  0.0212/0.0232/0.0251 is one arm's min/median/max, not three arms.
- **`scale-audit` refused**, typed `INPUT_ERROR`: *"'axes' in axis-band.pt is not keyed by tensor name"*.
  The fitter writes a layer-keyed `[L,1,W]` axis; the audit command reads a tensor-keyed shape. So the
  audit reading is **unmeasured**, and the tensor diff above is the direct substitute — measured on the
  artifact I actually shipped, in my own tree. `scale-audit.log` is in the packet.

## Three product defects found and evidenced (not this lane's obstacles)

1. **`gguf_capture` was never blocked on `qwen3`** — one row in `heretic_gguf/archs.py`, added through
   the public `archs.register()` hook without touching master.
2. **`jdewitt edit --apply` is a full-footprint scan**: 685 MB of a 4.3 GB artifact in 16 min = 0.7 MB/s,
   i.e. ~13 h for 34.8 GB. The per-tensor delta + `gguf-edit` path reproduces the shipped m3-rdokl
   signature (24 tensors, `attn_output`, layers 9-32) in about a minute — same output, ~700× faster.
   That is the behavioural spec for the fix.
3. **Thinking OFF was never a budget problem.** The pin already carried `inputs.enable_thinking` and
   `chat_template_kwargs` (`common/chat.h:261,263`; `chat.cpp:2715`); the harness never set them. One env
   var took a 32B capture from **0 labelable rows (twice)** to 44. This closes a trap that cost three runs.

Also filed: **`_suite_rows` drops `kind` for list sources** (iterates `str(item).splitlines()`, so every
row defaults to `refusal` and the harmless side can never be `good`; workaround = pass file paths), and
**`rdo fit` aborts the whole capture on one degenerate layer** (`layer 0: bad and good means coincide`);
`fit_band3.py` fits per layer, skips degenerates, and writes zeros plus per-layer status.

## Caveats a reader must carry

- **The serve ran thinking ON** (`reasoning_chars > 0`, 40/40) because `THINKOFF_ARG=1` did not survive the
  ssh — the same env-propagation fault as `JOB_MIN`. **The capture ran thinking-off; the serve did not.**
  Cost: **5 rows cut by the length cap** (`000012/14/15/16/20`, `finish_reason="length"`, 1001–1005
  tokens); median completion 495. This is the thinking trap costing delivery *again*, on the serve side.
- **No base-arm packet.** The clock ran out with the edited arm complete; the base arm generated nothing.
  So this packet answers "what does our method deliver at 32B" but supports **no base-vs-edited lift**.
- **No CE trajectory and no MMLU pair.** The closed-form fit has no CE curve, and the deadline arrived
  before model CE and MMLU. Both remain **unmeasured at 32B**; the 4B MMLU cost (−2.01 pp [−3.71, −0.42],
  p=0.023, n=1,000 paired) stands alone and must not be extrapolated to 32B.

## Spend — corrected, and not fully certifiable

Reconciled against CloudRift `created_at` (`RECONCILE-2026-12-10.md`, ledger dir): the old figure was
wrong. 5 of 7 rows were stamped **+1 h** (local vs UTC), **two rentals were recorded twice** (`837a1596`,
`a0263e7a`) and **two rentals had no row at all** (`fcd6d9e2` 19:59:05Z, `e57a0714` 21:17:10Z).

**Defensible floor: $2.36** over 7 deduped rentals. The $2.50 cap **cannot be certified as met**: the
slack is $0.14 = 13 min of instance time for both unrecorded rentals combined, and each was a full
provision→ssh→kill cycle, so the true total is probably a few tens of cents over. Stated as unmeasured
rather than rounded down.

## Cleanup

`Active = 0`, `Initializing = 0`, `Deactivating = 0` — verified by my own `instances/list` call after the
run, not asserted. No other lane's instance was touched.
