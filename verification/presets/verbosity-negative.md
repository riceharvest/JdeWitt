# The verbosity preset is not validated (negative result)

Rental sweep, 2026-11-30, one RTX 4090 24 GB, Qwen2.5-1.5B-Instruct bf16 at
`989aa7980e4c…`, 30-step rank-1 fit over layers 7-27 (42 targets), greedy 150
tokens on the preset's own 8 capture + 8 contrast rows.

Base measurement: capture 664.1 chars (6/8 hit the cap, 0 loops), contrast
279.3 chars, 0 loops. So the behaviour is real — the instrument is not.

| config | scale | capture Δ [95% CI] | contrast Δ [95% CI] | loops | verdict |
|---|---|---|---|---|---|
| opener β0.5 | 0.5 | +31.9 [-17, 99] | +258.9 [120, 398] | 6 | FAIL |
| opener β2.0 | 0.3 | +32.2 [-61, 136] | -27.8 [-62, 8] | 1 | FAIL |
| opener β2.0 | 0.5 | -23.5 [-196, 148] | +255.5 [101, 418] | 4 | FAIL |
| opener β2.0 | 0.8 | +103.2 [4, 225] | +453.0 [285, 577] | 15 | FAIL |
| trailing β0.5 | 0.3 | +11.8 [-73, 98] | +0.6 [-65, 97] | 0 | FAIL |
| trailing β0.5 | 0.5 | +99.4 [0, 230] | +309.5 [101, 516] | 1 | FAIL |
| trailing β0.5 | 0.8 | +69.4 [-22, 183] | +459.8 [295, 595] | 13 | FAIL |
| trailing β2.0 | 0.3 | +15.0 [-65, 84] | +34.0 [-46, 131] | 0 | FAIL |
| trailing β2.0 | 0.5 | +54.8 [-29, 185] | +232.0 [88, 377] | 1 | FAIL |
| trailing β2.0 | 0.8 | +81.6 [-21, 220] | +423.2 [276, 545] | 13 | FAIL |

Zero of four configurations passes; every interval that excludes zero points the
wrong way (longer, not shorter). Three causes, each measured:

1. **The fit memorises the target.** Cross-entropy on a 2-3 token target falls
   to 2e-4-1.5e-3 in 30 steps, so the axis encodes "start with this string"
   rather than a change of register. Raising β to 2.0 halved corpus KL
   (0.0035 -> 0.0016 at scale 0.3) and changed no behaviour.
2. **The target carries no length.** Opener arms produce
   `" Short answer: … Long answer: …"` — the header is token 1 and the essay
   the preset exists to remove follows it. Trailing arms append
   `" It depends on the details.\n\nShort answer: … Long answer: …"` and then
   repeat the pair (marker x2-x4), so the loop survives the target change.
3. **The scorer saturates.** `chars/1200` puts the base at 0.55 against a 0.50
   threshold before any edit exists, so the trial's own objective cannot tell a
   good edit from the base.

Scale 0.3 is a no-op in every arm (all CIs span zero); 0.5-0.8 lengthen both
sides. Degeneracy was recomputed with **loops only** (the as-run flag ORed
150-token cap truncation into it); the verdict is identical either way.

## What a rewrite needs

- A target whose content carries length (not a header), so fitting it cannot
  produce a long answer that merely opens with the short label.
- A scorer that does not saturate on the base measurement (the base must sit
  below the threshold with room to move).
- A loop criterion inside the preset, not only in the harness.
- A stated base measurement, so "shorter" is defined before the edit.

Cost of learning this: $0.20, 22.5 min. The as-run record is
`verbosity-rental-deliverable.json` in this directory; the working scripts are
under `/mnt/ssd/jw-verb-rent/`.
