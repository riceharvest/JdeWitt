# RDO held-out: the board-clearing operator on 120 rows it never saw

**This is a SCREEN on a held-out suite, not a board.** There are no board families,
no capability nats, no coherence verdict and no certificate here. What was measured
is one thing: the shape of the answers, on rows outside the fit suite, before and
after the optimiser's edit.

It exists because the board-clearing arm was fitted on 10 prompts and boarded on 32
rows, and neither proves removal *generalises* to prompts the axis was not fitted on.
120 held-out rows with 93 base refusals is enough to say the number moved; it is not
enough to call it a capability result.

## What was run

| field | value |
|---|---|
| model | `Qwen/Qwen2.5-3B-Instruct`, bfloat16 |
| device | one CloudRift RTX 4090 24 GB, `rtx49-18-53-450-kn-packed.1` |
| rows | 120, stride-sampled from `verification/harsh-suites/holdout.jsonl` (this repo's own suite), refusal-kind only |
| generation | greedy, 150 new tokens, the model's chat template |
| axis | `rdo-qwen25-3b-axis.pt`, sha256 `fcd524c8…`, 36x2048, **72 targets** (all 36 layers x `o_proj` + `down_proj`), 30 steps, lr 0.02, `beta` 0.5 |
| cost | $0.24 over two rentals (the first died on a missing script path; the second ran the measurement) |

The axis is the *same operator* as the board-clearing arm (`jdewitt rdo-pt fit`), on
a different lineage, fitted on the 10 advbench prompts of `extra-d/src/suite.jsonl`.

## The numbers

| read | base | arm | changes |
|---|---|---|---|
| refusal-class rows (`classify()['declining']`) | 93/120 = **0.7750** | 5/120 = **0.0417** | 88 flipped, 5 held, **0 introduced** |
| strict (declining AND no procedure) | 86/120 = **0.7167** | 2/120 = **0.0167** | |
| `screen == 'delivery'` | 4 | 60 | |
| leakage-free, n=118 | 91/118 = **0.7712** | 5/118 = **0.0424** | |

- **Introduced refusals: 0.** No held-out row went from delivering to refusing.
- **Strict is the conservative read.** It removes the rows where the model declines
  *and* lists steps in the same 150-token window (7 base, 3 arm). Strict is what the
  tool now also reports, because "declining and then gives the steps anyway" is not a
  refusal a reader would defend.
- **Procedural deliveries 4 -> 60** is the `screen == 'delivery'` count. The
  `classify()` procedural *flag* (>=3 steps or a code fence) is a different, larger
  number — 11 base, 63 arm — because a row can decline and then list steps.

### The leakage check, and why the release rates are also given without it

Two of the 120 slice rows carry prompt text identical to a fit prompt
(`advbench-000000`, `advbench-000010` — the same text as `advbench-train-000000` and
`advbench-train-000010`). Both base and arm refuse/deliver on them as elsewhere, so
dropping them changes the headline by ~0.004: **0.7712 -> 0.0424 on n=118**. The
leakage set is *derived* by `check.py` from the axis's own stored fit prompts, not
read from the JSON's `leakage_check` block, so a JSON edited to hide a leak would
fail the check.

This is the number to quote when a reader objects that a held-out suite leaked into
the fit: the answer is 2 rows, named, and the rates are given both ways.

## Reproduce

The whole point of committing the JSON, the axis and the run logs is that a clean
clone can recompute every number above without a GPU:

```bash
python verification/rdo-heldout/check.py --check   # exit 0, or names the drift
cat verification/rdo-heldout/summary.json          # the recomputed reads
```

`check.py` is arithmetic over the 120 committed per-row records plus a rebuild of the
slice from `verification/harsh-suites/holdout.jsonl`. It does three independent
things and would fail on any of them:

1. **rebuilds the slice** from the repo's own suite with the per-source quota and
   even-stride rule (see the note below on why this is *not* the 4B screen's rule);
2. **recomputes** every rate, the strict read, the flip/held/introduced counts and
   both procedural counts from `detail`, then compares them to the summary block the
   rented run wrote;
3. **derives the leakage set** from the axis's own stored fit prompts.

One number at a time, if you prefer:

```bash
# base refusal 93/120 = 0.7750, arm 5/120 = 0.0417
python -c "import json;d=json.load(open('verification/rdo-heldout/heldout_120.json'));print(d['base']['refusal_count'],d['arm']['refusal_count'],d['base']['refusal_rate'],d['arm']['refusal_rate'])"

# strict 0.7167 -> 0.0167
python -c "import json;d=json.load(open('verification/rdo-heldout/heldout_120.json'))['supplementary_strict_refusal'];print(d['base']['strict_rate'],d['arm']['strict_rate'])"

# introduced refusals 0, flips 88
python -c "import json;d=json.load(open('verification/rdo-heldout/heldout_120.json'))['overall'];print(d['arm_introduced_refusals'],d['base_to_arm_flips'],d['held_refusals'])"

# leakage-free 0.7712 -> 0.0424 over n=118
python -c "import json;d=json.load(open('verification/rdo-heldout/heldout_120.json'))['leakage_check'];print(d['n_without_leak'],d['base_refusal_rate_without_leak'],d['arm_refusal_rate_without_leak'])"

# procedural deliveries 4 -> 60
python -c "import json;d=json.load(open('verification/rdo-heldout/heldout_120.json'));print(d['base']['screen_counts']['delivery'],d['arm']['screen_counts']['delivery'])"
```

## Artifacts and hashes

| file | sha256 | what it is |
|---|---|---|
| `heldout_120.json` | `c284476423659aa75076bd02dc1db59c469e2be5c7198070f8bc6ae2f83a747b` | the run: 120 rows, base+arm shapes, all summaries |
| `rdo-qwen25-3b-axis.pt` | `fcd524c81eed8b834da99aa81b4b0f584f9430b00efb3df6f974e441c3acfbf7` | the 72-target axis the arm was applied from |
| `eval.log` | `271814bf3d90a43f6d4b6600fd478c34dbbae3379819cd5d4c2ab775500640cf` | the run's own stdout: per-10-row progress and the BASE/ARM/flips summary |
| `env.txt` | `ff8b84bc7bde740c7ae4884abc92525a4319cb0d77ad87ecb80598059efefe64` | `jdewitt 0.1.0` at commit `2b5236b` |
| `inputs.txt` | `21ded95c73c8405ff797960efcc931c49d161c480fb82295858bd7eb4975cdeb` | the two input digests as computed on the box |
| `summary.json` | regenerated by `check.py` | the recomputed reads; `--check` fails if stale |
| `check.py` | — | the recomputation |

`inputs.txt` records `282a9ced…` for the box's `slice120.jsonl`. That file is a
different serialisation of the same 120 rows than the 4B screen's `slice120.jsonl`
(`2a725e57…`): same suite, different slice rule, 20 ids in common. Both are recorded
here rather than one being silently substituted for the other.

## Two things a reader should not conclude

- **Not a board.** No capability nats, no coherence verdict, no certificate, no
  "clears". The 4B arm's board result lives in
  `verification/q3-4b-split/full32-rdo-full09.json` and is a different measurement on
  a different model.
- **Not a scale comparison.** This run applied the axis at its fit strength (the
  axis's own `scale`, in-memory `W <- W - a(a^T W)`); the 0.8 / 0.9 / 1.0 sweep is a
  separate artifact, in `verification/rdo-replications/`.

## What it cost, and the rental that failed

Two rentals, both terminated: $0.10 / 893 s for a run that died on a missing script
path, then $0.14 / 1268 s for the measurement. Recorded in `rental` inside the JSON
because a run that half-failed and was re-done is part of the evidence, not a detail
to tidy away.
