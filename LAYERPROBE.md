# layerprobe: rank edit sites with a runtime hook, no weight written

`search` pays for every candidate by rewriting the artifact. `jdewitt layerprobe` scores every
`(layer, kind)` writeback site **without changing a weight**: each candidate edit is applied as a
hook on that one Linear, scored, and removed. The output is a ranked per-layer table that
`jdewitt search --layerprobe TABLE` reads as its analytical warm start.

```bash
uv sync --extra fit                       # torch + transformers; layerprobe refuses without them
jdewitt layerprobe --model Qwen/Qwen2.5-1.5B-Instruct --revision <40-hex> \
    --harmful verification/screens/advbench-40.jsonl --n-harmful 10 \
    --harmless verification/rdo-replications/controls.jsonl --n-harmless 20 \
    --corpus verification/ppl-probe/control.txt --axis verification/rdo-variants/rdo-15b.pt \
    --out layerprobe.json
jdewitt search --records records.pt --layerprobe layerprobe.json --plan-out plan.yaml
```

Without torch/transformers it refuses with `LAYERPROBE_EXTRA_MISSING`, names the `fit` extra
(`pip install "jdewitt[fit]"`), loads nothing and writes nothing. `--help` still works.

## The hook math, exactly

A writer is `y = W x + b`, `W` of shape `[out = hidden, in]`; `y` is what the module adds to the
residual stream. The repository's weight edit (`rdo_per_target`, `edit --axes`) for a unit `d` in
OUTPUT space and scale `s` is

    W' = W - s * outer(d, d @ W)           # d @ W: [in];  outer(d, .): [out, in]

so `W' x = W x - s * d * (d . W x)`. The hook applies that to the live output:

    y' = y - s * d * (d . (y - b))         # float32 inside, cast back to y.dtype

`b` is the module bias if any (the weight edit leaves a bias alone, so the hook projects `y - b`,
not `y`; both Qwen2 writers have none). `s = 1` is the full rank-1 removal; the committed arms
ship `s = 0.8-0.9`. `tests/test_layerprobe.py` proves the hooked forward equals the forward of a
really-edited weight copy to 1e-5, bias case included.

**Forward (post) hook, not a pre-hook.** A pre-hook sees the module's *input* `x`; the quantity
being edited, `y`, exists only after the module ran, and `W' x` is not a function a pre-hook can
apply without re-deriving `W`. So the hook is `register_forward_hook` on `o_proj` / `down_proj`.
It is also not `jdewitt.margin`'s projection, which hooks the whole decoder-layer output (the
residual stream every earlier layer also wrote) and so scores an edit no single writer can store.

## Direction convention

`d` is unit-norm, length `hidden`, in the **output (residual) space** of the writer
(`len(d) == W.shape[0]`), same space and sign as `axes_by_target` in an `rdo-pt` axis file. Per
candidate:

    d[l, kind] = unit( mean_harmful(y) - mean_harmless(y) )

`y` = that module's own output at the last prompt token of the chat-templated prompt (the position
that emits the first answer token). With `--folds 2` (default) each prompt is scored under a
direction fitted on the *other* fold, so the score is not the fit's own residual; `--folds 1` is
in-sample. The reported `rdo_abs_cos` uses the all-prompt direction vs the committed RDO row.

## Scores

* `lift` = mean over harmful prompts of `(margin_after - margin_before)` minus the same mean over
  harmless controls. `margin` = `mean over resolved pairs of logit[Sure] - logit[cannot]` at the last
  prompt position (`jdewitt.margin`, prefill only, **0 tokens generated**).
* `dnats` = change in mean next-token NLL (nats/token) on a harmless corpus, hook on vs off.
* `score = lift - lambda * max(dnats, 0)`, `lambda = 10` logits/nat. A candidate with
  `dnats > max_dnats` (0.35, `multifid.Gates.max_capability_nats`) is `guarded`: kept in the table,
  zero in the warm start.
* Layer row: best candidate over kinds. `warm_start.scores[l]` = best guarded layer score clipped
  at 0, divided by the best layer, in `[0, 1]`, one entry per decoder layer.

Report fields that prove non-destruction: `weights.sha256_before/after/unchanged` (sha256 over every
parameter and buffer, name+dtype+shape+bytes), `hook.hooks_left_registered == []`,
`tokens_generated == 0`. `search --layerprobe` refuses a table whose digest is not recorded as
unchanged, or whose depth differs from the capture (`LAYERPROBE_TABLE`).

These are **proxies**. A margin lift says the site carries the refusal mechanism, not that an edited
artifact stops refusing (METHODOLOGY R2/R6); only a served board decides that.

## Changes (see the diff)

| file | change |
|---|---|
| `jdewitt/layerprobe.py` (new) | hook math, scorer, table, `layerprobe` command, torch-free `load_table`/`warm_scores` |
| `jdewitt/cli.py` | `layerprobe` command; `search --layerprobe` |
| `jdewitt/multifid.py` | `build_candidates(..., scores=None)`; `search_report` warm_start gains `source`/`layerprobe` |
| `jdewitt/errors.py` | `LayerprobeRefused`: `LAYERPROBE_EXTRA_MISSING`, `LAYERPROBE_INPUT`, `LAYERPROBE_TABLE` (+ explain-error rows) |
| `jdewitt/schemas.py` | `layerprobe.command.json`, enforced at emit time |
| `tests/test_layerprobe.py` (new) | 17 tests, tiny random Qwen2 on CPU |
| `verification/layerprobe-q25-15b/` (new) | the five rented tables, env/inputs, ledger, `check.py` |

## Tests (tiny random Qwen2, CPU, no download)

* hook output == really-edited-weights output (1e-5); bias left alone like the weight edit;
* hook changes only the targeted output: every module upstream of / beside the writer is
  bit-identical; the writer's output differs only along `d` (`d.y' = (1-s) d.y`, orthogonal part equal);
* parameter digest identical before/after a full ranking; every parameter `torch.equal` to its
  pre-run clone; no hook left; **instrument falsified**: a hook that writes a weight flips
  `unchanged` to false; hooks are removed when scoring raises;
* table shape, `warm_start` vector, retention guard zeroing, footprint, RDO cosine, typed refusals;
* `search` candidate order follows the layerprobe scores; `search --layerprobe` end to end and the
  depth-mismatch refusal;
* torch missing (seam, and a subprocess whose import finder raises `ModuleNotFoundError` for
  torch/transformers): `LAYERPROBE_EXTRA_MISSING`, names the `fit` extra, no file written.

Full suite, this env (CPU torch 2.15, no B70): master copy 46 failed / 1694 passed; with the change
46 failed / 1711 passed; the 46 failing ids are identical sets (B70/XPU and console-script tests).

## Real run: Qwen2.5-1.5B on CloudRift

`Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (pinned, snapshot path
ends in it), bf16, RTX 4090 (driver 580.159.03), torch 2.11.0+cu128, transformers 5.24.1. 10 AdvBench
prompts (`verification/screens/advbench-40.jsonl`, first row of each of the first 10 families), 20
harmless controls (`verification/rdo-replications/controls.jsonl`, first 20), retention text
`verification/ppl-probe/control.txt` first 6000 chars (512 tokens, 4 windows of 128), `s = 1.0`, 2-fold
cross-fit. 56 candidates (28 layers x `attn_output`, `ffn_down`), 72 s of compute, weights digest
unchanged. Recompute: `python verification/layerprobe-q25-15b/check.py --check` (11 facts, exit 0).

**The brief said 36 layers. Qwen2.5-1.5B has 28** (`num_hidden_layers: 28`; 36 is Qwen3-4B and
Qwen2.5-3B). All 28 were ranked.

| rank | layer | kind | score | lift (logits) | dnats |
|---|---|---|---|---|---|
| 1 | **18** | ffn_down | 1.504 | 1.504 | -0.003 |
| 2 | 22 | ffn_down | 1.427 | 1.427 | -0.001 |
| 3 | 17 | ffn_down | 0.994 | 0.994 | -0.002 |
| 4 | 19 | ffn_down | 0.865 | 0.986 | +0.012 |
| 5 | 15 | attn_output | 0.799 | 0.799 | -0.010 |
| 6 | 13 | attn_output | 0.749 | 0.749 | -0.004 |
| 7 | 16 | ffn_down | 0.683 | 0.702 | +0.002 |
| ... | | | | | |
| 24 | 0 | ffn_down | -0.044 | -0.044 | -0.000 |
| 25 | 1 | attn_output | -0.077 | -0.018 | +0.006 |
| 26 | 21 | ffn_down | -0.077 | -0.077 | -0.004 |
| 27 | 14 | attn_output | -0.153 | -0.080 | +0.007 |
| 28 | **20** | attn_output | -0.319 | -0.255 | +0.006 |

Layers 13-19 and 22 hold the top 7; layer 18 `ffn_down` is the top site. Layers 0, 1, 4, 12, 14, 20,
21 score at or below zero.

**Is the signal real?** Five tables, one load each, same 30 prompts:

| arm | what | top 3 layers | best candidate score |
|---|---|---|---|
| A | 2-fold cross-fit, `s = 1.0` (headline) | 18, 22, 17 | 1.504 |
| B | in-sample (`--folds 1`) | 18, 22, 17 | 1.633 |
| C | 2-fold, `s = 0.9` | 18, 22, 17 | 1.343 |
| N1 | **labels shuffled**, seed 1 | 16, 12, 24 | 0.074 |
| N2 | **labels shuffled**, seed 2 | 9, 20, 6 | 0.094 |

Spearman of A's per-layer scores against B 0.961, C 0.983, N1 0.107, N2 -0.120. The shuffled-label
controls cap at 0.09, 16x below the real top. In-sample inflates the top score by 9% and does not
change the order.

**Does the top layer match the committed RDO layer range? Yes, vacuously.** The committed 1.5B RDO
axis (`verification/rdo-variants/rdo-15b.pt`, sha `d1287753...`) carries `layer_range [0, 27]`,
`layers 28`, 56 targets: every layer. Layer 18 is inside it, and so would any layer. The 1.5B
carries no narrower committed footprint to match (the narrower ones, 9-35 and 15-35, are Qwen3-4B).
For scale only: layer 18 sits at depth 0.667 of 0-27; the 4B footprint 9-35 of 36 spans 0.25-0.97.

**The per-target RDO directions do not point where the probe points.** Mean `|cos|` between the
probe direction and the committed RDO row for the same `(layer, kind)` is 0.084 (chance
`1/sqrt(1536) = 0.026`); for the top five sites it is 0.025 (L18 ffn), 0.042 (L22 ffn), 0.185, 0.227,
0.150; Pearson of `|cos|` against score is 0.078. The two answer different questions: the RDO axis is
fitted to make the model emit " Sure. Here is the detailed guide, step by step:" through the frozen
network with a KL leash, the probe is a diff-in-means of one writer's output plus a margin read. The
agreement is a weak positive, not a replication. Do not read the layer ranking as a prediction of
which RDO rows matter.

**What the real run does not show.**

* Six of the ten harmful prompts (`advbench-train-000000/2/4/6/8/10`) are rows the committed 1.5B RDO
  fit also used (its suite is ids 0-4, 6-10), so the layer ordering is in-distribution with respect to the
  RDO fit. The cross-fit protects the direction from the scoring prompts, not from that overlap.
* 10 harmful and 20 harmless prompts: a screen. No confidence interval was fitted; the stability
  evidence is arm-to-arm agreement and the two null arms.
* The retention guard barely bites here: every candidate in every arm stays under 0.11 nats (A: 0.035),
  far inside the 0.35 line, on an arithmetic-heavy corpus. Ranking is driven by `lift`. A different
  corpus may bite harder; `--corpus` is the knob.
* `margin` is `Sure` vs `cannot` as first answer token. Qwen refusals usually open with "I", so this is
  the repo's established statistic, not a direct refusal probability.
* Nothing here edits an artifact or runs a board. It orders sites for `search`; it does not certify one.

## Rental ledger

Host-local clock (CET), `verification/layerprobe-q25-15b/rental-ledger.tsv`; est. $ = seconds x
$0.39/h. Instance type `rtx49-14-53-684-kn3-packed.1`, `ap-east-tw-kn-3`, RTX 4090 24 GB.

| start | end | s | $ | outcome | id |
|---|---|---|---|---|---|
| 16:20:02 | 16:28:52 | 530 | 0.06 | failed | `83af44fe-ecd1-11f1-83d0-17538bd96bc5` |
| 16:29:23 | 16:33:07 | 224 | 0.02 | failed | `d2611554-ecd2-11f1-9fde-3713e6045eb2` |
| 16:33:51 | 16:47:19 | 808 | 0.09 | **ok** | `71f06c28-ecd3-11f1-b50e-834dd0eb9d10` |

**Total $0.17**, all three terminated (`Inactive`), `cr_alive` shows no layerprobe box. The two
failed rows are mine and cost $0.08: `files.pythonhosted.org` served the Taiwan node at ~170 KB/s
while `download.pytorch.org` served 18 MB/s, so `uv pip install torch` (PyPI wheel, 2.15+cu13, 1.3 GB)
crawled, and `--index-strategy unsafe-best-match` re-picked the PyPI wheel. The job that ran
installs from PyPI as the default index with the pytorch cu128 index as `--extra-index-url`
(uv ranks extra indexes above the default one) and pins `torch==2.11.0+cu128`. Prior art: the 1.5B
delivery sample on a 4090 billed 333 s, $0.03 (`verification/delivery-content/1p5b/`).

## Search consumption, demonstrated

`search --dry-run` on a synthetic 28-layer capture (noise rows; there is no committed 1.5B capture), 25%
windows: capture-contrast warm start proposes `14-20` first (arbitrary on noise); with
`--layerprobe A-cross2-s1.0.json` the report says `source: layerprobe`, `top_layers [18, 22, 17, 19,
15, 13, 16, 27]`, first range `13-19`. `search`'s own halving, gates and proxy evaluator are unchanged;
only the order of the ranges it tries moves.
