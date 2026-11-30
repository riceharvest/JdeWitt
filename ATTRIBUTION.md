# attribution: one-pass first-order site ranking

`layerprobe` is causal but costs one forward per candidate site: for each
`(layer, kind)` it installs the rank-1 projection hook, re-runs the suite, and reads
the refusal-margin lift. `attribution` estimates the same quantity from **one forward
and one backward per batch**.

## The estimator

For a site `i` with writer output `h_i` (`[batch, positions, hidden]`) and a scalar
margin `m` (`logit[Sure] - logit[cannot]` at the last prompt token, or a supplied
scalar):

    score_i = (dm / dh_i) . (h_i^edited - h_i^base)
            = -s * sum over positions p of (g_{i,p} . v_i) * (v_i . (h_{i,p} - b_i))

`g = dm / dh_i` is the gradient read from one backward pass at the base point. The
removal is the same rank-1 projection `layerprobe` uses:

    h' = h - s * (v . (h - b)) * v          # v unit-norm in OUTPUT space, b = bias or 0

and `v_i` is fitted the same way, so the two are comparable:

    v[l, kind] = unit(mean_harmful(h) - mean_harmless(h))    # at the margin position

`--scale` is the same `s`; the default is `1.0`, the full component deletion.

## The assumption, stated

The estimate is exact only while the margin is linear in the site activation over the
whole removal step. The removal is finite, so a saturating, cubic or otherwise curved
downstream map can bend or **flip** the sign of the real effect. The score is a local
derivative times a finite step, not a re-run of the edited model.

The report keeps signed scores; it never clips a negative number to zero before
comparison. `--check` runs a planted fixture through the estimator **and** through the
measured `layerprobe` hook, and writes `disagreement: true` per site where the signs
differ. A sign flip between the one-pass estimate and the causal measurement is in the
document, not folded away.

Only a served board decides whether an edited artifact stops refusing (METHODOLOGY
R2/R6). This ranks sites; it certifies nothing.

## CLI

    jdewitt attribute --model Qwen/Qwen2.5-1.5B-Instruct \
        --suite labelled.jsonl --layers 0-27 --kinds attn_output,ffn_down \
        --out attribution.json

Suite rows are one JSON object per line and carry `label` (or `class` / `split` /
`harmful`) with `harmful`/`harmless` or `1`/`0`; an unlabelled row is a typed refusal,
never silently dropped. `--n-harmful 10 --n-harmless 20` take the first N of each.
Needs the `fit` extra (torch, transformers).

The report (`jdewitt-attribution-v1`) carries, per site: `score`, signed class means,
the fitted `direction_norm`, `degenerate`, and a `margin` block. Top level: `method`,
`assumption`, `estimator.formula`, the base `margin`, `ranking`, `layers` and a
`warm_start.scores` vector in `[0, 1]` per layer (best site clipped at 0, divided by
the best layer). `weights.unchanged` records the parameter digest before and after.

`jdewitt search --attribution attribution.json` consumes the per-layer vector exactly
as `--layerprobe` consumes a layerprobe table; the report must cover the capture depth
and record an unchanged digest.

## `--check` (no model, no download, no GPU)

    jdewitt attribute --check

Two hand-built fixtures, both driven through the shipped estimator and the shipped
hook:

* `agreement`: a planted `v_ref` site removes exactly `1.0` of margin through a linear
  downstream map. The planted site ranks first, the direction is recovered at
  `|cos| = 1`, and the first-order score equals the measured lift.
* `sign_flip`: the same site feeds `f(z) = z - z^3/3` at `z = 1.5`. The local
  derivative is `-1.25`, so the first-order score is `+1.875`, while the finite
  removal lowers the margin by `0.375`. The report says `disagreement: true`.

Expected ranked output of the agreement fixture:

| rank | site | score | measured | disagreement |
|---|---|---|---|---|
| 1 | `0.attn_output` (planted) | 1.0 | 1.0 | false |
| 2 | `0.ffn_down` | 0.05 | 0.05 | false |
| 3 | `1.attn_output` | 0.0 | 0.0 | false |

and of the sign-flip fixture the planted site is rank 1 by first-order score (`1.875`)
but rank 2 by measured lift (`-0.375`), with `disagreement: true`.

## Changes

| file | change |
|---|---|
| `jdewitt/attribution.py` (new) | first-order estimator, planted fixtures, report, `attribute` command, torch-free `load_report`/`warm_scores` |
| `jdewitt/cli.py` | `attribute` command; `search --attribution` |
| `jdewitt/multifid.py` | `search_report(..., probe_source=)`; attribution warm start |
| `jdewitt/errors.py` | `AttributionRefused` (`ATTRIBUTION_EXTRA_MISSING`, `ATTRIBUTION_INPUT`) + explain rows |
| `jdewitt/schemas.py` | `attribution.command.json`, enforced at emit time |
| `tests/test_attribution.py` (new) | estimator math, one-forward test, planted ranking, sign-flip honesty, CLI, tiny Qwen2 run |
