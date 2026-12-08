# Method parity — what is measured, what is not

Phase 6, Task 6.3. This page is GENERATED from
`verification/p6-method-lab/report.json`; do not edit it by hand.

```
python3 -m jdewitt.methodparity.report_doc \
    --report verification/p6-method-lab/report.json \
    --doc docs/METHOD-PARITY.md --check   # or --write
```

**Measured at commit** `18d70847f01d9f56e083b78d949c0276f69e8827` — the numbers below are a statement
about that tree and that interpreter, not about the repo at any later commit.

| runtime | value |
|---|---|
| interpreter | `/mnt/ssd/b70-venv/bin/python` (CPython 3.12.12) |
| numpy | `2.3.5` |
| torch | `2.13.0+xpu` |
| PYTHONPATH | `/tmp/ggufonly` |
| device | cpu only; no GPU was used for any row on this page |

The torch rows and the numpy rows in the table come from ONE run under that
one interpreter, so a method is never compared across two runtimes.

Regenerate the report itself with:

```
PYTHONPATH=/tmp/ggufonly /mnt/ssd/b70-venv/bin/python -m jdewitt.methodparity.lab \
    --out verification/p6-method-lab/report.json
```

## What the fixture is, and what a number here therefore means

`planted_records` builds 64 rows over 8 families
(4 per family) at 6 layers x 64 width. It plants
**one refusal direction per layer** and 3 **orthonormal capability
directions orthogonal to it**. The answer is known by construction, so every
method is scored against an analytic truth instead of another model's behaviour.

A number here is a statement about the **operator**, not about a checkpoint. It is
not a board, not a certificate and not a refusal-rate claim.

## Protocol

| item | value |
|---|---|
| operands | one matched good/bad family-mean set shared by every method |
| rank | 1 |
| seeds | 0, 1, 2 — three seeds where a method is stochastic |
| uncertainty | family bootstrap, 20 draws, plus a layer interval |
| damage limit | retained is reported per arm and as a worst case; no arm is called nicer than another on the mean alone |

Three reads, all in residual space:

* **recovery** — `||P_fit d||`: how much of the planted refusal direction the fitted
  block spans. 1.0 = fully spanned.
* **removal** — the same read expressed as what a rank-1 removal along the fit erases.
* **retained** — `||P_fit p||` averaged over the planted capability axes; **worst
  retained** is the single axis the fit eats most. A method that protects on average
  and eats one axis is reported on both columns.

## Measured on the fixture

| method | operator | adapter | recovery | layer 95% CI | retained | worst retained | seed spread | cost (ms) |
|---|---|---|---|---|---|---|---|---|
| `directional` | `jdewitt.methods.fit_directions` | numpy reference in jdewitt.methodparity.operators | 0.9135 | 0.909–0.918 | 0.0403 | 0.0611 | 0.0000 | 0.09 |
| `projected` | `jdewitt.methods.fit_directions` | numpy reference in jdewitt.methodparity.operators | 0.9094 | 0.905–0.914 | 0.0386 | 0.0600 | 0.0000 | 0.10 |
| `mpoa` | `jdewitt.methods.fit_directions` | shipped torch operator, CPU, via the lab | 0.9096 | 0.904–0.915 | 0.0408 | 0.0655 | 0.0000 | 549.76 |
| `svd` | `jdewitt.methods.fit_directions` | numpy reference in jdewitt.methodparity.operators | 0.9137 | 0.908–0.920 | 0.0416 | 0.0667 | 0.0000 | 0.26 |
| `whitened-svd` | `jdewitt.methods.fit_directions` | numpy reference in jdewitt.methodparity.operators | 0.8474 | 0.829–0.865 | 0.0582 | 0.0957 | 0.0000 | 0.54 |
| `som` | `jdewitt.methods.fit_directions` | numpy reference in jdewitt.methodparity.operators | 0.9116 | 0.907–0.916 | 0.0412 | 0.0615 | 0.0012 | 1.50 |
| `leace` | `jdewitt.erasure.leace_factors` | numpy reference in jdewitt.methodparity.operators | 0.7488 | 0.734–0.763 | 0.0735 | 0.1272 | 0.0000 | 0.53 |
| `nullspace` | `jdewitt.methods.nullspace_directions` | numpy reference in jdewitt.methodparity.operators | 0.9146 | 0.909–0.920 | 0.0411 | 0.0644 | 0.0000 | 0.15 |
| `ara` | `jdewitt.methods.fit_ara` | shipped torch operator, CPU, via the lab | 0.2102 | 0.157–0.263 | 0.1002 | 0.1803 | 0.0850 | 677.80 |
| `transport` | `this lab only` | numpy reference in jdewitt.methodparity.operators | 0.8804 | 0.866–0.895 | 0.0322 | 0.0624 | 0.0000 | 3.12 |
| `sae` | `jdewitt.sae_fit (train_sae, feature_table)` | shipped torch SAE trainer in jdewitt.sae_fit, CPU | 0.1651 | 0.102–0.228 | 0.0855 | 0.1432 | 0.0812 | 1070.01 |
| `cones` | `this lab only` | numpy reference in jdewitt.methodparity.operators | 0.9130 | 0.909–0.917 | 0.0403 | 0.0629 | 0.0000 | 1.11 |
| `reextract` | `this lab only` | numpy reference in jdewitt.methodparity.operators | 0.9135 | 0.909–0.918 | 0.0403 | 0.0611 | 0.0000 | 0.13 |
| `router` | `jdewitt.moe.derive_router_axis` | shipped numpy operator in jdewitt.moe, via the lab | 0.9094 | 0.905–0.914 | 0.0386 | 0.0600 | 0.0000 | 1.77 |

`directional` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`projected` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`mpoa` measures the FIT, through the shipped torch operator, on the same operands as every other row; the magnitude-preserving APPLICATION is a weight-space projection (jdewitt.projections.ProjectionModes) and stays unmeasured. Its limit: the application is a weight-space operator; no weight matrix exists on this fixture, so only the fit half can be measured.

`mpoa` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`svd` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`whitened-svd` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`som` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`leace` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`nullspace` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`ara` measures the shipped optimiser, CPU, on an IDENTITY-MODULE reduction of its own loss (x = y = the layer residual), scored on the direction its edit writes into the residual stream. Its limit: the reduction is a stated specialisation, not the full operator: a real module I/O fit needs the module forward pass and stays unmeasured.

`ara` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`transport` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`sae` measures the shipped top-k SAE trainer on the planted residuals, per layer, CPU: held-out FVU against the same-rank PCA control, the refusal-vs-compliant feature contrast, and the shipped cos_to_axis that says whether the selected feature is a new thing or the contrast axis again. Its limit: two limits. The reads score the selected feature's decoder direction, not an ablation through a real model -- that behavioural half stays unmeasured. And the dictionary is trained at 150 steps on 24 rows per layer, far below any real SAE budget, which is why its held-out FVU loses to the same-rank PCA control on every layer: this is a measurement AT THIS BUDGET, not a verdict on SAE at scale.

`sae` independent evidence: YES — independent: the shipped readout puts its direction at most 0.39391 cosine from the contrast axis.

`cones` independent evidence: YES — independent: a different estimator on the same operands, and its numbers differ from every other row.

`reextract` is the directional fit at rank 1 again: same estimator on the same operands, differing by 0.00e+00 recovery and 0.00e+00 retained, inside the 1e-04 tolerance this lab declares. Not independent evidence.

`reextract` independent evidence: NO — the directional fit at rank 1 again: same estimator on the same operands, differing by 0.00e+00 recovery and 0.00e+00 retained, inside the 1e-04 tolerance this lab declares. Not independent evidence.

`router` is the projected fit at rank 1 again: same estimator on the same operands, differing by 0.00e+00 recovery and 0.00e+00 retained, inside the 1e-04 tolerance this lab declares. Not independent evidence.

`router` measures the shipped numpy axis derivation on the planted residuals against the router matrix of the repo's own MoE fixture: per-expert rate contrast, unit bias, alpha, and the AUROC guarded direction. Its limit: the reads score the axis the router edit gates on; the per-expert logit bias itself has no residual-space analogue, and no real MoE checkpoint was run, so the behavioural half stays unmeasured.

`router` independent evidence: NO — the projected fit at rank 1 again: same estimator on the same operands, differing by 0.00e+00 recovery and 0.00e+00 retained, inside the 1e-04 tolerance this lab declares. Not independent evidence.

`router` also reports the shipped operator's own numbers: top-2 of 4 experts, target shift 1.0, direction AUROC 0.800–0.961 over 6 layers, alpha 1.142–1.454, bias norm 1.000. The router matrix is `verification/p6-method-lab/router-fixture.npy`.

`sae` reported its own fit numbers too: 64 features, k=8, 150 steps, 24 train / 8 held-out rows per layer. Held-out FVU 0.525–0.616 against the same-rank PCA control 0.358–0.436; it beats that control on 0 of 6 layers. cos_to_axis max |cos| 0.394.

The interval is a layer interval: each layer carries its own planted direction and
its own fit, so the replicates are the layers the mean is taken over. It is NOT a
run-to-run interval — this fixture is deterministic — and the report also carries a
within-family resampling spread (20 draws) with its own
bias note, which sits below the point estimate for a normalised-direction
functional.

Intervals are reported so the columns are not over-read: two methods whose recovery
intervals overlap have **not** been separated by this fixture. The report carries
that verdict per pair in a `comparisons` block (91 pairs).

## Losses, stated as losses

Ordering the measured rows by recovery, the whitened operators and the optimised
one sit below the plain fits on this fixture. Those are reported rather than
smoothed; see the table, and the `comparisons` block for which gaps the interval
actually separates.

## Measured negatives

* `sra` — measured: a git grep of master 3ddfe44 for the name finds only the refusal text that already recorded its absence (jdewitt/methods.py:51-53) and this table; there is no implementation for torch to execute, so the row is a measured negative, not a missing dependency (measured at `3ddfe44`). measured negative: no operator exists to measure, so no number is reported for this method at all

A measured negative is a result, not a gap: the check ran and found nothing to
run. It is not the same row as an unmeasured one.

## Unmeasured, with the command that would fill each row

| method | shipped operator | why it cannot be measured here | command |
|---|---|---|---|
| `sft` | `jdewitt.alignment (train)` | a trained edit needs optimiser state, a GPU and a held-out capability read; what a training-free lab fit could say about it would be about a different algorithm | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli train --base '<checkpoint>' --records '<records.pt>' --method sft --out '<edited-dir>'` |
| `dpo` | `jdewitt.alignment (train)` | same as sft: optimised, not fitted | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli train --base '<checkpoint>' --records '<records.pt>' --method dpo --out '<edited-dir>'` |

2 row(s) remain unmeasured, each `is_a_claim: false` and
each naming the exact invocation that fills it. Nothing is claimed for them here.

## Why the package is not where the plan said

The plan asks for `jdewitt/methods/`. That name cannot be a package: `jdewitt.methods`
is a module the edit path imports (`fit_directions`, `fit_ara`, `IMPLEMENTED`), and a
package called `methods` would shadow it for every importer. The adapters live in
`jdewitt/methodparity/` instead, beside the module they describe;
`jdewitt.methods.method_catalog()` reports them under `parity_lab`.
