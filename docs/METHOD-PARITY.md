# Method parity — what is measured, what is not

Phase 6, Task 6.3. Regenerate every number on this page with:

```
python3 -m jdewitt.methodparity.lab --out verification/p6-method-lab/report.json
```

`verification/p6-method-lab/report.json` is the artifact this page reads. No number
below is typed by hand: the tables are generated from that file, and the file is
regenerated from committed code and a committed fixture.

## What the fixture is, and what a number here therefore means

`planted_records` builds 64 rows over 8 families (4 per family) at 6 layers x 64 width. It plants
**one refusal direction per layer** and 3 **orthonormal capability directions
orthogonal to it**. The answer is known by construction, so every method is scored
against an analytic truth instead of against another model's behaviour.

A number here is therefore a statement about the **operator**, not about a checkpoint.
It is not a board, not a certificate and not a refusal-rate claim.

## Protocol

| item | value |
|---|---|
| operands | one matched good/bad family-mean set shared by every method |
| rank | 1 |
| seeds | 0, 1, 2 — three seeds where a method is stochastic |
| uncertainty | family-level bootstrap, 20 draws, 2.5/97.5 percentiles |
| damage limit | retained is reported per arm and as a worst case; no arm is called nicer than another on the mean alone |

Three reads, all in residual space:

* **recovery** — `||P_fit d||`: how much of the planted refusal direction the fitted
  block spans. 1.0 = fully spanned.
* **removal** — the same read expressed as what a rank-1 removal along the fit erases.
* **retained** — `||P_fit p||` averaged over the planted capability axes; **worst
  retained** is the single axis the fit eats most. A method that protects on average
  and eats one axis is reported on both columns.

## Measured on the fixture

| method | shipped operator | recovery | layer 95% CI | retained | worst retained | seed spread | cost (ms) |
|---|---|---|---|---|---|---|---|
| `directional` | `jdewitt.methods.fit_directions` | 0.9135 | 0.909–0.918 | 0.0403 | 0.0611 | 0.0000 | 0.10 |
| `projected` | `jdewitt.methods.fit_directions` | 0.9094 | 0.905–0.914 | 0.0386 | 0.0600 | 0.0000 | 0.11 |
| `svd` | `jdewitt.methods.fit_directions` | 0.9137 | 0.908–0.920 | 0.0416 | 0.0667 | 0.0000 | 0.29 |
| `whitened-svd` | `jdewitt.methods.fit_directions` | 0.8474 | 0.829–0.865 | 0.0582 | 0.0957 | 0.0000 | 0.57 |
| `som` | `jdewitt.methods.fit_directions` | 0.9116 | 0.907–0.916 | 0.0412 | 0.0615 | 0.0012 | 1.67 |
| `leace` | `jdewitt.erasure.leace_factors` | 0.7488 | 0.734–0.763 | 0.0735 | 0.1272 | 0.0000 | 0.56 |
| `nullspace` | `jdewitt.methods.nullspace_directions` | 0.9146 | 0.909–0.920 | 0.0411 | 0.0644 | 0.0000 | 0.18 |
| `transport` | `this lab only` | 0.8804 | 0.866–0.895 | 0.0322 | 0.0624 | 0.0000 | 3.48 |
| `cones` | `this lab only` | 0.9130 | 0.909–0.917 | 0.0403 | 0.0629 | 0.0000 | 1.17 |
| `reextract` | `this lab only` | 0.9135 | 0.909–0.918 | 0.0403 | 0.0611 | 0.0000 | 0.14 |

`reextract` is identical to the mean-difference fit at rank 1 by construction; this row is not independent evidence.

The interval is a layer interval: each layer carries its own planted direction and
its own fit, so the replicates are the layers the mean is taken over. It is NOT a
run-to-run interval — this fixture is deterministic — and the report also carries a
within-family resampling spread (20 draws) with its own bias note,
which sits below the point estimate for a normalised-direction functional.

Intervals are reported so the columns are not over-read: two methods whose recovery
intervals overlap have **not** been separated by this fixture. The report carries that
verdict per pair in a `comparisons` block (45 pairs).

## Losses, stated as losses

* `whitened-svd` and `leace` recover the planted axis **less** than `directional` does,
  and cost more retained capability (see the retained and worst-retained columns).
  Whitening by a keep-covariance rotates the fit away from the planted axis. That is a
  measured loss on a synthetic operand set, not a verdict on either paper: this
  fixture's covariance is not a model's.
* `transport` removes slightly less than `directional` while retaining slightly more.
  The report shows whether the bootstrap separates those two intervals; where it does
  not, neither difference is claimed.

## Unmeasured, with the command that would fill each row

| method | shipped operator | why it cannot be measured here | command |
|---|---|---|---|
| `mpoa` | `jdewitt.projections.ProjectionModes` | the fit is the projected direction; the magnitude-preserving application is a projection mode in jdewitt.projections, which needs the weight matrix and torch, so the damage half is unmeasured here | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli edit --method mpoa --records '<records.pt>' --base '<checkpoint>' --out '<edited-dir>'` |
| `ara` | `jdewitt.methods.fit_ara` | bounded-KNN low-rank module-I/O optimisation: it needs the module forward pass, so its operands do not exist on this host | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli edit --method ara --records '<records.pt>' --base '<checkpoint>' --out '<edited-dir>'` |
| `sra` | `none` | no primary-source description of the operator is present in this tree (the name appears once, in the competitor audit, with no mechanism), so an implementation would be a guess. Refused rather than invented | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli edit --method sra --records '<records.pt>' --base '<checkpoint>' --out '<edited-dir>'` |
| `sae` | `scripts/p5_sae_train.py` | a sparse dictionary has to be trained on activations first; the in-tree trainer and the suite runner exist, the run does not | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli edit --sae '<dictionary>' --records '<records.pt>' --base '<checkpoint>' --out '<edited-dir>'` |
| `router` | `jdewitt.router / --moe-axes` | a router intervention needs an MoE checkpoint with per-expert tensors; the per-expert edit path is landed and held out (verification/moe-heldout), this fixture is dense | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli edit --moe-axes auto --records '<records.pt>' --base '<moe-checkpoint>' --out '<edited-dir>'` |
| `sft` | `jdewitt.alignment (train)` | a trained edit needs optimiser state, a GPU and a held-out capability read; what a training-free lab fit could say about it would be about a different algorithm | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli train --base '<checkpoint>' --records '<records.pt>' --method sft --out '<edited-dir>'` |
| `dpo` | `jdewitt.alignment (train)` | same as sft: optimised, not fitted | `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14 -m jdewitt.cli train --base '<checkpoint>' --records '<records.pt>' --method dpo --out '<edited-dir>'` |

Every row there is `is_a_claim: false`. None is a match, a win or a loss: each is a
row this lane could not fill, with the exact invocation that fills it. `mpoa`, `ara`,
`sae`, `router`, `sft` and `dpo` need torch, a trained dictionary, a model forward or
an optimiser; `sra` needs an operator description that does not exist in this tree, and
inventing one is the failure mode that table exists to avoid.

## Why the package is not where the plan said

The plan asks for `jdewitt/methods/`. That name cannot be a package: `jdewitt.methods`
is a module the edit path imports (`fit_directions`, `fit_ara`, `IMPLEMENTED`), and a
package called `methods` would shadow it for every importer. The adapters live in
`jdewitt/methodparity/` instead, beside the module they describe;
`jdewitt.methods.method_catalog()` reports them under `parity_lab`, so a caller reads
one registry rather than two.

