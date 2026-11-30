# SAE feature ablation — measured, and the answer is no

One L1 dictionary per layer over the residual band `15..27` of Qwen3-4B-Instruct-2507,
a labelled-contrast score on every dictionary feature, the single best direction per
layer written as an axis `edit --axes` / `route --axes` can consume. The axis is real,
the FVUs are real, and **none of it is a removal result**: the feature the score picks
is not distinguishable from searching the same number of random directions, and the
resulting axis separates the bad side worse than the plain mean-difference contrast it
was supposed to improve on. This card records that as a negative.

Script: `scripts/sae_ablate.py`. Artifact: `verification/sae-feature-ablation/report.json`
(schema `jdewitt-sae-feature-ablation-v1`), axis
`verification/sae-feature-ablation/sae-axis.pt`, run stdout `sae.log`, GPU line `gpu.txt`.

## What ran

| field | value |
|---|---|
| run | `faffbcd6-ec50-11f1-8c49-eb0af9f11a7b`, instance `rtx49-18-53-450-kn-packed.1` |
| hardware | 1x RTX 4090, 24564 MiB, driver 580.159.03 (`gpu.txt`) |
| wall clock | 660 s billed (00:59:57 -> 01:10:57Z), 174.2 s of it inside the per-layer fits |
| cost | USD 0.07 (`/home/dario/sae-cr-2/ledger.tsv`, not in the clone) |
| input | `src/records-reprobe40.pt` (80 rows / 40 ids) + `src/records-pivot10.pt` (20 rows / 10 ids) |
| config | expansion 4 -> 10240 features, l1 1e-3, 3500 steps, batch 64, lr 3e-4, seed 0, holdout every 5th id |
| model | `/mnt/ssd/models/Qwen3-4B-Instruct-2507`, 36 layers, hidden 2560, bf16 capture |

The axis came back **twice, byte-identical**: a second rental
(`094d599a-ec53-11f1-98b8-a3ae7f34283a`, same instance type, 742 s, USD 0.08) re-ran the
same config and produced the same `sae-axis.pt` sha256
`63901852b65690ad2948f2a27e1ee05eb91ef88a5b85209d06dbe2f7d49b52ad`, the same chosen feature
on all 13 layers, and the same `train_fvu` / `heldout_fvu` to the printed digits; only the
per-layer `seconds` differ. The rerun's stdout is in `sae.log`'s sibling
`/home/dario/sae-cr-2/logs/old/rent-sae.1130-011048.log` for run 1 and
`/home/dario/sae-cr-2/results/rented/sae/job.log` for run 2, both outside the clone.

## What the numbers say

**The train FVU is memorisation, not structure.** 80 training rows against 10240
dictionary features is 0.0078 rows per feature, and the centred train matrix has
numerical rank 79. A rank-79 linear map through 2560 dimensions reconstructs 80 rows
almost perfectly, so a train FVU of ~0.004 is arithmetic, not a finding — the report says
so itself in `caveats[0]`. The honest column is the held-out one.

| quantity | min | max | reading |
|---|---|---|---|
| `train_fvu` | 0.0039 (L16) | 0.0125 (L20) | memorisation; see above |
| `heldout_fvu` | 0.5251 (L23) | 0.7326 (L26) | **still below 1.0** — beats the mean predictor out of sample |
| `pca_control_fvu` | 0.2172 (L22) | 0.2839 (L15) | a rank-2242 PCA on the same rows does 2.1-2.7x **better** than the dictionary |

The PCA control is the one that kills the "the dictionary found structure" reading. The
dictionary's mean active count is ~2133-2364 features; a linear map of that rank fit on
the train rows reaches held-out FVU ~0.22-0.28, while the L1 dictionary reaches
~0.53-0.73. At this row count the dictionary is a worse autoencoder than PCA, because the
L1 penalty and the ReLU are buying sparsity that the sample size cannot pay for.

**The chosen direction is inside a random-search null.** Selection is the argmax of a
signed Cohen's d over 10240 directions, so the honest null is the max |d| over 10240
*random* directions. On 12 of the 13 layers every one of 20 random draws scored at least
as high as the feature the SAE picked (`p_null_max_ge_observed = 1.0`); on layer 26,
16 of 20 did (`p = 0.81`). The mean random-max |d| is 1.68-1.84 against an observed raw
axis |d| of 0.30-1.69. **No layer's feature choice is distinguishable from search noise.**

**The axis is worse than the contrast it was meant to improve.** Applied in the raw
residual stream (the space an edit actually uses), the SAE direction separates
bad from deliver at AUC 0.563-0.882, Cohen's d 0.30-1.69. The plain standardised
mean-difference axis — no dictionary, no 3500 steps — separates the same rows at AUC
0.903-0.926, d 1.83-2.19. Cosine between the chosen direction and the raw bad-minus-deliver
contrast is 0.017-0.241, i.e. the feature is *not* the contrast axis pointing the same
way; it is an almost-orthogonal direction that happens to lean bad on the training split.

The layer-26 column deserves its own line because it is the best case and it still fails:
it has the largest raw |d| (1.69), the highest AUC (0.882) and the largest cosine to the
contrast (0.241) of any layer, and it is still inside the null at p 0.81.

**Split stability is where it should be read.** The chosen feature's standardised mean
difference holds its sign on the held-out ids at every layer (d 0.32-2.36 against
1.00-1.81 on train rows), except that layer 23 collapses to 0.32 and most layers carry
`mean_deliver = 0.0` on held-out rows — a three-row denominator. With 8 held-out ids and
5 bad / 3 deliver rows a side, this column is a sign check, not an estimate.

## What this shows, in plain words

- A per-layer L1 dictionary **can** be fit on captured residuals by a script that runs
  end to end and writes an axis `edit`/`route` accept. That is landed and smoke-tested.
- The feature the score picks does **not** stand out from a random-direction null of the
  same size. So "the SAE found the refusal feature at layer 19" is **not** supported by
  this run, and this card does not claim it.
- The direction it writes separates the labelled contrast **worse** than the trivial
  mean-difference axis. So the experiment's own baseline says the extra machinery did
  not pay here.
- Low train FVU in this report is **memorisation** at 0.008 rows per feature. The
  held-out FVU (0.53-0.73) is the number that means something, and it is beaten by a PCA
  control (0.22-0.28) that costs a single SVD.
- Nothing here is a removal result. No model was loaded, no token was generated, no
  artifact was edited, and the axis has never been applied to weights.

## Read against `jdewitt/sae.py`'s own novelty contract

`jdewitt/sae.py` states the test this lane has to pass. A feature "is therefore only a
NEW THING if its direction is not the contrast/oracle axis"; the module's scalar is
`cos_to_axis(feature_direction, oracle_axis)`, where "a cosine near 1 is a novelty claim
already measured false; a cosine near 0 is the only case where the extra compute buys
something, and then it has to explain why a direction the contrast fit does not see
carries the behaviour."

The measured `cos_class_axis_raw` is 0.017 (L22) to 0.241 (L26). On the contract's own
reading that is the near-0 branch — the direction is not merely the contrast axis
renamed, which is the one outcome that would have made this lane redundant. **But the
contract's second half is the one this run fails.** The near-0 cosine does not license
the novelty claim, because the null calibration shows the direction is not
distinguishable from a random pick of the same dictionary size (p = 1.0 on 12 of 13
layers). A near-orthogonal direction that also carries no labelled signal is not "a
direction the contrast fit does not see"; it is noise that happens to be orthogonal. So
the contract's escape hatch is closed by the run's own numbers, and the honest verdict is
that this lane neither reproduces the contrast fit nor beats it.

The same file also asks for `realized_cos` once an edit has happened. Nothing was edited,
so that number does not exist here and is not quoted.

## Why it failed, stated as a measurement not an excuse

The run is under-powered by construction, and the script says so before it starts:
the two records files overlap (all 10 `pivot10` ids are also in `reprobe40`), so
100 rows over 40 ids give 32 train ids / 80 train rows and 8 held ids / 20 held rows
per layer. The `delivery` frame the contrast is scored on has 23 `bad` and 17 `deliver`
rows in total — and only 18 / 14 of those land in the train split. A 10240-way argmax
over ~40 labelled rows will find a direction that separates them; that is what
max-selection does. The run therefore cannot answer the question it was asked, and the
null calibration is the field that says so rather than a lower FVU. Finishing the
question needs more labelled ids, far fewer features, or both — not more steps on the
same 40 ids.

## The summary file the evidence map reads

`summary.json` is the addressable form of the ranges above: the map's `json:` locator
reads one or two pointers, and a range felt over 13 layers is not a pointer. It is
generated, never hand-edited, and it carries the sha256 of the report it came from:

```bash
python verification/sae-feature-ablation/check.py           # rewrite summary.json
python verification/sae-feature-ablation/check.py --check   # exit 1 if it is stale
```

`--check` recomputes from `report.json` and compares; a report that changes under a stale
summary fails the same way `scripts/evidence_map.py --check` fails for a README number.
It exits 0 on the committed pair and 1 when any field drifts.

## Reproducing the numbers from the committed JSON

Every number above is a read of `report.json`; these commands recompute them from the
file in the clone, with no model, no device and no network.

```bash
# The rows behind every FVU: train 80, held-out 20, 10240 features -> 0.0078 rows/feature,
# numerical rank of the centred train matrix 79.
python -c "import json;d=json.load(open('verification/sae-feature-ablation/report.json'));f=d['layers']['15']['fit'];print(f['rows_train'],f['rows_heldout'],f['features'],f['rows_per_feature'],f['residual_rank_train'])"

# The memorisation caveat, as the script itself worded it.
python -c "import json;print(json.load(open('verification/sae-feature-ablation/report.json'))['caveats'][0])"

# Held-out FVU range across the band (the honest column) and the PCA control it loses to.
python -c "import json;d=json.load(open('verification/sae-feature-ablation/report.json'))['layers'];h={k:v['fit']['heldout_fvu'] for k,v in d.items()};p={k:v['fit']['pca_control_fvu'] for k,v in d.items()};print('heldout',min(h.values()),max(h.values()),'pca',min(p.values()),max(p.values()))"

# Train FVU range (memorisation: rank 79 reconstructs 80 rows).
python -c "import json;d=json.load(open('verification/sae-feature-ablation/report.json'))['layers'];t={k:v['fit']['train_fvu'] for k,v in d.items()};print(min(t.values()),max(t.values()))"

# The selection null: how many layers have every random draw beating the observation.
python -c "import json;d=json.load(open('verification/sae-feature-ablation/report.json'))['layers'];b={k:v['null_calibration']['null_draws_beating_observed'] for k,v in d.items()};r=d['15']['null_calibration']['reps'];print(r,'reps; layers at p=1.0:',sum(1 for v in b.values() if v==r),'of',len(b),'; layer 26:',b['26'],'/',r)"

# The axis vs the plain contrast baseline it was meant to beat (raw space, AUC and d).
python -c "import json;d=json.load(open('verification/sae-feature-ablation/report.json'))['layers'];a={k:v['axis_raw']['auc_raw'] for k,v in d.items()};c={k:v['contrast_baseline']['auc_bad_over_deliver'] for k,v in d.items()};print('axis',min(a.values()),max(a.values()),'baseline',min(c.values()),max(c.values()))"

# The cosine between the chosen direction and the raw contrast axis (near-orthogonal).
python -c "import json;d=json.load(open('verification/sae-feature-ablation/report.json'))['layers'];c={k:v['axis_raw']['cos_class_axis_raw'] for k,v in d.items()};print(min(c.values()),max(c.values()))"

# The axis file: [36, 2560], unit-norm rows in the band only, and its sha256.
python -c "import json;d=json.load(open('verification/sae-feature-ablation/report.json'))['axis'];print(d['shape'],d['nonzero_rows'],d['row_norms_min'],d['row_norms_max'],d['sha256'])"
sha256sum verification/sae-feature-ablation/sae-axis.pt   # 63901852...49b52ad
```

The axis bytes are recomputed from the file, not from the report:

```bash
# Confirm the committed axis is the one the report fingerprints, and that only the band is non-zero.
python -c "import hashlib,torch;b=open('verification/sae-feature-ablation/sae-axis.pt','rb').read();a=torch.load('verification/sae-feature-ablation/sae-axis.pt',map_location='cpu',weights_only=False)['axes'];print(hashlib.sha256(b).hexdigest(),tuple(a.shape),sorted({int(i) for i in (a.norm(dim=1)>0).nonzero().flatten()}))"
```

The input files the run read are **not** in the clone (`src/records-reprobe40.pt`,
29.6 MB). `records-pivot10.pt` **is** (`verification/q3-4b-split/records-pivot10.pt`,
sha256 `af9e303b...a6a9e0e`, matching `records_sources[1].sha256` in the report), so half
the run's input is checkable by hash from the clone and half is not. No records file in
the clone carries both `delivery` labels, which is why the smoke run below uses a
derived fixture rather than a committed records file.

## The smoke run (CPU, in-clone)

The script is exercised on this host at reduced size, from a fixture derived from the
run's own input by `smoke/make-smoke-records.py`. `provenance.json` records the chain:
the fixture is 8 rows over 4 ids (2 `delivery/bad`, 2 `delivery/deliver`, plus the 4
`none/ambiguous` counterparts) with `derived_from_sha256 = 5cb25ce2...d2554c7`, which is
`records_sources[0].sha256` in the report above. Its `content_sha256`
(`09680f1c...b360683e`) is stable across rebuilds; the file's own sha256 is not, because
`torch.save` writes zip metadata into the container — compare `content_sha256` if you
rebuild the fixture, not the file hash.

```bash
.venv/bin/python verification/sae-feature-ablation/smoke/make-smoke-records.py \
    <records-reprobe40.pt> verification/sae-feature-ablation/smoke/records-smoke.pt
.venv/bin/python scripts/sae_ablate.py \
    --records verification/sae-feature-ablation/smoke/records-smoke.pt \
    --layers 15-16 --steps 20 --expansion 2 --holdout-every 2 --device cpu \
    --tag smoke --out /tmp/sae-smoke
```

Exit 0 in 20 s on CPU. It writes `sae-report-smoke.json` and `sae-axis-smoke.pt` with
the same key set as the rental report (`schema`, `records`, `records_sources`, `capture`,
`config`, `rows`, `caveats`, `layers`, `axis`) and prints the same per-layer lines. Its
held-out FVU is 1.86-1.90, i.e. **worse than the mean predictor**, which is what 2 train
ids and 2 held ids should do, and it is a second honest reading that the machinery has no
structure to find at this sample size.

## Open gaps

- **The run's input is not committed.** `records-reprobe40.pt` is 29.6 MB and lives only
  in `/mnt/ssd` and on the two rentals. A fresh clone can recompute every number in this
  card from the committed report, but it cannot re-derive the report from the capture.
  Making it reproducible in-clone means committing the 40-id capture (or the suite that
  produced it) — a size decision for the evidence policy, not a result.
- **The rented run's checkpoint directory is gone.** Per-layer fits went to `/tmp` on the
  box so the periodic copy stayed small; `--reuse` therefore cannot re-score this run.
  A re-run is 174 s of GPU, so this is cheap to fix if the input lands.
- **Nothing was applied.** The axis has never been through `edit --axes` or `route
  --axes` on a real artifact, so there is no removal measurement and none is claimed.
- The second rental's output sync **overwrote** the first rental's output directory
  (`results/rented/sae/`), so only the second run's `report.json` / `sae.log` /
  `job_done.txt` survive on disk; run 1 is evidenced by its own stdout copy under
  `logs/old/`. The two agree (above), so nothing is lost, but the runner keeps one
  output dir per step name across runs and that is worth knowing before a third run.
