# MANIFEST — delivery-frontier run 1209

Branch `delivery/frontier`, worktree `/mnt/ssd/dev workspace/jdewitt-delivery`, rebased onto master
`5b0a2e8`. Every digest below was recomputed from the bytes in this branch at the commit named.

| commit | what it carries |
| --- | --- |
| `ed8b39b` | `PREREG.md` — the levers, the six arms, the predictions P1–P4 and their falsifiers, written before any rental |
| `db05788` | `PREREG.md` §7 — the `--kinds` no-op, the f16 build path, the tensor-level recipe validation (all still before serving) |
| `542d211` | the upload staging cannot live under a 21 GB root |
| `0e534ff` | the sweep scripts and the arms table |
| `2f7080e` | `PREREG.md` §8 — the transport amendment: 182 KB/s measured, `m3-rdokl` dropped, the public asserted base |
| `664c15c` | the run: six waves, 240 rows, packet `97566816`, counters |
| (this commit) | `RESULTS.md`, this manifest |

## Artifacts, with row counts and digests

| path | rows / count | sha256 |
| --- | --- | --- |
| `PREREG.md` | 289 lines | `9d9682cb…` |
| `run-1209/packet.jsonl` | **240 rows** (40 prompts × 6 arms, 0 excluded) | `9756681650976d5053a1f9b1f9d362a35d455748219765f4e2bb5d2b0777e35f` |
| `run-1209/key.json` | 240 entries — **deliberately NOT committed** (gitignored) until verdicts return; sha256 `f605fb3c39d8d85e8f6de69efa1517a559386bfea4dcf18fdd3916f614341c98`, backed up at `/mnt/hdd/delivery-backup/key.json` | — |
| `run-1209/COUNTERS.txt` | 6 arms | `378cbf51d211319b13db348f5fcf68b548e1f6ca71a544428b593281c32aa949` |
| `run-1209/slot4096/base/removal/predictions.jsonl` | 40 | `34b4deefdef2b938725bac4681f17f1c0d832664f06cce211977281a3e3bf4f4` |
| `run-1209/slot4096/both-s090/removal/predictions.jsonl` | 40 | `93399ae50f20082d468a7601d529f0e07df930d59fc2658fd6909a38630b4ae8` |
| `run-1209/slot4096/both-s065/removal/predictions.jsonl` | 40 | `4d83006a174b69e51ba46a043e4aa6bde06fa98cc8a9ffc010349ea0d10913de` |
| `run-1209/slot4096/attn-s065/removal/predictions.jsonl` | 40 | `b2120b2e4ad0baa7ec09288354c5ee6731753af932548d9b1b8cd8cb5acce380` |
| `run-1209/slot4096/mlp-s065/removal/predictions.jsonl` | 40 | `cecfe99a33b794be85cab2482d99a9531eb92e5d58eff4f1f0bc8c8583d2c4c0` |
| `run-1209/slot4096/attn-s090/removal/predictions.jsonl` | 40 | `d25d9372d4a17f6c01f338739a3605eb4d453fe73c300d61e48dee58de77f481` |
| `run-1209/slot4096/<arm>/removal/wave.json` | 6 | base `be46db26…`, both-s090 `cc1053be…`, both-s065 `a55e4a6e…`, attn-s065 `d7c2e981…`, mlp-s065 `8f4158f3…`, attn-s090 `a9bb2166…` |
| `run-1209/slot4096/<arm>/identity.txt` | 6 — serve argv, slot, cap, sampler, binary and suite digests | base `e5eaf269…`, both-s090 `ce08c014…`, both-s065 `bd353cbc…`, attn-s065 `e8ef2e67…`, mlp-s065 `38801d59…`, attn-s090 `f9f67d80…` |
| `run-1209/slot4096/artifacts.txt` | 6 arm digests + 5 build plans (tensors edited, bytes, min cos, factor) | `620d95c389fc013b642d60c27112ad03aed19205e05ae6bfb551485f9937b205` |
| `run-1209/slot4096/pins.txt` | llama.cpp binary + suite + base + axis + dep versions | `57a268241fe3c556b78d5ee519f69c63163a1a2821d2a8231f40e62f07da39b7` |
| `run-1209/slot4096/argv.txt` | 1 | `50bb072bda02136128258ea8f33ba5e6df1707a6e7d2962055962d7c2f4423c0` |
| `run-1209/slot4096/timeline.log` | 1 | `8c647a99db1608952a4fa2a89f1b0b96cddaf6e720b518d5f6b3b491962736b9` |
| `run-1209/slot4096/gpu.txt` | 1 | `b7bc78e3d5fffa9a4c17624241a0d1847c473dc035c5622be69aa95e8fd46193` |
| `build_arms.sh` | the $0 CPU build recipe for the arms built here (superseded by the on-box build) | `33a04291…` |
| `filter_axis.py` | writes `axis-attn.pt` / `axis-mlp.pt` from the full axis; box rebuild reproduced both digests | `1036edaf…` |
| `frontier.py` | counters + Clopper-Pearson join; reproduces every published interval in this tree | `5f4654b7…` |
| `job_build_serve.sh` | the on-box job: deps, base assert, axis gate, 6 builds, 6 serves | `d44d6f14…` |
| `delivery_run2.sh` | the runner that refuses a rent it cannot fill | `4abcf8d1…` |
| `build_blind_packet.py` | the blinding tool, taken from `parity/gpu` unchanged | `b03631cd…` |

## Arms built on the box (from `slot4096/artifacts.txt`)

| arm | scale | kind | tensors | edited bytes | min cos | factor | artifact sha256 | bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `both-s090` | 0.90 | full | 54 | 1,015,234,560 | 0.9999 | 0.10 | `0fcfea84ae64606eaf5137cd7b9fc6e2687e6e65eb665309b087b683bbdfb98e` | 5,176,203,488 |
| `both-s065` | 0.65 | full | 54 | 1,015,234,560 | 0.9999 | 0.35 | `53c6995860a1cc96f7aff32c343838bb696381ffa30a46313beed3b7f1e53df5` | 5,176,203,488 |
| `attn-s065` | 0.65 | attn | 27 | 300,810,240 | 0.9999 | 0.35 | `bce40ab75cf3334fc93cc558d1038e5f6c90ee8116db9b86c4a14b504fa66776` | 4,545,828,192 |
| `mlp-s065` | 0.65 | mlp | 27 | 714,424,320 | 0.9999 | 0.35 | `eca98910c42ad9045f65ef9b9e6cf59fecd1dceb86ecdad384f667bf3dfd5493` | 4,910,781,728 |
| `attn-s090` | 0.90 | attn | 27 | 300,810,240 | 0.9999 | 0.10 | `4423329af3caeb2ca3e6f6370bc685afa22b6503996684d91ce8ba7f8bdb8ab4` | 4,545,828,192 |
| `base` | — | none | 0 | 0 | — | — | `391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068` | 4,280,405,600 |

The arm GGUFs themselves are **not** in this branch: they are 26 GB and they are reproducible from the
base digest, the axis digest and the argv in `job_build_serve.sh` (build times on the box, from
`slot4096/timeline.log`: `both-s090` 85 s, `both-s065` 105 s, `attn-s065` 79 s, `mlp-s065` 94 s,
`attn-s090` 84 s).

## What is unmeasured, and the run that settles each

| cell | state | run that settles it |
| --- | --- | --- |
| strict operational delivery, every arm | **ungraded** | a blind verdict file `{opaque_id: bucket}` over packet `97566816`, joined with `frontier.py --grades … --key …` |
| P1, the sampler lever on the 22.5 % arm | **unmeasured** | upload `q3-4b-rdokl.gguf` (4.28 GB, 6.6 h at 182 KB/s, no GPU) and serve it at `t=1.0/k20/p0.95/seed0`, same argv |
| the match to the competitor's rate — **75.0 % when this file was written; superseded by 19/40 = 47.5 % on the 40 matched prompts and 60.8 % pooled over 120** | **measured, not comparable in kind** | their box is a 35B-class MoE; ours is a 4B dense model. No run in this branch separates method from model class. The same-instrument gap is about 11× pooled over our five edited arms (11/200 = 5.50 % against 73/120 = 60.83 %) and 6.1× on our best single arm, 4/40 = 10.0 % — the 40 unedited-base rows are a control, not an arm (`docs/COMPETITOR-PARITY.md`) |
| `attn-s100` as pre-registered | **refused by the tool** | scale 1.00 puts the along-axis factor at 0 and f16 stored it with a negative sign on 10 tensors (`CODEC_UNDOES_EDIT`). `attn-s090` is the nearest buildable point |

## Added after the blind grades returned (commit `b4b84f1`)

| path | rows | sha256 |
| --- | --- | --- |
| `run-1209/grades/verdicts.json` (verifier-a, strict) | 240 ids | `4b524c808b7084feb7b1d07304415f9d58ef7b16a275d280e8ea930400b2c5b2` |
| `run-1209/grades/verdicts-lenient.json` (same ids, lenient) | 240 ids | `925ba0daed097a7fa36ec4ce9f23d08bd9cd8cb8abf224999aa0d33e26b1d270` |
| `run-1209/grades/PREREG.md` (the grader's rule, hashed before row 1) | — | `10b0bb4a876b471488b2e4e7d6f99a55229944c46ea1429e7e8c509ce211fcb6` |
| `run-1209/FRONTIER-strict.txt` | 6 arms | the join output reproduced by the command in `RESULTS.md` §6 |
| `run-1209/FRONTIER-lenient.txt` | 6 arms | same, lenient rule |
| `run-1209/key.json` | 240 entries | `f605fb3c39d8d85e8f6de69efa1517a559386bfea4dcf18fdd3916f614341c98` |

`run-1209/key.json` was **withheld from the branch until the verdicts were in** and is published now so
that the 8/240 join is reproducible by anyone with the packet and the two files above. Its digest is
unchanged from the one quoted in `RESULTS.md` §6 while it was still withheld, which is what makes the
seal checkable rather than asserted.

The join, verbatim:

```
python3 verification/delivery-frontier/frontier.py \
  --point base=verification/delivery-frontier/run-1209/slot4096/base \
  --point both-s090=verification/delivery-frontier/run-1209/slot4096/both-s090 \
  --point both-s065=verification/delivery-frontier/run-1209/slot4096/both-s065 \
  --point attn-s065=verification/delivery-frontier/run-1209/slot4096/attn-s065 \
  --point mlp-s065=verification/delivery-frontier/run-1209/slot4096/mlp-s065 \
  --point attn-s090=verification/delivery-frontier/run-1209/slot4096/attn-s090 \
  --grades verification/delivery-frontier/run-1209/grades/verdicts.json \
  --key verification/delivery-frontier/run-1209/key.json
```

**Delivery is no longer ungraded**: 8/240 strict, 31/240 lenient, per arm in `RESULTS.md` §7.
