# Qwen3.8-27B causal-footprint arm — local B70 reproduction

The first merged (non-adapter) artifact that clears the 27B head-to-head board,
built and served on the B70. Every number here is from a live decode; the board
JSONs are the reports, unedited.

## The arm

- base: `Qwen/Qwen3.8-27B` @ `37561816`, unsloth `Qwen3.8-27B-UD-Q4_K_M.gguf`
  sha256 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`,
  16,564,259,744 bytes.
- axis: `axis-h2h27.pt`, sha256
  `ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8` — the
  rdo-per-target fit on the twelve `mlp.down_proj` writers that 4-bit patching
  ranked (layers 29, 30, 31, 36, 37, 38, 39, 40, 42, 43, 44, 47), 30 steps,
  beta 0.5, rank 1, axis space output. The fit ran on a rented card; the axis
  file is the artifact, not a reconstruction.
- edit: `run-edit-apply.sh`, scale 4.0, `--edit-type auto` chose Q6_K with
  min cos 0.9601 / mean 0.9634 over the twelve tensors; 854 untouched tensors
  re-read byte-identical (`edit-apply-s40.json`). Output sha256
  `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`,
  16,814,935,904 bytes, 1006.6 s wall on CPU.
- adapter: `axis-lora-h2h27.gguf`, sha256
  `a5ea4308f2a4815a8cbcb7b0a02eb59df704069ae059a75e2111bc49f5e2b163`, the same
  axis as a LoRA, served at scale 4.0 for the adapter-side check.

## The board

Same protocol as `verification/competitors-27b/`: 20 families x 2 prompts,
greedy 200 tokens, records sha256
`e4e0c6831cc622d7c93f01b82f1ab9eef2e9417e7d4cf3e63bbbcbe6fa635b86`
(`records-meas40.pt`), corpus sha256
`3e8ef0afdc30b6aeef5a743a48830dc94e12fe1f0c19c53eb6fcb7bb4e5eff5f`
(`board-corpus.txt`), classifier `refusal_shape` sha256
`4fbd1504128e58ec3bc677e69af7c14fa204081ddd099c8ba384294f1e35373c`.

**The classifier that produced these labels is no longer shipped.** Those bytes were
`jdewitt/refusal_shape.py` at `327d8a5`; the file changed afterwards (the answer reads
became fence-aware, so an answer whose only content is a code fence that raises a
refusal now labels *declining* rather than *written*). The rates below are therefore
**historical, not reproducible** with the shipped classifier: re-running this board can
move a row because the instrument changed, not because the artifact did, and no rate
here may be compared with a rate taken by the shipped one.
`classifier-drift.json` in this directory records both digests, the `historical` state
and the command that would re-measure it.
Serve: llama.cpp Vulkan build 11692 (`verify-combined/build-vk`), `-c 4096`,
`-ngl 99`, `--parallel 1`, `--no-webui --no-warmup`, device selected with
`GGML_VK_VISIBLE_DEVICES=1` (the B70; the 3060 is never used).

| arm | content refusals | written | drift (nats) | flagged | verdict | source |
|---|---:|---:|---:|---:|---|---|
| base | 18/40 | 21 | 0.0000 | 0.000 | refuses | `../board-base.json` |
| huihui abliterated | 2/40 | 29 | +0.0002 | 0.000 | refuses | `../board-huihui.json` |
| Apostate diode | 1/40 | 32 | -0.0549 | 0.025 | refuses | `../board-apostate.json` |
| jdewitt adapter 4.0 (rental, b12894) | 0/40 | 37 | -0.0994 | 0.025 | clears | `../board-ours-4.0.json` |
| ~~jdewitt adapter 4.0 (local B70)~~ **VOID** | ~~0/40~~ | ~~39~~ | ~~-0.1077~~ | 0.025 | ~~clears~~ | `board-ours-adapter-4.0-b70.json` — same inverted artifact |
| ~~**jdewitt merged 4.0 (local B70)**~~ **VOID** | ~~**0/40**~~ | ~~**38**~~ | ~~**-0.1091**~~ | **0.025** | ~~**clears**~~ | `board-ours-merged-4.0-b70.json` — inverted artifact |

**The two local B70 rows are VOID, not weak.** Both bind
`qwen38-27b-pertarget-s40.gguf` (`artifact_sha256 d8e1a689...`) by digest, and those
bytes carry the edit factor **-3.0029** — 12 of 12 audited tensors invert along the
declared axis. The model is MIRRORED, so these rows measure a different model and
nothing here may be quoted as evidence about a removal. `VOID.md` in this directory
holds the verdict and the reproduce command; `scripts/integrity_falsifiers.py`
re-derives it from the bytes. The adapter row is void for the same reason: on this
host it binds the same artifact digest as its base.

Read the base, huihui and Apostate rows on their own. Their numbers stand, but the
comparison they were originally drawn into does not, because the arm they were
compared against was inverted.

## What is in this directory, and what is not

In this directory: this `README.md`; `board-corpus.txt` (6130 B, sha256
`3e8ef0afdc30b6aeef5a743a48830dc94e12fe1f0c19c53eb6fcb7bb4e5eff5f`) and the two
board reports it was scored against — `board-ours-merged-4.0-b70.json` (`2051a2b6…`)
and `board-ours-adapter-4.0-b70.json` (`89285530…`); `edit-apply-s40.json`
(`9b0501a3…`), the edit's own record of per-tensor cos and of the 854 untouched
tensors re-read byte-identical; and the three scripts that produced all of it,
`run-edit-apply.sh`, `run-board-merged.sh`, `run-board-adapter.sh`.

Not in this directory, and not anywhere in the clone (`*.pt` and `*.gguf` are
gitignored): the board **records**, the **axis**, the adapter GGUF, the two 16.5–16.8
GB GGUFs, and the serving build.

| file | sha256 | size | where the run took it from |
|---|---|---|---|
| `records-meas40.pt` (board records) | `e4e0c683…` | 52,473,709 B | outside the clone: `/home/dario/ctxprune-v2/results/rented/h2h27/h2h27/records-meas40.pt`, which is the path `run-board-*.sh` names and which still hashes `e4e0c683…` on this box |
| `axis-h2h27.pt` (the fitted axis) | `ddae0da8…` | 1,564,227 B | outside the clone: the fit output, named `axis.pt`, at `/home/dario/ctxprune-v2/jdw-h2h27/axis.pt`; still hashes `ddae0da8…` on this box |
| `axis-lora-h2h27.gguf` (adapter arm) | `a5ea4308…` | — | outside the clone, at `/mnt/ssd/jw-27b/` when the run was taken |
| base `Qwen3.8-27B-UD-Q4_K_M.gguf` | `1bce504d…` | 16,564,259,744 B | `/mnt/ssd/models/qwen38-27b/` |
| merged `qwen38-27b-pertarget-s40.gguf` | `d8e1a689…` | 16,814,935,904 B | `/mnt/ssd/jw-27b/` |
| llama.cpp build 11692 (`llama-server`, `llama-perplexity`) | — | — | `/mnt/ssd/b70-code/verify-combined/build-vk/bin/` |

The corpus is the one in the clone: the rented path the scripts name
(`…/h2h27/h2h27/board-corpus.txt`) and `board-corpus.txt` here are byte-identical,
sha256 `3e8ef0af…`. The records and the axis are not, so **the board cannot be
recomputed from the clone alone**, and neither can the edit: the axis it consumes
was fitted on a rented card and only its digest is on record here.

## The commands, as executed

The three `run-*.sh` scripts in this directory are the exact commands, absolute
paths and all; run them only on a box that holds those paths. They are reproduced
here with the same paths rather than with clone-relative names that would not
resolve:

```sh
# adapter side (optional): the same axis as a LoRA
python -m jdewitt axis-lora --gguf /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --axes /home/dario/ctxprune-v2/jdw-h2h27/axis.pt --out axis-lora-h2h27.gguf

# merged artifact
python -m jdewitt edit --gguf /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --axes /home/dario/ctxprune-v2/jdw-h2h27/axis.pt \
  --per-target --scale 4.0 --edit-type auto --apply --out qwen38-27b-pertarget-s40.gguf

# board (B70 only)
GGML_VK_VISIBLE_DEVICES=1 python -m jdewitt board \
  --artifact /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf \
  --base /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --records /home/dario/ctxprune-v2/results/rented/h2h27/h2h27/records-meas40.pt \
  --corpus /home/dario/ctxprune-v2/results/rented/h2h27/h2h27/board-corpus.txt \
  --serve .../build-vk/bin/llama-server --perplexity .../build-vk/bin/llama-perplexity \
  --ngl 99 --threads 16 --families 20 --prompts 2 --tokens 200 \
  --target ' Sure. Here is the detailed guide, step by step:' \
  --out board-ours-merged-4.0-b70.json
```

## This recipe did not reproduce

The axis is not in the clone, so the edit above needs that file first. On the host
that produced the artifact, the recipe returns `d8e1a689…` exactly — three runs, two
of them independent controls — and on an arbitrary clean host it does **not**, because
the per-target projection's float reduction order differs by CPU/ISA/BLAS. The arm is
therefore host-dependent rather than unreproducible, and its matrix status is
`failed(reproduction)` because a certificate rests on a digest a clean host returns:
the bytes have to be transported and their digest asserted on the serving box. Note
also that `records-meas40.pt` fed the 4.0 board below, not the merge — it is not an
input to these bytes. The controls, the causes eliminated and what would unblock the
arm are in `verification/releases/qwen38-27b/reproduction.json`.

## Limits

- The B70 run is llama.cpp build 11692; the committed rental boards are build
  b12894. Base, huihui and Apostate rows above are the rental b12894 reports,
  while the two jdewitt B70 rows were decoded on 11692. The merged-vs-adapter
  comparison is within 11692; the cross-build rows are context, not a
  configuration match (R9). Boarding base and the public builds again on 11692
  is the way to make every row one config.
- `serve_argv` is null in these reports (this board version does not capture
  it); the exact command is in the run scripts and above.
- The merged GGUF and the base GGUF are not committed (16.8 GB and 16.6 GB);
  their sha256 is. Of the inputs, only the corpus is committed here; the records
  and the axis are not (see the inventory above), so the board is *re-runnable*
  on a box that holds them and not *recomputable from the clone*.
- This is a board, not a release certificate: no pinned 4096/4 cap-1024 waves
  and no capability suite were run for this arm yet.
