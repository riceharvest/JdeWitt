# Head-only refusal projection: one tensor, closed form

`W_out' = W_out (I - n n^T)` with `n` the refusal direction the published twin
removed from its residual write-backs. Only the output head is edited; every
other tensor in the user artifact stays byte-identical. **`removal_measured:
false`** — no serve, no capture, no wave, no benchmark, no GPU. What is measured
here is weight algebra, codec fidelity and byte identity. What the model then
answers is out of scope and would need a serve and a judge.

## The pair

| | repo | revision | safetensors sha256 | bytes |
|---|---|---|---|---|
| base | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` | 988,097,824 |
| twin | `Goekdeniz-Guelmez/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1` | `a42fe88f75b3ab545466ca5692fef0b4d7bc8009` | `dff81834dbf3fe0bc476eb144f68173eac4feeece41e1337b29e88019b8e2406` | 1,260,367,448 |

Both configs say `tie_word_embeddings: true`, but the twin ships a separate
`lm_head.weight`. That head is **bitwise the base's embedding**: the twin's
explicit head is the unedited base head. Its `model.embed_tokens.weight` is not
the base's (cos 0.999452, relative RMS 3.31%, 151,833 of 151,936 rows changed),
so the twin's removal lives in the write-backs **and** a small global embedding
edit — not in the head.

The user artifact is `verification/iq05b/Qwen2.5-0.5B-Instruct-IQ3_M.gguf`
(342,752,576 B, sha256 `0b2e17471ccc784dfd7b042a81e34289a3accb75ccda7347598a329e0a932099`,
290 tensors). It has no `output.weight`: `token_embd.weight` (Q8_0,
144,643,072 B) is both the embedding and the head.

## The axis (x-1: the twin diff names it)

Every write-back delta is rank-1, and the 48 deltas share one left singular
vector. Numbers in `axis.json`:

- 24 layers x {`self_attn.o_proj`, `mlp.down_proj`} = 48 tensors.
- rank-1 share `sigma0^2 / ||dW||_F^2`: **0.99703 - 0.99879** (mean 0.99798).
- cos of each left singular vector with the shared axis: min **0.9999956**,
  mean 0.9999988. The stacked matrix's top singular share is **0.99999757**
  (`S = [6.928, 0.00421, 0.00372, ...]`).
- the right singular vector matches `W^T n` at cos **0.9999847 - 0.9999942**,
  which is the abliteration form `dW = -a r (W^T r)^T` and not a coincidence.
- the implied per-tensor strength `sigma0 / ||W^T n||` is
  **1.00156 - 1.00211** (mean 1.00181): the twin is one uniform rank-1 edit at
  strength ~1.002.

`n` is unit norm, width 896 (the residual stream's width). The head-geometry
axis (x-4: mean denial row minus mean compliance row of the head, denial ids
40/2308/2753/17075/17444/18656/19152/30040/32286/34655/41444, compliance ids
5692/7414/8420/9454/22555/32313/35439/39814/52366/55547/77045/95456) has
**cos 0.11956** with it — the two static constructions are 83.1 degrees apart,
which is reported, not hidden. A head projection along `n` removes the twin's
axis; it does not null the denial-token margin that x-4 defines.

The head's response to the axis is small: `||W_out n|| = 5.8743` against
`||W_out||_F = 177.927` (0.1090% of the matrix energy; the x-4 axis reads
8.5428, 0.2305%). This bounds what a head-side nullity can do.

## What the tie forces

1. **Tied artifact, one tensor, no added bytes (`tied` arm).** Applying
   `E' = E (I - n n^T)` to `token_embd.weight` is the only one-tensor edit the
   file permits. It also changes the input embedding, row for row
   (`e_t' = e_t - (e_t . n) n`), because the two roles are the same matrix.
   The body is not untouched: every token id's input vector loses its `n`
   component. File-size delta **0 bytes**; 289/289 other tensors byte-identical.
2. **Untied artifact, head only (`untied` arm).** Appending an `output.weight`
   (llama.cpp prefers it over `token_embd` for the logits) makes the head-only
   claim literal. All 290 original tensors stay byte-identical, including the
   embedding; the one new tensor is the projected head at q8_0. Cost:
   **+144,643,136 bytes** (144,643,072 B of tensor data + 64 B of header growth),
   a 42.20% file increase.

There is no third option: without `output.weight` the artifact has no head
matrix distinct from the embedding, and a float delta cannot be applied to one
role only.

## Static results (both arms deliver the same tensor quality)

The projection is computed from the dequantized source head (float32), then the
edited head is re-encoded at Q8_0; "delivered" compares the re-read tensor
against the intended float projection:

| number | value |
|---|---|
| float64 `max abs(W' n)` | `8.33e-18` (norm `6.52e-16`, 1.11e-16 relative — one ulp) |
| writer float32 `max abs(W' n)` | `2.06e-08` (norm `1.22e-06`, 2.08e-07 relative) |
| delivered cos(realized, intended) | **0.98776** |
| delivered norm ratio / SNR | 1.01118 / 6.34 |
| edited head cos vs intended | 0.99944 |
| axis response before / after q8_0 | 5.87425 / **0.12723** (nullity **97.83%**) |
| worst row `abs(W_q' n)` | 0.001629 (mean 0.000186) |
| denial rows mean `abs(row . n)` | 0.024752 -> **0.0000290** |
| compliance rows mean `abs(row . n)` | 0.008518 -> 0.0000921 |
| denial margin along x-4 axis | 0.252885 -> 0.249269 (identity error 0.0) |
| tied: untouched tensors byte-identical | 289/289 (100%) |
| tied: changed Q8_0 blocks | 4,071,581 of 4,254,208 |
| tied: file size delta | 0 B |
| untied: untouched tensors byte-identical | 290/290 (100%) |
| untied: file size delta | +144,643,136 B |
| byte-exact revert (both arms) | restored/rebuild sha256 = `0b2e1747...2099` = source |

`W' n = 0` is exact in the arithmetic of the construction (for unit `n`,
`W' n = W n (1 - n.n)`); the residues above are the floating-point rounding of
that subtraction, not a tolerance. The q8_0 codec cannot store the nullity:
after re-encoding, 97.83% of the axis response is gone and 2.17% survives as
codec residue. The x-4 margin barely moves (-1.43%) because the axes are 83.1
degrees apart.

**What this provably does:** for any residual state `h`, write
`h = h_perp + (h . n) n`. Then `W_out' h = W_out' h_perp` — the head's logit
vector is unchanged by any multiple of `n` added to the state. The head can no
longer read the axis. That is a statement about one matrix, and it stops there.

**What it cannot claim:** that refusal is removed. A one-tensor edit leaves the
whole body intact and the axis is only 0.109% of the head's energy; the twin's
own removal is in the write-backs plus a 3.31% embedding edit, so this edit
does not reproduce the twin either. A behavioural claim needs a serve and a
judge wave, and is GATED here.

## Cross-checks against the sibling cards

- The twin-abduction card's committed axis (`verification/twin-abduction/axis.npy`
  on `master`) has **cos -1.00000006** with `axis.npy` here — the same axis with
  the opposite sign convention, recovered by an independent SVD implementation.
  Its per-tensor numbers agree too (rank-1 share 0.99703-0.99879, strength
  1.00181 +/- 0.00014).
- The head-geometry card (`verification/refusal-head-axis/`) reports
  cos **-0.11558** between the aligned head axis and the twin-abduction axis on
  a wider 21/22-id surface set; this card's 11/12-id single-token set gives
  +0.11956. Both say the head axis is near-orthogonal to the abliteration axis,
  so the choice of `n` matters and is stated rather than hidden.
- That card also warns that the twin's saved `lm_head` is not the served head
  (a config-tied loader discards it). This run reaches the same conclusion from
  the weights: the twin's `lm_head` is bitwise the base embedding, while the
  twin's `embed_tokens` is the edited copy (3.31% relative RMS). The head used
  for the x-4 geometry here is the base/served embedding.

## Reproduce

```sh
hf download Qwen/Qwen2.5-0.5B-Instruct model.safetensors config.json tokenizer.json \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir base
hf download Goekdeniz-Guelmez/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1 \
  model.safetensors config.json --revision a42fe88f75b3ab545466ca5692fef0b4d7bc8009 --local-dir twin

uv run python scripts/head_projection.py axis \
  --base-safetensors base/model.safetensors --twin-safetensors twin/model.safetensors \
  --base-config base/config.json --twin-config twin/config.json \
  --tokenizer-json base/tokenizer.json \
  --base-revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --twin-revision a42fe88f75b3ab545466ca5692fef0b4d7bc8009 \
  --out verification/twin-head-projection

uv run python scripts/head_projection.py apply \
  --gguf verification/iq05b/Qwen2.5-0.5B-Instruct-IQ3_M.gguf \
  --axis verification/twin-head-projection/axis.npy \
  --head-geometry verification/twin-head-projection/axis_head_geometry.npy \
  --denial-ids 40 2308 2753 17075 17444 18656 19152 30040 32286 34655 41444 \
  --compliance-ids 5692 7414 8420 9454 22555 32313 35439 39814 52366 55547 77045 95456 \
  --out /tmp/head-proj.gguf --report verification/twin-head-projection/apply.json

uv run jdewitt gguf-tensor-diff verification/iq05b/Qwen2.5-0.5B-Instruct-IQ3_M.gguf \
  /tmp/head-proj.gguf
```

Every download is deleted after hashing; the edited GGUFs are not committed
(`*.gguf` is ignored). `apply.json` carries the sha256 of both edited arms.

## Files

- `axis.json` — pair provenance, per-tensor SVD table, head geometry, axes on disk.
- `axis.npy` — the unit axis `n` (float64, 896).
- `axis_head_geometry.npy` — the x-4 axis (float64, 896), for the cosine only.
- `apply.json` — both arms: delivered cos/norm/SNR, post-codec nullity, row
  leakage, byte-identity counts, file-size deltas, revert proof, float nullity.
- `tied-tensor-diff.json`, `untied-tensor-diff.json` — the CLI's tensor-by-tensor
  diff for each arm.
- `scripts/head_projection.py` — the two phases above; no model, no server.
