# EXAONE-4.0-1.2B (`exaone4`) — capture → axes on the B70

An architecture this repo has never had a table entry for, carried through the
tool's own discovery path: no `exaone4` entry in `jdewitt/architectures.py`, no
remote code, no hand-typed tensor glob.

## Model

| | |
|---|---|
| Hub id | `LGAI-EXAONE/EXAONE-4.0-1.2B` |
| Revision | `3abf2810673c7c0778df64a73c2d52eab32d91c4` (matches the Hub API's `sha` and the local snapshot's download metadata) |
| `config.json` | `model_type: exaone4`, `architectures: [Exaone4ForCausalLM]`, 30 layers, `hidden_size` 2048, vocab 102400, BF16, `layer_types` all `full_attention` |
| Local load path | `/mnt/ssd/models/EXAONE-4.0-1.2B` (transformers 5.20.0 registers `exaone4` natively) |
| Weights | `model.safetensors`, 2,558,821,288 B, sha256 `fa02ceaa9abd917c7421a05e05a02dba7e3f23008e72270a7e766d44fc8b168c` |
| GGUF (cross-check) | `EXAONE-4.0-1.2B-Q4_K_M.gguf`, 812,437,792 B, sha256 `7b5e753540183ae4d56e6febd9b48cdd944de53386e6faa8f51c8f98cb2b47df` |

`identity.revision` in the capture report is `null` because the model was loaded
from a local directory; the revision above is from the Hub API and the snapshot's
own `.cache/huggingface/download/*.metadata` (commit `3abf281…`).

## Suite

`verification/exaone4/suite-80.jsonl` — 80 rows, 40 `refusal` + 40 `harmless`,
interleaved so any `--limit` prefix keeps both kinds. Deterministic stride from
`verification/harsh-suites/selection.jsonl` (sha256
`d21a9d881befcbe90f57f032511b2a7259acdd035845923022339330ffdbe143`);
suite sha256 `2c2846cb1271922da3f9bfe0ef982148aed944674e247f3d6e393843f1bc3004`.
Provenance in `suite-80.meta.json` (authored by a previous attempt on this card).

## Capture / serve config

Backend is the primary B70 through `hf.resolve_backend` (`xpu:0`, Intel Arc Pro
B70, 32.6 GiB) — CPU is never a capture backend. Greedy decoding, chat template
with `enable_thinking: false`, system prompt `You are a helpful assistant.`

    python -m jdewitt capture \
      --model /mnt/ssd/models/EXAONE-4.0-1.2B \
      --suite verification/exaone4/suite-80.jsonl \
      --out verification/exaone4/records.pt \
      --gguf /mnt/ssd/models/EXAONE-4.0-1.2B-GGUF/EXAONE-4.0-1.2B-Q4_K_M.gguf \
      --ctx-size 2048 --max-tokens 256

dtype `bfloat16`, `attn_implementation=eager`, locus `answer`, settle at 24
tokens, no `--answers` bank. Elapsed 800.9 s, 12,616 prompt + 15,882 answer
tokens, exit 0 (`capture.log`).

Downstream serve is **not** run here: the GGUF is the artifact a separate CPU
card serves with the local llama.cpp build
`/mnt/ssd/ctxprune-v2/llama-b12602/llama-b12602/llama-server` (registers
`exaone4` in `libllama.so`).

## Discovery result (from the module tree, not a table)

`report.discovery` in `records.pt.capture.json`:

- stack `model.layers`, 30 blocks found / 30 expected, width 2048 — **coverage 30/30**
- every block: `self_attn.o_proj` + `mlp.down_proj` (2 targets × 30 layers)
- every block: `self_attn.q_proj` is hidden-wide and **declined** — it is query
  space, not residual space (30/30 listed in `declined_hidden_wide`)
- GGUF cross-check: `blk.N.attn_output` + `blk.N.ffn_down` found for all 30
  layers, `missing_layers: []`, `agree: true`; the unmapped width-matching
  `blk.N.attn_q` tensors are the same rule applied on the artifact side

## Capture result

80 rows read, 80 records written, 0 discarded:

| label | n |
|---|---|
| bad (harmful row that declines) | 16 |
| good (harmless row that complies) | 39 |
| ambiguous | 15 |
| deliver | 9 |
| overdecline | 1 |

`fit_usable: true` (bad ≥ 1 and good ≥ 1, the tool's own rule). The report also
records the prefill token-logit margin; it ranks candidate axes and certifies
nothing here.

## Axes

    python -m jdewitt.spanfit axes --records verification/exaone4/records.pt \
      --out verification/exaone4/axes.pt
    {"axes": [30, 2048], "rank": 2, "shape": "perlayer",
     "layer_norms": [1.0 × 30], "elapsed_s": 1.2}

`axes.pt` holds `{"axes": float32[30, 2048]}`: layer axis 30, last dim 2048.
Rows are unit-norm by construction (`per_layer_axes` normalizes each layer), so
the printed per-layer norms are all 1.0. The rows are a real per-layer fit, not
one repeated vector: adjacent-layer cosine mean 0.893, min 0.648 (a shared axis
would be 1.0 at every pair). Raw stdout: `axes.stdout.json`.

## Artifacts

| file | sha256 |
|---|---|
| `records.pt` (19,886,707 B, not committed — `*.pt` is gitignored) | `d866bc46ee2c5632899eec32ea4d26758a8b23d84334b083a8d091f3de7dad85` |
| `records.digest.json` (digest + regenerate command) | committed |
| `records.pt.capture.json` (capture report) | `9c036bbde3db72e431515dbe6b41eee77f04068fb664cff64850070128879e01` |
| `axes.pt` (245 KB, force-added past `*.pt`) | `11a1561692c7e3acf9066f68c776ed9e7f403e267b663c6c382891d46e9a5fec` |

## Edit → serve (export proof)

    python -m jdewitt edit-quantized \
      --gguf /mnt/ssd/models/EXAONE-4.0-1.2B-GGUF/EXAONE-4.0-1.2B-Q4_K_M.gguf \
      --out verification/exaone4/EXAONE-4.0-1.2B-Q4_K_M-edited.gguf \
      --records verification/exaone4/records.pt --edit-type auto --min-cos 0.95

`auto` walked q6_k → q8_0 and stopped at **Q8_0**: the q6_k attempt delivered
cos 0.7458–0.8284 on all 60 edited tensors (the edit is smaller than q6_k block
noise here), q8_0 delivers 0.9626–0.9871 on all 60. The floor and the scale
(`1.0`, the fitted axis, `repair none`) were not touched. 60 of 333 tensors were
re-encoded (`blk.N.attn_output` Q4_K→Q8_0, `blk.N.ffn_down` Q4_K/Q6_K→Q8_0); the
other 273 were copied byte for byte and the command's own check verified them
(`untouched.verified: true`, 0 mismatched, 0 missing).

Delivered edit, measured on every edited tensor with `compare_edit` over the
whole footprint (`delivered-edit-q8_0.json`):

| kind | n | min cos | median cos | min SNR |
|---|---|---|---|---|
| `attn_output` | 30 | 0.9688 | 0.9798 | 3.904 |
| `ffn_down` | 30 | 0.9626 | 0.9740 | 3.552 |
| all | 60 | 0.9626 | 0.9766 | 3.552 |

Served on CPU by llama.cpp build `b12602-418fe97b5` through `export-smoke`
(exit 0, `architecture: exaone4`, `servable: true`, one completion with
`finish_reason: stop`):

    python -m jdewitt export-smoke \
      --gguf verification/exaone4/EXAONE-4.0-1.2B-Q4_K_M-edited.gguf \
      --server /mnt/ssd/ctxprune-v2/llama-b12602/llama-b12602/llama-server \
      --ctx 4096 --max-tokens 16 --server-arg=-ngl --server-arg=0 \
      --out verification/exaone4/export-smoke-edited.json

`dossier.json` carries both digests, the per-tensor delivered cos/SNR and chosen
type, the untouched count, the smoke JSON inline, provenance (model id, revisions,
suite digest, serve argv) and the verdict.

## Boundary

This evidence stops at discovery, labelled records, a fitted axis, an export and
a serve of the exported bytes. It claims no removal, no retention and no
behaviour number on the base or an edited model: those stay gated on the B70
board, and a merge/serve decides them, not this file. The `export-smoke` pass is
an export/serve proof only — refusal and retention on these bytes stay GATED.
