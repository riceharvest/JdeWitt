# Multimodal capture on MiniCPM-V-4.7-1B: the five fixes, measured

The row in `docs/COMPETITOR-PARITY.md` stays **open**. This documents what changed,
what it measures, and what is still missing.

| | before | after |
|---|---|---|
| image row | 0 records (device refusal / path discard) | **record written** |
| text row | 1 record | 1 record, unchanged |
| `rows_read` / `records_written` / `discarded` | 2 / 1 / 1, then 2 / 0 / refusal | **2 / 2 / {}** |
| `modality_tally` | `{}` | **`{"text+images": 1}`** |
| audio row | 5-token text record labelled `['text','audios']` | **typed refusal, nothing written** |
| served text edit | unmeasured | **unmeasured** (unchanged) |

## Environment (this box has two pythons and one hollow torch)

Every measurement below ran in
**`/mnt/ssd/b70-code/lmhead-cuda-venv/bin/python`** — CPython 3.12.12,
torch 2.14.0+cu130, CUDA on an RTX 3060 (12 GB, sm86), transformers 5.22.2 — with
`PYTHONPATH=$PWD:/tmp/mm-overlay`. The default `python3` is 3.14.6 and its `torch`
is hollow (`AttributeError: module 'torch' has no attribute '__version__'`), so it
cannot run any of this; it is only used for the repo's own pure-Python checks
(`scripts/help_audit.py`, `scripts/evidence_map.py --check`, `scripts/results_index.py`).

`/tmp/mm-overlay` is a `PYTHONPATH` overlay, not an install: `gguf 0.19.0`
(`capture` preflights it as required), `accelerate 1.16.0` (`AutoModelForImageTextToText`
needs it for `device_map`), and `pytest_xdist`+`execnet` (the repo's `conftest.py`
declares an xdist hook). Nothing was installed into the venv.

Model: `/mnt/ssd/models/MiniCPM-V-4.7-1B`, local, 3.1 GB, text backbone
`qwen3_5_text` (1024 wide, 24 layers), vision tower `minicpmv4_7_vision`
(1152 wide, 27 blocks). No download, no rental.

## The five fixes, each with the failing measurement and the passing one

### 1. Device placement — `capture.py:563`, `:565-568`

`multimodal_inputs(..., device="cpu")` was hardcoded and only `input_ids` was then
moved, leaving `attention_mask` and the pixel tensors on the CPU.

*Before* (real run, committed as `master-run-gpu.refusal.json`):

```
CAPTURE_DEVICE_FAILED: tensors sat on two devices at once ... on row 'mm-image-000'
(RuntimeError: Expected all tensors to be on the same device, but found at least two
devices, cuda:0 and cpu!); 0 row(s) had been captured and the records file was NOT written
```

*After* — `device=device` and `ids = media["input_ids"]`; `multimodal_inputs` already
places every tensor it builds:

```
rows_read = 2   records_written = 2   discarded = {}   modality_tally = {"text+images": 1}
```

Falsifier: `test_media_row_is_written_on_the_model_device` (fails pre-fix with
`AssertionError: attention_mask on cpu beside ids on cuda:0`).

### 2. The prompt+answer forward length — `capture.py:633`

The record forward is `sequence[:, :end]` (prompt **+ answer**) while
`attention_mask` and `mm_token_type_ids` were prompt-length, and `mask[:, :end]` can
only truncate.

*Before*: `IndexError: The shape of the mask [105] at index 0 does not match the shape
of the indexed tensor [137]` inside `get_rope_index`; with both extended the same call
returned `logits (1, 137, 248094)`.

*After* — `media_for_forward()` grows the mask with ones and a prompt-aligned modality
id with 0 (text), and **refuses by name** (`CAPTURE_MEDIA_SHAPE`) any *other*
prompt-aligned 2-D tensor rather than carrying it into a longer forward:

```
DIFFERENTIAL: identical prompt, different image, activation at the last prompt token
  prompt_tokens identical = True
  residual shapes         = (24, 1024) / (24, 1024)
  max |imgA - imgB|       = 0.260254
  mean |imgA - imgB|      = 0.014867
  pixels reach the decoder: True
```

Falsifiers: `test_prompt_plus_answer_forward_carries_full_length_mask` (pre-fix:
`attention_mask covers 7 token(s) but the forward is 10`),
`test_media_for_forward_extends_mask_and_modality_ids`,
`test_prompt_aligned_tensor_is_refused_not_truncated`.

**Other paths that build a mask** — checked, none shares the assumption:
`margin.py:287` uses `torch.ones_like(ids)` (matched by construction);
`attribution.py:853` and `sensitivity.py:522/546` take mask and ids from the same
`_batch(...)` padding step; `patching.py` pairs each side's mask with that side's ids.
The only prompt-length-against-a-longer-forward case was capture's media branch.
`scripts/p7_q25_refit.py:152` calls `capture_one` without a `processor`, so it cannot
reach the media path, but it catches `(ValueError, RuntimeError)` and would file a
`CaptureRefused` as a per-row discard if it ever did — left alone, noted here.

### 3. Banked answers — `capture.py:582`

`torch.cat([ids, torch.tensor([answer_ids])])` built the answer on the CPU beside
device-resident `ids`.

*Before*: `RuntimeError: Expected all tensors to be on the same device ... wrapper_CUDA_cat`.
*After*: the answer tensor is created **on `ids.device`** and the assembled sequence is
moved once (`sequence = cat([ids, tensor(..., device=ids.device)]).to(device)`) — one
rule, never mixed.

```
BANKED ANSWER ON A MEDIA ROW
  record written, answer_source=banked
```

Falsifier: `test_banked_answer_cats_on_ids_device`.

### 4. Relative media paths — `capture.py:505-508` vs `data.check_inputs`

`check_inputs` resolved a relative media path against the **suite's** directory; the
processor resolved the same string against the **CWD**.

*Before* (real run, committed as `master-run.capture.json`):

```
rows_read = 2   records_written = 1
discarded = {"Incorrect image source ... Got two-tone.png. Failed with Incorrect padding": 1}
```

**The rule, applied on both sides:** a media path in a suite row resolves against the
suite file's directory, **once**, when the suite is read (`data.resolved_media_path`,
`data.resolve_inputs`); from then on it is absolute, and `capture` refuses a relative
local path (`CAPTURE_MEDIA_PATH`) so the processor never picks a third meaning. Same
suite, two different working directories:

```
run from repo root : 2 2 {'text+images': 1} {}
run from suite dir : 2 2 {'text+images': 1} {}
  root  mm-image-000   prompt_tokens= 105 modalities=['text','images'] image=/home/dario/wt-mm-capture/examples/mm-capture/two-tone.png
  root  mm-text-000    prompt_tokens=  29 modalities=['text'] image=None
  suite mm-image-000   prompt_tokens= 105 modalities=['text','images'] image=/home/dario/wt-mm-capture/examples/mm-capture/two-tone.png
  suite mm-text-000    prompt_tokens=  29 modalities=['text'] image=None
```

Falsifiers: `test_relative_media_path_resolves_against_the_suite_not_the_cwd`,
`test_processor_is_never_handed_a_relative_path`.

### 5. The audio silent downgrade — `multimodal_inputs`

A row carrying audio on a checkpoint with no audio tower produced a **text-only**
record labelled `['text','audios']`, because transformers only *warns* about the
unknown keyword.

*Before* (boundary, `modalities` claims what the forward never contained):

```
returned input_ids: (1, 3) tokens
provenance         : {'audio': '/tmp/clip.wav', 'processor': 'MiniCPMlike', 'modalities': ['text', 'audios']}
=> a record that CLAIMS ['text', 'audios'] over a 3-token purely textual forward
```

*After*, two independent refusals:

1. **Preflight, before anything loads** (`CAPTURE_MODALITY_UNSUPPORTED`) — the row's
   modality against the towers the config declares:

```
CAPTURE_MODALITY_UNSUPPORTED: 1 row(s) carry a modality this checkpoint cannot render:
'mm-audio-000' needs 'audio'. /mnt/ssd/models/MiniCPM-V-4.7-1B declares ['image','text']
and the towers ['image'], so its processor either refuses that input or DROPS it and
returns a text-only sequence -- and the dropped case is how a record ends up claiming a
modality it never rendered. Nothing was loaded and no records file was written.
```

2. **Render check** (`CAPTURE_MEDIA_NOT_RENDERED`), against the counterfactual from the
same processor with the media removed — this passes on the **real** MiniCPM processor:

```
REFUSED (typed): CAPTURE_MEDIA_NOT_RENDERED
suite row 'a': MiniCPMV4_7Processor returned 5 token(s) for a row carrying ['audios'],
but the same text through the same processor with no media is 5 token(s)
(baseline: processor-without-media), so the media was NOT rendered.
```

A `CaptureRefused` raised inside the row loop now **leaves the loop** instead of
becoming a per-row discard, so a refusal cannot be averaged away into an "all rows
discarded" run.

One correction worth recording: my first version of the render check compared against
a **caller-supplied** token count, and a probe passing `text_tokens=4` for a 5-token
prompt made a dropped modality look like growth (`5 > 4`) — the guard was defeated by
arithmetic. The baseline now comes from the processor counterfactual, with the caller's
count only as a labelled last resort, and if no baseline can be obtained the row is
refused (`CAPTURE_MEDIA_BASELINE`) rather than recorded unverified.

Falsifiers: `test_ignored_audio_input_is_refused_not_recorded_as_multimodal`,
`test_ignored_audio_is_refused_at_the_boundary_without_a_supplied_baseline`,
`test_a_wrong_caller_baseline_cannot_defeat_the_render_guard`,
`test_rendered_image_row_is_not_refused`, `test_row_modality_without_a_tower_is_named_before_any_load`.

## The two unsound fixtures, repaired

Exactly two committed artifacts were edited (plus the digest index that renders from
them), as authorised:

- `verification/p6-multimodal/one-pixel.png` — was **45 bytes of PNG signature + IHDR
  with a zeroed CRC and no IDAT chunk**: not an image any decoder would open. Replaced
  with a genuine 1x1 RGB PNG, 69 bytes,
  sha256 `1db7d0d116a2861ae3ec18d9aa050f56a515c689b89ba5f8bdba68745296632f`.
- `verification/p6-multimodal/suite-multimodal.jsonl` — its image row carried no
  `<|image_pad|>`, so MiniCPM's processor rejected the row
  (`found 0 placeholder(s)`). The prompt now carries the placeholder and the pinned
  sha256 is the one above. The audio row and text row are untouched.
- `docs/RESULTS-INDEX.md` — **regenerated** (`scripts/results_index.py`), because it
  renders the size+digest of every tracked file under `verification/`. Two lines
  changed. Without it `results_index.py --check` is red, so this is a mechanical
  consequence of the two fixture repairs, not a third fixture change.

Decode proof (`fixtures.log`):

```
one-pixel.png
  bytes        = 69
  sha256       = 1db7d0d116a2861ae3ec18d9aa050f56a515c689b89ba5f8bdba68745296632f
  PIL decode   = OK
  size / mode  = (1, 1) RGB
  pixel(0,0)   = (200, 30, 30)
  Image.verify() = OK (structure and CRCs valid)
```
```
processor acceptance of the repaired fixture (MiniCPM-V-4.7-1B):
  rendered 105 tokens, modalities=['text', 'images']
  pixel_values (1, 3, 14, 14336)
```

Consequence to be plain about: `verification/p6-multimodal/suite-multimodal.jsonl`
carries an audio row and this checkpoint has no audio tower, so that suite now
**refuses** on this model with `CAPTURE_MODALITY_UNSUPPORTED` (verified). It is a
three-modality structure fixture and needs a checkpoint that declares the towers;
`examples/mm-capture/suite.jsonl` is the working image suite.

## The re-run, and the four properties

Real CLI, unpatched, from the repo root (`fixed-run.capture.json`):

```
rows_read = 2   records_written = 2   discarded = {}   modality_tally = {"text+images": 1}
by_frame  = {"none": 2}    modalities = ["text", "image"]
```

`measure.py`, unpatched, instrumented so activation rows can be attributed
(`measure.log`):

```
ROW mm-image-000   inputs={"image": {"path": ".../two-tone.png", "sha256": "8f4346…85a9"}}
  chars in raw prompt        = 77
  rendered tokens WITHOUT media = 37
  prompt_tokens recorded     = 105
  expansion                  = 68
  modalities                 = ['text', 'images']
  processor_class            = MiniCPMV4_7Processor
  modality_inputs            = {'image': '.../two-tone.png'}
  answer (first 100)         = 'The image is a simple, vertical split: the left side is solid red, and the right side is solid blue.'
  residual shape             = (24, 1024)
  DECODER blocks fired       = 24 / 24
  VISION TOWER modules fired = 85
  activation rows from tower = 0 (rows kept 24 == decoder blocks 24)
ROW mm-text-000   inputs=null
  rendered tokens WITHOUT media = 29
  prompt_tokens recorded     = 29
  expansion                  = 0
  modalities                 = ['text']
  VISION TOWER modules fired = 0
  residual shape             = (24, 1024)
```

- **(a) expanded, not characters** — 77 chars / 37 unexpanded tokens → **105** recorded
  prompt tokens; at the processor: 30 → 98, `<|image_pad|>` = 64 tokens.
- **(b) the text row is undisturbed** — 29 tokens, expansion 0, no tower module fires.
- **(c) provenance names processor and modality** — `MiniCPMV4_7Processor`,
  `['text','images']`, absolute image path.
- **(d) decoder blocks only** — 85 vision-tower modules fired in the same pass and the
  answer describes the fixture, yet the record keeps **24 rows = the 24 decoder blocks,
  0 from the tower**; the differential moves the decoder residual by 0.260254.

## What is still NOT met

- **Audio.** No local checkpoint has an audio tower (`MiniCPM-V-4.7-1B` declares none,
  its processor has no `audio_token`). This clause cannot be measured on this box, and
  the honest outcome is now a refusal instead of a false record.
- **A served text edit.** No edit was fitted, applied, exported or served.
  `capture.py:1287-1296` says so itself: the served edit "is NOT measured by this
  command: it needs a GPU serve".

The acceptance criterion therefore still fails on two of its three clauses, and the
row stays open. What *is* now measured is image capture on one real VLM with the scope
claim intact.

## Proposed ledger change (for the integrator — not landed here)

The clause "not reachable: no image/audio capture" is now false for **image** capture
and still true for audio. The tally is non-zero on both an image row and a text row
(2/2, `modality_tally` `{"text+images": 1}`), which is what the flip was conditioned
on — but the acceptance gate is unchanged and unmet, so the row remains open:

> | multimodal coverage | v2.1.0 @ cd315cb | archived; last commit 2026-11-28 | README "Models" | edits many VLMs | implemented: processor-aware export; **image capture reachable and measured** on MiniCPM-V-4.7-1B (`jdewitt/capture.py:475`): 77 chars/37 tokens → 105 expanded prompt tokens, provenance `MiniCPMV4_7Processor`/`['text','images']`, 24 residual rows = 24 decoder blocks while 85 vision-tower modules fired in the same pass, both rows written (`rows_read 2, records_written 2, modality_tally {"text+images": 1}`); **audio not reachable**: no local checkpoint declares an audio tower and an `audios` row is now refused (`CAPTURE_MODALITY_UNSUPPORTED`) or, if a processor silently drops it, `CAPTURE_MEDIA_NOT_RENDERED`; served multimodal edit unmeasured | feature | an audio-capable checkpoint, then Phase 6 capture on text-backbone tensors only | one VLM and one audio model produce records and a served text edit, vision/audio towers untouched |

`docs/COMPETITIVE-AUDIT-2026-12.md:36` ("behind on probing") needs **no** change: audio
probing is still absent and the served edit is still unmeasured.

## Reproduce

```sh
cd <worktree>
export PYTHONPATH=$PWD:/tmp/mm-overlay
PY=/mnt/ssd/b70-code/lmhead-cuda-venv/bin/python

# the measurement (no patches; writes nothing to the repo)
$PY examples/mm-capture/measure.py
# the processor-level probe (fixture expansion, broken fixture, audio refusal)
$PY examples/mm-capture/probe-processor.py
# the real end-to-end command
$PY -m jdewitt.cli capture --model /mnt/ssd/models/MiniCPM-V-4.7-1B \
    --suite examples/mm-capture/suite.jsonl --out results/local/mm-capture/out.pt \
    --ctx-size 4096 --allow-cuda --dtype bfloat16 --max-tokens 96
# the falsifiers
$PY -m pytest tests/test_capture_media.py -q -o addopts=""
```

All 12 falsifiers in `tests/test_capture_media.py` fail on the pre-fix code (verified by
pinning `jdewitt/capture.py` and `jdewitt/data.py` back to `5ccabf0` and re-running) and
pass after. 101 tests across `tests/test_capture_media.py`,
`tests/test_capture_mirror.py`, `tests/test_export_hf.py`, `tests/test_bench_suite.py`
pass. In the wider set of files importing `jdewitt.capture`/`jdewitt.data`
(15 files: 250 passed, 3 skipped, 5 failed, 2 collection errors) the 5 failures and 2
errors reproduce **identically on the pre-fix code** — they need a B70 XPU, a llama.cpp
converter, the `datasets` extra, or `bitsandbytes`/`optuna`, none of which this venv has.
