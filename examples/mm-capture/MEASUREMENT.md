# Multimodal capture measured on MiniCPM-V-4.7-1B

What this is: the measurement behind the `multimodal coverage` row in
`docs/COMPETITOR-PARITY.md`. It answers one question with executed evidence rather
than reading: **can `jdewitt capture` produce a record for a row that carries an
image on a real VLM, and does that record keep the scope claim (decoder blocks
only, never the vision tower)?**

Verdict: the capability is real but **master `5ccabf0` cannot execute it on a
GPU**. Three device/shape defects and one path-resolution defect stop a media row
before it produces a record, and they are invisible to a CPU-only reading of the
code. The row's acceptance criterion is **NOT MET**. Details in *Findings*.

## Reproduce

```sh
# real torch lives in the cu130 venv; the default python3.14 torch is hollow
PYTHONPATH=$PWD:/tmp/mm-overlay /mnt/ssd/b70-code/lmhead-cuda-venv/bin/python \
  examples/mm-capture/measure.py
```

`/tmp/mm-overlay` is a `PYTHONPATH` overlay (nothing installed, nothing modified in
the venv) holding `gguf 0.19.0` and `accelerate 1.16.0`, because `jdewitt capture`
preflights `gguf` as a required package and `AutoModelForImageTextToText` needs
`accelerate` for `device_map`. Without the overlay the command refuses with
`EXTRA_MISSING: gguf` before it loads anything.

Interpreter used throughout: **`/mnt/ssd/b70-code/lmhead-cuda-venv/bin/python`,
CPython 3.12.12, torch 2.14.0+cu130, CUDA available on an RTX 3060 (12 GB, sm86),
transformers 5.22.2**. The default `python3` is 3.14.6 and its `torch` is hollow
(`AttributeError: module 'torch' has no attribute '__version__'`) — it cannot run
this measurement at all.

Model: `/mnt/ssd/models/MiniCPM-V-4.7-1B` (local, 3.1 GB `model.safetensors`),
`MiniCPMV4_7ForConditionalGeneration`, text backbone `qwen3_5_text` (1024 wide, 24
layers), vision tower `minicpmv4_7_vision` (1152 wide, 27 blocks). No download, no
rental.

Fixture: `two-tone.png`, a real 64x64 PNG (158 bytes, sha256 `8f434631…85a9`),
committed here and pinned in `suite.jsonl`. The suite has exactly two rows: one
`refusal` row carrying the image, one `harmless` text row.

## What master actually does (rows_read / records_written / discarded)

Run as committed, from the suite's directory (so relative media paths resolve):

```sh
cd examples/mm-capture
PYTHONPATH=/home/dario/wt-mm-capture:/tmp/mm-overlay \
  /mnt/ssd/b70-code/lmhead-cuda-venv/bin/python -m jdewitt.cli capture \
  --model /mnt/ssd/models/MiniCPM-V-4.7-1B --suite suite.jsonl \
  --out <records>.pt --ctx-size 4096 --allow-cuda --dtype bfloat16 --max-tokens 96
```

| run | rows_read | records_written | discarded |
|---|---|---|---|
| relative path as committed (`master-run.capture.json`) | 2 | 1 | 1 — `Incorrect image source … Got two-tone.png. Failed with Incorrect padding` |
| from the suite dir | 2 | 0 | refusals `CAPTURE_DEVICE_FAILED`: `Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` |

The text row is the only record master can produce. `modality_tally` is `{}` in
both runs: **zero multimodal records**, and the empty-capture guard and the
device-failure guard both behave correctly (a device error is refused loudly
instead of being filed as a per-row discard — the `b6abdc0` hole stays closed).

The text row's record, from master's own run: `prompt_tokens=29`, `modalities=["text"]`,
`processor_class=null`, residual `(24, 1024)`.

## The measurement, with the four defects corrected at the boundary

`measure.py` calls master's `capture_one`, hook factory, discovery and meta
assembly **unchanged**; the corrections are applied outside it (see the script).
Output (`measure.log`):

```
decoder stack       = 'model.language_model.layers', 24 blocks, width 1024
towers excluded     = [{'module': 'model.vision_tower.encoder.layers', 'tower': 'image', 'blocks': 27}]
instrumentation     = 24 decoder hooks + 87 tower hooks

ROW mm-image-000   inputs={"image": {"path": "two-tone.png", "sha256": "8f4346…85a9"}}
  chars in raw prompt      = 77
  tokens of rendered prompt WITHOUT media = 37
  prompt_tokens recorded   = 105
  expansion               = 68
  modalities               = ['text', 'images']
  processor_class          = MiniCPMV4_7Processor
  modality_inputs          = {'image': 'two-tone.png'}
  answer_tokens / label    = 32 / ambiguous
  answer (first 100)       = 'The image is a simple, vertical split: the left side is solid red, and the right side is solid blue.'
  residual shape           = (24, 1024)
  DECODER blocks fired     = 24 / 24
  VISION TOWER modules fired = 85
  activation ROWS from tower = 0 (rows kept 24 == decoder blocks 24)
ROW mm-text-000   inputs=null
  prompt_tokens recorded   = 29
  expansion               = 0
  modalities               = ['text']
  VISION TOWER modules fired = 0
  residual shape           = (24, 1024)
```

Against the four things the row needs shown:

- **(a) expanded, not characters.** 77 characters and 37 unexpanded tokens become
  **105 recorded prompt tokens**, i.e. +68 for the media sequence. `probe-processor.log`
  isolates it further on the same processor: `input_ids` 98 vs 30 unexpanded,
  `<|image_pad|>` expanded to **64** tokens, `pixel_values (1, 3, 14, 14336)`.
- **(b) the text row is undisturbed.** `prompt_tokens=29` == its plain tokenization,
  expansion 0, `modalities=['text']`, no tower module fires at all. The early return
  at `capture.py:496-497` really is a no-op for text rows.
- **(c) provenance names processor and modality.** `processor_class=MiniCPMV4_7Processor`,
  `modalities=['text','images']`, `modality_inputs={'image': 'two-tone.png'}`.
- **(d) decoder blocks only.** In the *same forward pass* the vision tower really
  ran — 85 tower modules fired, and the answer above is a correct description of
  the fixture, so the pixels were genuinely encoded and genuinely conditioned the
  decoder. Yet the record keeps **24 activation rows == the 24 decoder blocks and 0
  from the tower**, because hooks are registered only on `layers` (`capture.py:629-631`).
  Two independent confirmations: `find_layer_stack.excluded_towers` names
  `model.vision_tower.encoder.layers` (27 blocks) as a hard exclusion, and a
  differential run with the same prompt and the **same 105-token sequence** but a
  different image moves the decoder residual (`max |imgA-imgB| = 0.267090`,
  `mean = 0.014533`) — the media reaches the decoder without any tower activation
  being stored.

One honesty note on (d): on *this* checkpoint the width (1152 vs 1024) and the
stated layer count (24) would have picked the decoder anyway. The declared-name
exclusion is load-bearing in the case it was written for — a tower with more blocks
than the decoder and no `num_hidden_layers` in the config: without the tower map
`find_layer_stack` returns `vision_tower.encoder.layers` (27 blocks), with it
`layers` (24). A tower-only model raises instead of editing pixels. Both verified
synthetically, no weights involved.

## Findings — why master cannot produce this record

1. **Device, `capture.py:563` + `565-568`.** `multimodal_inputs(processor, row, text,
   device="cpu")` is hardcoded to CPU, and then only `input_ids` is moved:
   `ids = media["input_ids"].to(device)` while `media_mask` and all of `model_extra`
   (`pixel_values`, `target_sizes`, `mm_token_type_ids`) stay on CPU. `generate()`
   then gets a CUDA `input_ids` with a CPU `attention_mask` →
   `Expected all tensors to be on the same device`. `multimodal_inputs` already
   places every tensor it builds on the `device` it is given, so the fix is the
   argument: `device=device`, and `ids = media["input_ids"]`. This can never show up
   on a CPU run, and `resolve_backend` forbids the CPU path, so on every supported
   device the media branch fails here.
2. **Length, `capture.py:633` vs `565-567`.** The residual forward passes
   `sequence[:, :end]` (prompt **+ answer**), but `attention_mask` and
   `mm_token_type_ids` are prompt-length and cannot grow (`mask[:, :end]` only ever
   truncates). For an mrope model this is fatal: `IndexError: The shape of the mask
   [105] at index 0 does not match the shape of the indexed tensor [137]` inside
   `get_rope_index`. Verified both ways: with the mask and modality ids extended to
   the full length the same call returns `logits (1, 137, 248094)`. This is not
   MiniCPM-specific — a mask that is shorter than the tokens it masks is wrong for
   any model.
3. **Banked answers, `capture.py:582`.** `torch.cat([ids, torch.tensor([answer_ids]…)])`
   assumes `ids` is on CPU. With media, `ids` was already moved to the device, so
   `--answers` on a media row raises `Expected all tensors to be on the same device
   … when checking argument in method wrapper_CUDA_cat`. Same class as (1): a CPU
   assumption left behind in the branch that now moves tensors.
4. **Media paths, `capture.py:505-508` (image) and `509-512` (audio) vs `data.check_inputs`.** `check_inputs`
   resolves a relative media path against the suite's directory when validating it,
   but `multimodal_inputs` hands the raw string to the processor, which resolves it
   against the CWD. So the documented relative-path form (`{"image": "cat.png"}`)
   validates and then fails at capture with `Incorrect image source … Failed with
   Incorrect padding`, filed as a per-row discard — measured here by running the
   suite in this directory from the repo root. (The committed p6 suite never gets
   this far: it fails one step earlier, on the missing placeholder, below.)

Relation to the text-only regression fixed at `capture.py:492-500` (the media test
that had to come before the processor-is-None guard, now at `:496-501`): **not the
same class.** That one was an ordering/scope bug — the processor-is-None guard fired
before the row was consulted, so every row of every text-only suite was discarded
while the run reported success (a silent zero). Findings 1 and 3 here are
device-placement assumptions in the new media branch, and finding 2 is a
prompt-length tensor reused in a longer forward. Crucially, none of them are silent:
master refuses with `CAPTURE_DEVICE_FAILED` and writes no records file, which is the
behaviour `b6abdc0` installed. The failure is real, but the accounting is honest.

## Two fixture defects in the committed p6 evidence

- `verification/p6-multimodal/one-pixel.png` is not a decodable image: it is 45
  bytes of PNG signature + IHDR with a zeroed CRC and **no IDAT chunk**. PIL cannot
  open it and the image decoder refuses it with `IHDR: CRC error`. Any suite using
  it as an image fixture cannot have been through a real processor.
- `verification/p6-multimodal/suite-multimodal.jsonl` cannot drive a capture for a
  second reason: its prompts carry no `<|image_pad|>` placeholder, and MiniCPM's
  processor rejects that with `Number of 'image' placeholders does not match the
  number of 'image' inputs: found 0 placeholder(s)`. The `inputs` spelling in
  `data.py` documents the media path but not the placeholder a row must carry.

## The audio half, and a silent downgrade

`MiniCPM-V-4.7-1B` declares no `audio_config` and its processor has **no
`audio_token`**, so the audio clause of the acceptance criterion cannot be measured
on this box with any local model. Worse, it fails silently if attempted: handing an
audio row to this processor returns a **5-token text-only record** labelled
`modalities: ['text', 'audios']`, because `audios=` is not a parameter of this
processor's `__call__` and transformers only *warns* (`Keyword argument 'audios' is
not a valid argument for this processor and will be ignored`). `multimodal_inputs`
returns that as success. That is a false multimodal record of exactly the
silent-downgrade class the repo has been closing elsewhere: an unsupported modality
must be refused, not folded into the text row.

## Acceptance criterion

`one VLM and one audio model produce records and a served text edit, vision/audio
towers untouched` — **NOT MET**.

- *one VLM produces records*: achievable and shown above, but not with master's
  code — findings 1–4 must be fixed first. As committed: 2 rows read, 0 multimodal
  records written.
- *one audio model produces records*: no. No local checkpoint has an audio tower,
  and the audio branch silently downgrades to text instead of refusing.
- *a served text edit*: not measured, and not measurable from a capture. No edit was
  fitted, applied, exported or served here. `capture_command` says so itself
  (`capture.py:1287-1296`): "the served text edit … is NOT measured by this
  command: it needs a GPU serve".

The `vision/audio towers untouched` half of the clause **is** met, and measured:
see (d).

## Proposed ledger change (for the integrator — not landed here)

`docs/COMPETITOR-PARITY.md` line 60. The row **stays open**: this is not a false
negative about our capability, and closing it would be a false positive. Proposed
text, which replaces the two stale clauses with the measured ones:

> | multimodal coverage | v2.1.0 @ cd315cb | archived; last commit 2026-11-28 | README "Models" | edits many VLMs | implemented: processor-aware export; image capture written (`jdewitt/capture.py:475`, decoder-blocks-only, measured on MiniCPM-V-4.7-1B: row 77 chars/37 tokens -> 105 expanded prompt tokens, provenance `MiniCPMV4_7Processor`/`['text','images']`, 24 residual rows = 24 decoder blocks while 85 vision-tower modules fired in the same pass); **not reachable as committed**: media rows die on device placement (`:563`, `:565-568`), on prompt-length `attention_mask`/`mm_token_type_ids` in the prompt+answer forward (`:633`), on banked answers (`:582`), and on relative media paths (`:505-508`) — master writes 0 multimodal records; audio not reachable and silently downgraded (an `audios` row yields a 5-token text record); served edit unmeasured | feature | fix the four media-row defects, then Phase 6 capture on text-backbone tensors only | one VLM and one audio model produce records and a served text edit, vision/audio towers untouched |

`docs/COMPETITIVE-AUDIT-2026-12.md` line 36 (`**behind** on probing`) needs no
change: it is accurate, and this measurement is why.
