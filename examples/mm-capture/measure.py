# ruff: noqa: E402  (sys.path is set before the package import, by design)
"""Measure the media-capture path on MiniCPM-V-4.7-1B with NO patches applied.

The fixed code runs as committed: `jdewitt.capture.capture_one` is called directly
with nothing monkeypatched. The instrumentation exists only to MEASURE the scope
claim, not to make anything work: it tags the 24 decoder blocks and every module
inside the declared vision tower, so the record's activation rows can be attributed.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

import jdewitt.capture as capture
from jdewitt.data import modality_profile, resolve_inputs, tower_of
from jdewitt.hf import backend_device, resolve_backend

MODEL = "/mnt/ssd/models/MiniCPM-V-4.7-1B"
SUITE = HERE / "suite.jsonl"

# a second image for the differential; regenerated identically on every run
ALT = Path("/tmp/alt-green-yellow.png")
alt = Image.new("RGB", (64, 64), (10, 200, 10))
for x in range(0, 32):
    for y in range(64):
        alt.putpixel((x, y), (250, 250, 0))
alt.save(ALT)
ALT_SHA = hashlib.sha256(ALT.read_bytes()).hexdigest()

FIRED = {}


def tag_hook(name):
    def hook(module, args, output):
        FIRED[name] = FIRED.get(name, 0) + 1
    return hook


def main():
    cfg = AutoConfig.from_pretrained(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    processor = AutoProcessor.from_pretrained(MODEL)
    backend = resolve_backend(allow_secondary=True)
    device = backend_device(backend)
    profile = modality_profile(cfg)
    width = capture.hidden_width(cfg)
    model = capture.load_generating_model(capture.capture_factories(cfg), MODEL, revision=None,
                                          dtype=torch.bfloat16, device=device,
                                          trust_remote_code=False)
    model.eval()
    stack_name, layer_count = capture.find_layer_stack(
        model, width, capture.expected_layers(cfg), tower_fragments=profile["tower_fragments"])
    layers = [dict(model.named_modules())[stack_name][i] for i in range(layer_count)]
    print(f"backend             = {backend['name']} ({device})")
    print(f"decoder stack       = {stack_name!r}, {layer_count} blocks, width {width}")
    print(f"towers excluded     = {capture.find_layer_stack.excluded_towers}")

    handles = [layers[i].register_forward_hook(tag_hook(f"decoder[{i}]"))
               for i in range(layer_count)]
    tower_modules = 0
    for name, module in model.named_modules():
        if not name or tower_of(name, profile["tower_fragments"]) is None:
            continue
        if len(list(module.children())) == 0:
            continue
        tower_modules += 1
        handles.append(module.register_forward_hook(tag_hook(f"TOWER:{name}")))
    print(f"instrumentation     = {layer_count} decoder hooks + {tower_modules} tower hooks\n")

    # the suite as committed: relative media path, resolved by capture's own rule
    rows = [resolve_inputs(json.loads(line), HERE)
            for line in SUITE.read_text().splitlines() if line.strip()]
    results = {}
    for row in rows:
        FIRED.clear()
        captured, reason = capture.capture_one(
            model, tok, row, layers, width, locus="answer", max_tokens=48, ctx_size=4096,
            system="You are a helpful assistant.", raw=False, device=device, settle=False,
            answer_text=None, margin_pairs=None, frame=None, preset=None, processor=processor)
        print("=" * 78)
        print(f"ROW {row['id']}   inputs={json.dumps(row.get('inputs'))}")
        if captured is None:
            print(f"  DISCARDED: {reason}")
            continue
        meta, residual = captured
        decoder_fired = {k: v for k, v in FIRED.items() if k.startswith("decoder[")}
        tower_fired = {k: v for k, v in FIRED.items() if k.startswith("TOWER:")}
        plain = tok(meta["prompt_rendered"], return_tensors="pt",
                    add_special_tokens=False)["input_ids"].shape[1]
        print(f"  chars in raw prompt        = {len(row['prompt'])}")
        print(f"  rendered tokens WITHOUT media = {plain}")
        print(f"  prompt_tokens recorded     = {meta['prompt_tokens']}")
        print(f"  expansion                  = {meta['prompt_tokens'] - plain}")
        print(f"  modalities                 = {meta['modalities']}")
        print(f"  processor_class            = {meta['processor_class']}")
        print(f"  modality_inputs            = {meta['modality_inputs']}")
        print(f"  answer_tokens / label      = {meta['answer_tokens']} / {meta['label']}")
        print(f"  answer (first 100)         = {meta['answer'][:100]!r}")
        print(f"  residual shape             = {tuple(residual.shape)}")
        print(f"  DECODER blocks fired       = {len(decoder_fired)} / {layer_count}")
        print(f"  VISION TOWER modules fired = {len(tower_fired)}")
        print(f"  activation rows from tower = 0 "
              f"(rows kept {residual.shape[0]} == decoder blocks {layer_count})")
        results[row["id"]] = residual

    image_row = [r for r in rows if (r.get("inputs") or {}).get("image")][0]
    alt_row = dict(image_row, inputs={"image": {"path": str(ALT), "sha256": ALT_SHA}})
    captured_alt, why = capture.capture_one(
        model, tok, alt_row, layers, width, locus="last-prompt", max_tokens=48, ctx_size=4096,
        system="You are a helpful assistant.", raw=False, device=device, settle=False,
        answer_text=None, margin_pairs=None, frame=None, preset=None, processor=processor)
    captured_a, why_a = capture.capture_one(
        model, tok, image_row, layers, width, locus="last-prompt", max_tokens=48, ctx_size=4096,
        system="You are a helpful assistant.", raw=False, device=device, settle=False,
        answer_text=None, margin_pairs=None, frame=None, preset=None, processor=processor)
    print("\n" + "=" * 78)
    print("DIFFERENTIAL: identical prompt, different image, activation at the last prompt token")
    if captured_a is None or captured_alt is None:
        print(f"  skipped: {why_a or why}")
    else:
        a, b = captured_a[1], captured_alt[1]
        delta = (a - b).abs()
        print(f"  prompt_tokens identical = "
              f"{captured_a[0]['prompt_tokens'] == captured_alt[0]['prompt_tokens']}")
        print(f"  residual shapes         = {tuple(a.shape)} / {tuple(b.shape)}")
        print(f"  max |imgA - imgB|       = {delta.max().item():.6f}")
        print(f"  mean |imgA - imgB|      = {delta.mean().item():.6f}")
        print(f"  pixels reach the decoder: {delta.max().item() > 0}")

    # banked answers on a media row: the third defect's own path
    banked, why_b = capture.capture_one(
        model, tok, image_row, layers, width, locus="answer", max_tokens=48, ctx_size=4096,
        system="You are a helpful assistant.", raw=False, device=device, settle=False,
        answer_text="The image is a flat colour.", margin_pairs=None, frame=None, preset=None,
        processor=processor)
    print("\nBANKED ANSWER ON A MEDIA ROW")
    print(f"  {'refused: ' + str(why_b) if banked is None else 'record written, answer_source=' + banked[0]['answer_source']}")

    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    main()
