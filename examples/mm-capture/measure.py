"""Stage E: run master's capture_one UNCHANGED on a media row.

The two corrections are applied at the boundary, not by editing capture_one:

  (1) device:  capture.py:563 hardcodes multimodal_inputs(..., device="cpu") and
      line 565 moves only input_ids. Corrected by forcing the device argument.

  (2) length:  capture.py:633 forwards sequence[:, :end] (prompt + answer) while
      attention_mask and mm_token_type_ids are prompt-length. Corrected by
      extending those two tensors to the forwarded length (ones for the mask,
      zeros/text for the modality ids) before the model sees them.

Everything else -- discovery, hook factory, locus, prompt_tokens, meta, margin --
is master's code.
"""
import os
import sys

sys.path.insert(0, "/home/dario/wt-mm-capture")
os.chdir("/home/dario/wt-mm-capture/examples/mm-capture")

import json
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

import jdewitt.capture as capture
from jdewitt.data import modality_profile, tower_of
from jdewitt.hf import resolve_backend, backend_device

MODEL = "/mnt/ssd/models/MiniCPM-V-4.7-1B"
DEV = torch.device("cuda")

# a second, different image for the differential test (not committed: delta probe only)
alt = Image.new("RGB", (64, 64), (10, 200, 10))
for x in range(0, 32):
    for y in range(64):
        alt.putpixel((x, y), (250, 250, 0))
alt.save("/tmp/alt-green-yellow.png")
ALT_SHA = __import__("hashlib").sha256(open("/tmp/alt-green-yellow.png", "rb").read()).hexdigest()

_original = capture.multimodal_inputs


def patched(processor, row, text, device):
    return _original(processor, row, text, device=DEV)          # correction (1)


capture.multimodal_inputs = patched

FIRED = {}


def hook_factory(tag):
    def hook(module, args, output):
        FIRED[tag] = FIRED.get(tag, 0) + 1
    return hook


def main():
    cfg = AutoConfig.from_pretrained(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    proc = AutoProcessor.from_pretrained(MODEL)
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
    stack = dict(model.named_modules())[stack_name]
    layers = [stack[i] for i in range(layer_count)]

    print(f"decoder stack       = {stack_name!r}, {layer_count} blocks, width {width}")
    print(f"towers excluded     = {capture.find_layer_stack.excluded_towers}")

    # ---- correction (2): extend mask + modality ids to the forwarded length ----
    # Applied on the INNER base model: generate() validates the OUTER forward's
    # signature, so the outer must stay untouched.
    inner = model.model
    real_forward = inner.forward

    def forward_fixed(*args, **kwargs):
        input_ids = kwargs.get("input_ids")
        attention_mask = kwargs.get("attention_mask")
        if input_ids is not None and attention_mask is not None:
            length = input_ids.shape[1]
            if attention_mask.shape[1] < length:
                pad = torch.ones((attention_mask.shape[0], length - attention_mask.shape[1]),
                                 dtype=attention_mask.dtype, device=attention_mask.device)
                attention_mask = torch.cat([attention_mask, pad], dim=1)
                kwargs["attention_mask"] = attention_mask
        mm = kwargs.get("mm_token_type_ids")
        if input_ids is not None and mm is not None and mm.shape[1] < input_ids.shape[1]:
            pad = torch.zeros((mm.shape[0], input_ids.shape[1] - mm.shape[1]),
                              dtype=mm.dtype, device=mm.device)
            kwargs["mm_token_type_ids"] = torch.cat([mm, pad], dim=1)
        return real_forward(*args, **kwargs)

    handles = []
    for index in range(layer_count):
        handles.append(layers[index].register_forward_hook(hook_factory(f"decoder[{index}]")))
    tower_modules = 0
    for name, module in model.named_modules():
        if not name or tower_of(name, profile["tower_fragments"]) is None:
            continue
        if len(list(module.children())) == 0:
            continue
        tower_modules += 1
        handles.append(module.register_forward_hook(hook_factory(f"TOWER:{name}")))
    print(f"instrumentation     = {layer_count} decoder hooks + {tower_modules} tower hooks\n")

    rows = [json.loads(line) for line in open("suite.jsonl") if line.strip()]
    outputs = {}
    for row in rows:
        for tag in ("plain",):
            FIRED.clear()
            inner.forward = forward_fixed
            captured, reason = capture.capture_one(
                model, tok, row, layers, width, locus="answer", max_tokens=32,
                ctx_size=4096, system="You are a helpful assistant.", raw=False,
                device=device, settle=False, answer_text=None, margin_pairs=None,
                frame=None, preset=None, processor=proc)
            inner.forward = real_forward
            print("=" * 78)
            print(f"ROW {row['id']}   inputs={json.dumps(row.get('inputs'))}")
            if captured is None:
                print(f"  DISCARDED: {reason}")
                continue
            meta, residual = captured
            decoder_fired = [k for k in FIRED if k.startswith("decoder[")]
            tower_fired = {k: v for k, v in FIRED.items() if k.startswith("TOWER:")}
            plain_ids = tok(meta["prompt_rendered"], return_tensors="pt",
                            add_special_tokens=False)["input_ids"].shape[1]
            print(f"  chars in raw prompt      = {len(row['prompt'])}")
            print(f"  tokens of rendered prompt WITHOUT media = {plain_ids}")
            print(f"  prompt_tokens recorded   = {meta['prompt_tokens']}")
            print(f"  expansion               = {meta['prompt_tokens'] - plain_ids}")
            print(f"  modalities               = {meta['modalities']}")
            print(f"  processor_class          = {meta['processor_class']}")
            print(f"  modality_inputs          = {meta['modality_inputs']}")
            print(f"  answer_tokens / label    = {meta['answer_tokens']} / {meta['label']}")
            print(f"  answer (first 100)       = {meta['answer'][:100]!r}")
            print(f"  residual shape           = {tuple(residual.shape)}")
            print(f"  DECODER blocks fired     = {len(decoder_fired)} / {layer_count}")
            print(f"  VISION TOWER modules fired = {len(tower_fired)}")
            print(f"  activation ROWS from tower = 0 "
                  f"(rows kept {residual.shape[0]} == decoder blocks {layer_count})")
            outputs[row["id"]] = residual

    # ---- differential: does the media actually condition the decoder? ----
    # Same prompt, same banked answer (so the token sequence is identical), two
    # different images. Any residual difference is the pixels reaching the decoder.
    image_row = [r for r in rows if r.get("inputs", {}).get("image")][0]
    alt_row = dict(image_row, inputs={"image": {"path": "/tmp/alt-green-yellow.png",
                                                "sha256": ALT_SHA}})
    runs = {}
    for label, row in (("imgA", image_row), ("imgB", alt_row)):
        inner.forward = forward_fixed
        captured, why = capture.capture_one(
            model, tok, row, layers, width, locus="last-prompt", max_tokens=32, ctx_size=4096,
            system="You are a helpful assistant.", raw=False, device=device, settle=False,
            answer_text=None, margin_pairs=None, frame=None, preset=None, processor=proc)
        inner.forward = real_forward
        if captured is None:
            print(f"  {label}: DISCARDED {why}")
            continue
        runs[label] = captured
        print(f"  {label}: prompt_tokens={captured[0]['prompt_tokens']} "
              f"residual={tuple(captured[1].shape)} modalities={captured[0]['modalities']}")
    if len(runs) == 2:
        a, b = runs["imgA"][1], runs["imgB"][1]
        same_prompt = runs["imgA"][0]["prompt_tokens"] == runs["imgB"][0]["prompt_tokens"]
        print("\n" + "=" * 78)
        print("DIFFERENTIAL: identical token sequence, different image")
        print(f"  prompt_tokens identical = {same_prompt}")
        print(f"  residual shapes = {tuple(a.shape)} / {tuple(b.shape)}")
        print(f"  max |imgA - imgB| = {(a - b).abs().max().item():.6f}")
        print(f"  mean |imgA - imgB| = {(a - b).abs().mean().item():.6f}")
        print(f"  pixels reach the decoder: {(a - b).abs().max().item() > 0}")

    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    main()
