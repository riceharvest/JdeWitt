# ruff: noqa: E402  (sys.path is set before the package import, by design)
"""Processor-side probe: expansion, provenance, a broken fixture, and audio refusal.

No weights are loaded. This is the cheapest place to see what the processor does,
and it is where the silent audio downgrade used to happen.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoProcessor

from jdewitt.capture import CaptureRefused, multimodal_inputs, render_chat
from jdewitt.data import check_inputs, resolve_inputs

MODEL = "/mnt/ssd/models/MiniCPM-V-4.7-1B"
MM = ROOT / "examples/mm-capture"
P6 = ROOT / "verification/p6-multimodal"
SYS = "You are a helpful assistant."

proc = AutoProcessor.from_pretrained(MODEL)
tok = proc.tokenizer


def prepared(prompt):
    """Render the prompt, then apply the SUITE's rule to the row's media paths."""
    text = render_chat(tok, prompt, system=SYS)
    return text


def tokens(text):
    return int(tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1])


print("=" * 78)
print("1. text row: multimodal_inputs is a no-op")
media, prov = multimodal_inputs(proc, {"id": "t", "inputs": {}}, "Name an object.", "cpu")
print(f"   media={media}  provenance={prov}")
print(f"   plain tokenizer len = {tokens('Name an object.')} tokens")

print("\n2. image row: the placeholder expands (fixture: a real 64x64 PNG)")
text = prepared("Describe the attached image: <|image_pad|>")
row = resolve_inputs({"id": "i", "inputs": {"image": {"path": "two-tone.png"}}}, MM)
check_inputs(row, MM)
media, prov = multimodal_inputs(proc, row, text, "cpu", text_tokens=tokens(text))
print(f"   provenance = {prov}")
for key, value in media.items():
    if torch.is_tensor(value):
        print(f"   {key}: {tuple(value.shape)} {value.dtype}")
print(f"   EXPANDED prompt_tokens = {int(media['input_ids'].shape[1])}")
print(f"   unexpanded            = {tokens(text)}   (the placeholder is 1 token before)")
print(f"   characters in prompt  = {len('Describe the attached image: <|image_pad|>')}")
pad = tok.convert_tokens_to_ids("<|image_pad|>")
print(f"   <|image_pad|> after expansion: {int((media['input_ids'] == pad).sum())} tokens")

print("\n3. a genuinely broken fixture is refused by the processor, not read here")
broken = Path("/tmp/broken-fixture.png")
broken.write_bytes(bytes.fromhex("89504e470d0a1a0a") + b"\x00" * 37)   # header, no IDAT
row = {"id": "b", "inputs": {"image": {"path": str(broken)}}}
try:
    multimodal_inputs(proc, row, text, "cpu", text_tokens=tokens(text))
    print("   RETURNED a record -> BAD: a broken fixture produced a capture")
except CaptureRefused as error:
    print(f"   refused (typed): {error.code}")
except Exception as error:                                   # noqa: BLE001
    print(f"   refused by the processor: {type(error).__name__}: {str(error)[:120]}")

print("\n4. audio row on a checkpoint with no audio tower")
print(f"   processor has no audio_token: {not hasattr(proc, 'audio_token')}")
audio = resolve_inputs({"id": "a", "inputs": {"audio": {"path": "one-frame.wav"}}}, P6)
try:
    built, prov = multimodal_inputs(proc, audio, "Transcribe: <|audio_pad|>", "cpu",
                                    text_tokens=4)
    print(f"   RETURNED {tuple(built['input_ids'].shape)} -> a record claiming "
          f"{prov['modalities']} over a textual forward")
except CaptureRefused as error:
    print(f"   REFUSED (typed): {error.code}")
    print(f"   {str(error)[:260]}")
