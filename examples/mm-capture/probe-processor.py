"""Stage A2: does a row carrying the processor's own placeholder expand?"""
import sys
sys.path.insert(0, "/home/dario/wt-mm-capture")

import torch
from transformers import AutoProcessor
from jdewitt.capture import multimodal_inputs, render_chat

MODEL = "/mnt/ssd/models/MiniCPM-V-4.7-1B"
MM = "/home/dario/wt-mm-capture/examples/mm-capture"
P6 = "/home/dario/wt-mm-capture/verification/p6-multimodal"

proc = AutoProcessor.from_pretrained(MODEL)
tok = proc.tokenizer
SYS = "You are a helpful assistant."

def rendered(prompt):
    text, how = render_chat(tok, prompt, system=SYS), "chat"
    return text

print("=" * 78)
print("STAGE A2: row carrying <|image_pad|> inline")

prompt_ph = "Describe the attached image: <|image_pad|>"
text = rendered(prompt_ph)
print(f"rendered contains placeholder: {'<|image_pad|>' in text}")
print(f"rendered (repr, last 120): {text[-120:]!r}")

row = {"id": "i", "inputs": {"image": {"path": f"{MM}/two-tone.png"}}}
media, prov = multimodal_inputs(proc, row, text, "cpu")
print(f"\nprovenance = {prov}")
if media is not None:
    print(f"keys = {sorted(media)}")
for k, v in (media or {}).items():
    if torch.is_tensor(v):
        print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    else:
        print(f"  {k}: {type(v).__name__}")

ids = media["input_ids"]
plain = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
print(f"\nEXPANDED prompt_tokens = {ids.shape[1]}")
print(f"unexpanded token count  = {plain.shape[1]}   (the '<|image_pad|>' is 1 token before expansion)")
print(f"characters in prompt    = {len(prompt_ph)}")
print(f"EXPANSION               = {ids.shape[1] - plain.shape[1]} extra tokens")
pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
print(f"<|image_pad|> after processor's replacement pass: {int((ids == pad_id).sum())}")

# now the forged png, with a valid placeholder present
row_fake = {"id": "f", "inputs": {"image": {"path": f"{P6}/one-pixel.png"}}}
print("\n[forged png, placeholder present]")
try:
    m, p_ = multimodal_inputs(proc, row_fake, text, "cpu")
    print("  RETURNED:", None if m is None else tuple(m["input_ids"].shape), p_)
except Exception as e:
    print(f"  REFUSED by the processor: {type(e).__name__}: {str(e)[:220]}")

# audio row on a checkpoint with no audio_token
row_aud = {"id": "a", "inputs": {"audio": {"path": f"{P6}/one-frame.wav"}}}
print("\n[audio row] this checkpoint declares no audio_config / no audio_token")
try:
    m, p_ = multimodal_inputs(proc, row_aud, "Transcribe: <|audio_pad|>", "cpu")
    print("  RETURNED:", None if m is None else tuple(m["input_ids"].shape), p_)
except Exception as e:
    print(f"  REFUSED: {type(e).__name__}: {str(e)[:220]}")
