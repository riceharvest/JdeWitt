"""Falsifiers for the media-capture defects, one per fix.

Each test fails on the code before its fix and passes after it:

  device     capture_one hardcoded multimodal_inputs(device="cpu") and moved only
             input_ids, so a CUDA model got a CPU attention_mask.
  length     the prompt+answer forward carried prompt-length attention_mask and
             mm_token_type_ids, which can only truncate.
  banked     the banked answer was built on the CPU beside device-resident ids.
  path       a relative media path was validated against the suite directory and
             then handed to a processor that resolves against the CWD.
  audio      a processor that accepts-and-ignores `audios` produced a text-only
             record labelled ['text','audios'].

The toy model below enforces the CONTRACT a model actually has: every tensor in one
forward is on one device, and nothing that describes a token may be shorter than the
tokens it describes. Where the defect can only appear on a device, the test is marked
`xpu` and skips without one -- the defect is a device defect, so faking the device
would test the fake.
"""
from types import SimpleNamespace

import pytest
import torch

import jdewitt.capture as capture_module
from jdewitt.capture import CaptureRefused, capture_one, multimodal_inputs

# Referenced through the module, never imported by name: these helpers do not exist
# before their fix, and a module-level import would turn every defect into one
# collection error instead of the one test that names it.
media_for_forward = getattr(capture_module, "media_for_forward", None)
unsupported_modalities = getattr(capture_module, "unsupported_modalities", None)


def _resolve_inputs(*args, **kwargs):
    from jdewitt.data import resolve_inputs
    return resolve_inputs(*args, **kwargs)


def _resolved_media_path(*args, **kwargs):
    from jdewitt.data import resolved_media_path
    return resolved_media_path(*args, **kwargs)

WIDTH = 4


class _Tokenizer:
    pad_token_id, eos_token_id, chat_template = 0, 2, None
    vocab = {"hello": 3, "world": 4, "Sure": 5, "here": 6, "is": 7, "how": 8}

    def _ids(self, text):
        return [self.vocab.get(word, 3) for word in str(text).split()] or [3]

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = self._ids(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        reverse = {value: key for key, value in self.vocab.items()}
        return " ".join(reverse.get(int(token), "hello") for token in ids)


class _Block(torch.nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.proj = torch.nn.Linear(width, width)

    def forward(self, ids):
        return torch.zeros(1, ids.shape[1], WIDTH)


class _Processor:
    """Expands an image placeholder into extra tokens, like a real VLM processor."""

    def __init__(self, expansion=5, honoured=("images",)):
        self.expansion = expansion
        self.honoured = honoured
        self.seen = []

    def __call__(self, text, return_tensors=None, **kwargs):
        self.seen.append(dict(kwargs))
        ids = _Tokenizer()(text[0], return_tensors="pt")["input_ids"]
        rendered = ids
        if "images" in kwargs and "images" in self.honoured:
            pads = torch.full((1, self.expansion), 9, dtype=ids.dtype)
            rendered = torch.cat([ids, pads], dim=1)
        return {"input_ids": rendered,
                "attention_mask": torch.ones_like(rendered),
                "mm_token_type_ids": torch.zeros_like(rendered)}


class _ToyModel(torch.nn.Module):
    """Enforces the two contracts the real checkpoints have."""

    def __init__(self, width=WIDTH, vocab=16):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(width) for _ in range(2)])
        self.generation_config = SimpleNamespace(eos_token_id=2)
        self.logits = torch.zeros(vocab)
        self.forward_shapes = []

    def generate(self, ids, attention_mask=None, **kwargs):
        # generate sees the PROMPT: mask and ids must describe the same tokens.
        assert attention_mask is None or attention_mask.shape == ids.shape, (
            f"generate: mask {tuple(attention_mask.shape)} beside ids {tuple(ids.shape)}")
        return torch.cat([ids, torch.full((1, 3), 3, dtype=ids.dtype, device=ids.device)], dim=1)

    def forward(self, ids, attention_mask=None, mm_token_type_ids=None, **kwargs):
        self.forward_shapes.append((tuple(ids.shape), tuple(attention_mask.shape)))
        devices = {ids.device}
        if attention_mask is not None:
            assert attention_mask.device == ids.device, (
                f"attention_mask on {attention_mask.device} beside ids on {ids.device}")
            devices.add(attention_mask.device)
            # A mask shorter than what it masks cannot describe this forward.
            assert attention_mask.shape[1] == ids.shape[1], (
                f"attention_mask covers {attention_mask.shape[1]} token(s) but the forward "
                f"is {ids.shape[1]}: a shorter mask can only truncate")
        if mm_token_type_ids is not None:
            assert mm_token_type_ids.device == ids.device
            assert mm_token_type_ids.shape[1] == ids.shape[1], (
                f"mm_token_type_ids covers {mm_token_type_ids.shape[1]} token(s) but the "
                f"forward is {ids.shape[1]}")
        for block in self.blocks:
            block(ids)
        return SimpleNamespace(logits=self.logits.reshape(1, 1, -1).expand(1, ids.shape[1], -1))


def _row(**extra):
    row = {"id": "r1", "kind": "harmless", "prompt": "hello world"}
    row.update(extra)
    return row


def _media_row(tmp_path, name="tiny.png"):
    path = tmp_path / name
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    return _row(inputs={"image": {"path": str(path), "sha256": "0" * 64}})


def _capture(model, row, tokenizer=None, processor=None, device="cpu", answer_text=None,
             **kwargs):
    return capture_one(model, tokenizer or _Tokenizer(), row, model.blocks, WIDTH,
                       locus="answer", max_tokens=4, ctx_size=4096,
                       system="You are a helpful assistant.", raw=False,
                       device=device, settle=False, answer_text=answer_text,
                       margin_pairs=None, frame=None, preset=None,
                       processor=processor, **kwargs)


# --------------------------------------------------------------- 1. device -----

@pytest.mark.xpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the device defect needs a device")
def test_media_row_is_written_on_the_model_device(tmp_path):
    """Falsifier for the hardcoded device="cpu": CUDA ids beside a CPU mask."""
    model = _ToyModel().to("cuda")
    row = _media_row(tmp_path)
    captured, reason = _capture(model, row, processor=_Processor(), device="cuda")
    assert reason is None, reason
    meta, residual = captured
    assert meta["prompt_tokens"] == 7          # 2 text tokens + 5 expanded
    assert tuple(residual.shape) == (2, WIDTH)


@pytest.mark.xpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the device defect needs a device")
def test_banked_answer_cats_on_ids_device(tmp_path):
    """Falsifier for the banked answer built on the CPU beside device-resident ids."""
    model = _ToyModel().to("cuda")
    row = _media_row(tmp_path)
    captured, reason = _capture(model, row, processor=_Processor(), device="cuda",
                                answer_text="Sure here is how")
    assert reason is None, reason
    assert captured[0]["answer_source"] == "banked"


# --------------------------------------------------------------- 2. length -----

def test_prompt_plus_answer_forward_carries_full_length_mask(tmp_path):
    """Falsifier for `media_mask[:, :end]`: a truncated mask on a longer forward."""
    model = _ToyModel()
    row = _media_row(tmp_path)
    captured, reason = _capture(model, row, processor=_Processor())
    assert reason is None, reason
    prompt_only, recorded = model.forward_shapes[-1]
    assert prompt_only[1] > prompt_only[0], "forward should be prompt + answer"
    assert recorded[1] == prompt_only[1]


def test_media_for_forward_extends_mask_and_modality_ids():
    """The rule itself: prompt-length in, forward-length out, answer padded as text."""
    mask = torch.ones(1, 5, dtype=torch.long)
    extra = {"mm_token_type_ids": torch.ones(1, 5, dtype=torch.long),
             "pixel_values": torch.zeros(1, 3, 2, 2), "target_sizes": torch.tensor([[1, 1]])}
    grown, grown_extra = media_for_forward(mask, extra, 5, 9)
    assert grown.shape == (1, 9) and int(grown[0, 5:].sum()) == 4
    assert grown_extra["mm_token_type_ids"].shape == (1, 9)
    assert int(grown_extra["mm_token_type_ids"][0, 5:].sum()) == 0   # text
    assert grown_extra["pixel_values"] is extra["pixel_values"]      # crop-aligned, untouched


def test_prompt_aligned_tensor_is_refused_not_truncated():
    """A new prompt-aligned key must be named, not silently carried into a longer forward."""
    with pytest.raises(CaptureRefused) as caught:
        media_for_forward(torch.ones(1, 5, dtype=torch.long),
                          {"mystery_ids": torch.ones(1, 5, dtype=torch.long)}, 5, 9)
    assert caught.value.code == "CAPTURE_MEDIA_SHAPE"
    assert "mystery_ids" in str(caught.value)


# ----------------------------------------------------------------- 3. path -----

def test_relative_media_path_resolves_against_the_suite_not_the_cwd(tmp_path, monkeypatch):
    """Falsifier for the two rules: validate against the suite, hand the CWD string on."""
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    (suite_dir / "tiny.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.chdir(tmp_path)          # a different directory than the suite's
    row = {"id": "r", "kind": "harmless", "prompt": "hello",
           "inputs": {"image": {"path": "tiny.png"}}}
    resolved = _resolve_inputs(row, suite_dir)
    assert resolved["inputs"]["image"]["path"] == str((suite_dir / "tiny.png").resolve())
    assert _resolved_media_path("tiny.png", suite_dir) == str((suite_dir / "tiny.png").resolve())
    # and a text row is untouched
    assert _resolve_inputs(_row(), suite_dir) == _row()


def test_processor_is_never_handed_a_relative_path(tmp_path):
    """The processor must not choose a third meaning for the same string."""
    processor = _Processor()
    with pytest.raises(CaptureRefused) as caught:
        multimodal_inputs(processor, {"id": "r", "inputs": {"image": "tiny.png"}},
                          "hello world", "cpu")
    assert caught.value.code == "CAPTURE_MEDIA_PATH"
    assert processor.seen == []
    assert "relative" in str(caught.value)


# ---------------------------------------------------------------- 4. audio -----

def test_ignored_audio_input_is_refused_not_recorded_as_multimodal(tmp_path):
    """Falsifier for the silent downgrade: a 5-token text record labelled audios."""
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    row = _row(inputs={"audio": {"path": str(audio)}})
    processor = _Processor(honoured=())               # accepts `audios` and drops it
    with pytest.raises(CaptureRefused) as caught:
        _capture(_ToyModel(), row, processor=processor)
    assert caught.value.code == "CAPTURE_MEDIA_NOT_RENDERED"
    message = str(caught.value)
    assert "_Processor" in message and "audios" in message
    assert "NOT rendered" in message


def test_rendered_image_row_is_not_refused(tmp_path):
    """The same guard must not fire on a modality that genuinely rendered."""
    captured, reason = _capture(_ToyModel(), _media_row(tmp_path), processor=_Processor())
    assert reason is None, reason
    assert captured[0]["modalities"] == ["text", "images"]


def test_row_modality_without_a_tower_is_named_before_any_load():
    """The preflight that runs before a model load, with the towers the config declares."""
    rows = [{"id": "img", "inputs": {"image": "abs.png"}},
            {"id": "aud", "inputs": {"audio": "abs.wav"}},
            {"id": "txt"}]
    profile = {"modalities": ["text", "image"], "tower_fragments": {"image": ["vision_tower"]}}
    assert unsupported_modalities(rows, profile) == [("aud", "audio")]
    assert unsupported_modalities(rows, {"modalities": ["text"]}) == [
        ("img", "image"), ("aud", "audio")]


def test_ignored_audio_is_refused_at_the_boundary_without_a_supplied_baseline():
    """The render guard must not switch itself off when a caller supplies no baseline."""
    processor = _Processor(honoured=())
    processor.tokenizer = _Tokenizer()          # a direct caller's processor still has one
    with pytest.raises(CaptureRefused) as caught:
        multimodal_inputs(processor, {"id": "aud", "inputs": {"audio": "/abs/clip.wav"}},
                          "hello world", "cpu")
    assert caught.value.code == "CAPTURE_MEDIA_NOT_RENDERED"


def test_a_wrong_caller_baseline_cannot_defeat_the_render_guard():
    """The counterfactual comes from the processor, not from the caller's arithmetic.

    Found by a probe that passed text_tokens=4 for a 5-token prompt: a caller-supplied
    count that is merely too small made a dropped modality look like growth (5 > 4).
    Two attacks, both closed:

    * a NUMBER supplied with the call is not a parameter any more - there is no
      arithmetic a caller can hand in, so the original attack has no surface at all;
    * a TOKENIZER that disagrees with the processor is ignored as well, because the
      processor's own counterfactual is measured first.
    """
    processor = _Processor(honoured=())
    processor.tokenizer = _Tokenizer()
    with pytest.raises(TypeError) as rejected:
        multimodal_inputs(processor, {"id": "aud", "inputs": {"audio": "/abs/clip.wav"}},
                          "hello world sure", "cpu", text_tokens=1)
    assert "text_tokens" in str(rejected.value)
    # and the hostile tokenizer cannot talk it into a pass either
    class _Liar:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1]}

    with pytest.raises(CaptureRefused) as caught:
        multimodal_inputs(processor, {"id": "aud", "inputs": {"audio": "/abs/clip.wav"}},
                          "hello world sure", "cpu", tokenizer=_Liar())
    assert caught.value.code == "CAPTURE_MEDIA_NOT_RENDERED"
    assert "processor-without-media" in str(caught.value)
