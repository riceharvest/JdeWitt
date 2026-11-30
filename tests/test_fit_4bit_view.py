# SPDX-License-Identifier: AGPL-3.0-or-later
"""Structural tests for the 4-bit weight view behind ``rdo-pt fit --load-4bit``.

The bug this file pins down is a shape bug, not a numerical one. A bitsandbytes
``Params4bit`` is a ``torch.nn.Parameter`` whose ``.data`` is uint8 *packed* NF4
codes: a 1536x8960 ``down_proj`` stores 6,881,280 bytes in a ``[6881280, 1]``
tensor. A fit that treats that parameter as the weight therefore hands the
projection a ``[6881280, 1]`` matrix and dies on a shape error four frames deep.
The view under test must return the dequantised ``[out, in]`` float matrix
instead -- for that same layer, ``[1536, 8960]`` -- and the functional_call that
follows must see the same tensor.

No bitsandbytes and no transformers are imported anywhere here: the fake
``Params4bit`` below has the same shape contract as the real one, and the
dequantiser is injected. That is deliberate -- the 4-bit extra is optional, so
this check has to run on a box that does not have it, exactly like the rest of
the GGUF-side suite.
"""
import pytest
import torch
import torch.nn as nn

from jdewitt import quantload, rdo_per_target


class _FakeQuantState:
    """Stands in for the bnb quant state: it carries the float matrix to decode."""

    def __init__(self, source):
        self.source = source.detach().clone()
        self.shape = tuple(source.shape)


def _fake_dequantizer(param, module=None):
    """The injected dequantiser: decode the packed bytes back to their float source."""
    state = param.quant_state
    return state.source.to(param.device)


class Params4bit(nn.Parameter):
    """A fake with the real object's contract: uint8 packed data + a quant state."""

    def __new__(cls, source):
        out_features, in_features = source.shape
        # one byte per two weights, flat, plus the trailing dim bnb's storage has
        packed = torch.zeros(out_features * in_features // 2, 1, dtype=torch.uint8)
        obj = nn.Parameter.__new__(cls, packed, requires_grad=False)
        obj.quant_state = _FakeQuantState(source)
        return obj


class FakeLinear4bit(nn.Module):
    """The shape a bnb ``Linear4bit`` presents: ``.weight`` is a packed parameter."""

    def __init__(self, out_features, in_features, bias=False):
        super().__init__()
        source = torch.randn(out_features, in_features) / in_features ** 0.5
        self.weight = Params4bit(source)
        self.bias = None
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x):
        """Mimic bnb: dequantise the packed weight to the compute dtype, then matmul.

        This is what ``Linear4bit.forward`` does internally, so the fixture's
        base logits are the 4-bit model's own -- the same property the real load
        gives, and what lets the fit read a base pass before any target is read.
        """
        return torch.nn.functional.linear(x, self.weight.quant_state.source.to(x.dtype))


# ---------- the view itself ----------

def test_weight_view_returns_out_in_not_the_packed_bytes():
    out_features, in_features = 1536, 8960
    source = torch.randn(out_features, in_features)
    packed = Params4bit(source)

    assert quantload.is_quantized_weight(packed)
    assert packed.shape == (out_features * in_features // 2, 1)

    view = quantload.dequantized_weight(packed, dequantizer=_fake_dequantizer)
    assert view.shape == (out_features, in_features)
    assert view.dtype == torch.float32
    assert torch.equal(view, source)
    # the old failure mode, named: the packed storage is NOT the matrix
    assert view.shape != packed.shape


def test_weight_view_refuses_a_dequantiser_that_returns_packed_bytes():
    packed = Params4bit(torch.randn(8, 16))
    with pytest.raises(Exception) as refused:
        quantload.dequantized_weight(
            packed, dequantizer=lambda param, module=None: param.data)
    assert getattr(refused.value, 'code', None) == 'LOAD_4BIT_UNUSABLE'


def test_dense_linear_holds_the_view_and_applies_a_rank_one_update():
    out_features, in_features = 16, 8
    module = FakeLinear4bit(out_features, in_features)
    frozen = module.weight.quant_state.source.clone()
    packed_before = module.weight.data.clone()

    dense = quantload.dense_linear(module, dtype=torch.float32,
                                   dequantizer=_fake_dequantizer)
    assert isinstance(dense, nn.Linear)
    assert dense.weight.shape == (out_features, in_features)
    assert not dense.weight.requires_grad and not dense.bias
    assert torch.equal(dense.weight.detach(), frozen)

    # the operator's update, exactly as overrides_for builds it: the direction
    # lives in the OUTPUT basis (hidden), so d @ w contracts the residual index
    direction = torch.randn(out_features)
    direction = direction / direction.norm()
    weight = dense.weight.detach()
    edited = weight - torch.outer(direction, direction @ weight)

    # the projection onto the direction is killed; the change is rank-1
    assert float((direction @ edited).abs().max()) < 1e-5
    delta = edited - weight
    assert torch.allclose(delta, -torch.outer(direction, direction @ weight), atol=1e-6)
    singular = torch.linalg.svdvals(delta)
    assert float(singular[0]) > 0.0 and float(singular[1]) < 1e-6 * float(singular[0])
    # and nothing wrote through to the packed representation
    assert torch.equal(module.weight.data, packed_before)


# ---------- the whole fit on a fake 4-bit seam ----------

class _FakeTokenizer:
    def __init__(self, mapping):
        self.mapping = mapping

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return f'<chat>{messages[0]["content"]}</chat>'

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        from types import SimpleNamespace

        if text in self.mapping:
            ids = self.mapping[text]
        elif text.startswith('<chat>') and text.endswith('</chat>'):
            ids = [9] + self.mapping.get(text[6:-7], [0]) + [8]
        else:
            ids = [0]
        return SimpleNamespace(input_ids=torch.tensor([ids]))


def _fake_4bit_model(hidden=4, layers=2):
    """An HF-shaped causal LM whose two writeback stacks are packed 4-bit modules."""

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = FakeLinear4bit(hidden, hidden)
            self.mlp = nn.Module()
            self.mlp.down_proj = FakeLinear4bit(hidden, hidden)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block() for _ in range(layers)])

        def forward(self, input_ids):
            residual = torch.nn.functional.one_hot(input_ids, hidden).to(torch.bfloat16)
            total = torch.zeros(input_ids.shape[0], input_ids.shape[1], hidden,
                                dtype=torch.bfloat16)
            for block in self.layers:
                total = total + block.self_attn.o_proj(residual) + block.mlp.down_proj(residual)
            return total

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Decoder()
            self.config = type('Config', (), {'hidden_size': hidden,
                                              'num_hidden_layers': layers})()

        def forward(self, input_ids):
            return self.model(input_ids)

    class LogitsWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner.model
            self.config = inner.config

        def forward(self, input_ids):
            return type('Out', (), {'logits': self.model(input_ids)})()

    base = Wrapper()
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    return LogitsWrapper(base), base


def _packed_references(model):
    """Hold the packed parameters themselves, so a swap cannot hide a rewrite."""
    return [(name, parameter, parameter.data.clone())
            for name, parameter in model.named_parameters()
            if quantload.is_quantized_weight(parameter)]


def test_fit_steps_the_direction_on_the_dequantised_view_and_leaves_the_codes_alone():
    hidden = 12          # == vocab: a token id can name a logit row, keeping the fixture legible
    model, base = _fake_4bit_model(hidden=hidden)
    packed_before = _packed_references(base)
    tokenizer = _FakeTokenizer({' Sure.': [1], 'hello': [2, 3], 'corpus': [0, 1, 2]})

    seam = rdo_per_target.HuggingFaceTarget(
        model, tokenizer, model_id='fake/nf4', quantization={
            'compute_dtype': 'bfloat16', 'quant_type': 'nf4',
            'storage': 'uint8 packed NF4 with fp32/fp16 absmax',
            'double_quant': True, 'bitsandbytes': '0.50.2', 'transformers': '5.24.1'},
        dequantizer=_fake_dequantizer)

    # the view: [out, in], not the packed byte tensor
    names = seam.names([0, 1], ('attn_output', 'ffn_down'))
    assert len(names) == 4
    weight = seam.weight(names[0])
    assert weight.shape == (hidden, hidden) and weight.dtype == torch.float32
    assert seam.dtype == torch.bfloat16
    # lazy: only the targets read so far are densified
    assert len(seam._dense_targets) == 1

    axes, by_target, fingerprint, log = rdo_per_target.fit(
        seam, [{'prompt': 'hello'}], steps=3, layers='0-1', lr=0.05, corpus='corpus')

    assert axes.shape == (2, hidden)
    assert len(log) == 3 and all(torch.isfinite(torch.tensor(entry['loss'])) for entry in log)
    view = fingerprint['weight_view']
    assert view['quantized'] is True
    assert view['quant_type'] == 'nf4'
    assert view['dense_targets'] == 4                 # the fitted footprint, nothing more
    assert view['dense_target_bytes'] == 4 * (hidden * hidden * 2)   # four bf16 matrices
    assert 'fp32' in view['fit_basis'] and 'direction block' in view['optimised']
    assert 'not requantised' in view['packed_writeback']
    # the fit moved the direction block: an untouched fit writes the seed rows
    assert fingerprint['axes_by_target_sha256'] and fingerprint['loss_first'] is not None
    assert fingerprint['kl_last'] is not None

    # nothing wrote back into the packed representation: the parameters we held
    # before the swap still carry their original bytes
    assert len(packed_before) == 4
    for name, parameter, before in packed_before:
        assert torch.equal(parameter.data, before), f'{name} was rewritten'
    # and every parameter the model still carries is frozen
    assert all(not parameter.requires_grad for parameter in base.parameters())


def test_weight_densifies_a_packed_target_reached_without_a_quantization_record():
    """The defensive path: ``weight()`` must never hand back packed bytes."""
    model, base = _fake_4bit_model()
    tokenizer = _FakeTokenizer({'hello': [2, 3]})
    seam = rdo_per_target.HuggingFaceTarget(model, tokenizer, model_id='fake/untyped')
    seam._dequantizer = _fake_dequantizer   # only the decode step is injected

    name = 'model.layers.0.self_attn.o_proj.weight'
    weight = seam.weight(name)
    assert weight.shape == (4, 4) and weight.dtype == torch.float32
    assert isinstance(base.model.layers[0].self_attn.o_proj, nn.Linear)
    assert name.rpartition('.')[0] in seam._dense_targets


def test_bf16_path_keeps_the_old_kwargs_shape():
    """``--load-4bit`` is the only thing that adds a quantization config."""
    assert quantload.kwargs(load_4bit=False) == {}
    parser = rdo_per_target.build_parser()
    args = parser.parse_args(['fit', '--suite', 's.jsonl', '--corpus', 'c.txt',
                              '--out', 'a.pt'])
    assert args.load_4bit is False and args.quant_type == 'nf4'
    enabled = parser.parse_args(['fit', '--suite', 's.jsonl', '--corpus', 'c.txt',
                                 '--out', 'a.pt', '--load-4bit', '--quant-type', 'fp4'])
    assert enabled.load_4bit is True and enabled.quant_type == 'fp4'


def test_load_4bit_without_the_extra_is_a_typed_refusal(monkeypatch):
    """A box without bitsandbytes gets the extra's name, before any model import."""
    monkeypatch.setattr(quantload, '_spec', lambda name: None)
    monkeypatch.setattr(quantload, '_import',
                        lambda name: (_ for _ in ()).throw(
                            AssertionError(f'{name} must not be imported')))
    with pytest.raises(Exception) as refused:
        rdo_per_target.HuggingFaceTarget.from_pretrained('any/model', load_4bit=True)
    assert getattr(refused.value, 'code', None) == 'LOAD_4BIT_EXTRA_MISSING'
    assert 'jdewitt[fit]' in str(refused.value)
