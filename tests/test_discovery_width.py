"""Width-based writer discovery must hold on names it has never seen.

The 27B fit resolved 7 attention writers across 27 layers because the target
table only knew `self_attn.o_proj`. Discovery now selects by output width, so
these seeded graphs randomise the module names and check the discovered set is
exactly the residual-wide set inside the requested layers, kinds respected.
"""
from __future__ import annotations

import random

from jdewitt.rdo_per_target import discover_writeback_names

HIDDEN = 64
WIDE = 256
ATTENTION_NAMES = ('self_attn.o_proj', 'linear_attn.out_proj', 'mixer.out', 'attn.o')
FFN_NAMES = ('mlp.down_proj', 'ffn.c_proj', 'feed_forward.out')
OTHER_NAMES = ('mlp.gate_proj', 'mlp.up_proj', 'lm_head')


class _Module:
    def __init__(self, out_features):
        self.out_features = out_features


class _Model:
    def __init__(self, modules):
        self._modules = modules

    def named_modules(self):
        return list(self._modules)


def _graph(seed):
    rng = random.Random(seed)
    layers = list(range(rng.randint(1, 4)))
    modules, expected = [], set()
    for layer in layers:
        chosen = rng.sample(ATTENTION_NAMES, k=rng.randint(1, len(ATTENTION_NAMES)))
        for leaf in chosen:
            modules.append((f'model.layers.{layer}.{leaf}', _Module(HIDDEN)))
            expected.add((f'model.layers.{layer}.{leaf}.weight', 'attn_output'))
        chosen = rng.sample(FFN_NAMES, k=rng.randint(1, len(FFN_NAMES)))
        for leaf in chosen:
            modules.append((f'model.layers.{layer}.{leaf}', _Module(HIDDEN)))
            expected.add((f'model.layers.{layer}.{leaf}.weight', 'ffn_down'))
        for leaf in OTHER_NAMES:
            modules.append((f'model.layers.{layer}.{leaf}', _Module(WIDE)))
    modules.append(('model.embed_tokens', _Module(HIDDEN)))
    return _Model(modules), layers, expected


def test_width_discovery_matches_the_expected_set_on_random_names() -> None:
    for seed in range(10):
        model, layers, expected = _graph(seed)
        found = discover_writeback_names(model, layers, ['attn_output', 'ffn_down'], HIDDEN)
        assert set(found) == {name for name, _kind in expected}


def test_width_discovery_honours_the_kind_filter() -> None:
    model, layers, expected = _graph(3)
    found = discover_writeback_names(model, layers, ['ffn_down'], HIDDEN)
    assert set(found) == {name for name, kind in expected if kind == 'ffn_down'}


def test_a_module_outside_the_requested_layers_is_not_selected() -> None:
    model = _Model([('model.layers.9.self_attn.o_proj', _Module(HIDDEN)),
                    ('model.layers.10.self_attn.o_proj', _Module(HIDDEN))])
    assert discover_writeback_names(model, [9], ['attn_output'], HIDDEN) == [
        'model.layers.9.self_attn.o_proj.weight']


def test_a_shared_module_named_once_is_still_selected() -> None:
    shared = _Module(HIDDEN)
    model = _Model([('model.layers.0.mixer.out', shared),
                    ('model.layers.1.mlp.down_proj', shared)])
    found = discover_writeback_names(model, [0, 1], ['attn_output', 'ffn_down'], HIDDEN)
    assert found == ['model.layers.0.mixer.out.weight', 'model.layers.1.mlp.down_proj.weight']
