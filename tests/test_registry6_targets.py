# SPDX-License-Identifier: AGPL-3.0-or-later
"""The six trace layouts resolve on the real transformers classes, not just on paper.

These run only where torch + transformers are installed (the GGUF/registry tests do
not need them). They prove the registration is load-bearing:

* for five families ``discover_targets('writeback')`` finds exactly the modules the
  graph trace reported -- the registry pattern really walks the module tree;
* an ``Editor`` can be constructed on each of those five, so the writeback surface
  is installable, not merely named;
* GPT-2's ``Conv1D`` weights are refused by the source-side adapter (a typed
  ValueError), which is the caveat gpt2.yaml and REGISTRY6.md state;
* the fused expert read of Mixtral/OLMoE/Granite-MoE is refused for a `full`
  surface instead of being silently skipped.

No checkpoint is loaded: random tiny weights, meta-free CPU, no GPU.
"""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')

from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from jdewitt.editor import Editor, discover_targets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRACE = json.loads((ROOT / 'verification' / 'registry6' / 'trace-writers.json').read_text())
INSTALLABLE = ('mixtral', 'olmoe', 'granitemoe', 'gpt_neox', 'cohere')


def tiny(model_type):
    config = AutoConfig.for_model(model_type, vocab_size=128, hidden_size=32, intermediate_size=48,
                                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                  max_position_embeddings=64, moe_intermediate_size=24,
                                  num_experts=6, num_local_experts=6, num_experts_per_tok=2,
                                  shared_expert_intermediate_size=40)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize('family', INSTALLABLE)
def test_writeback_targets_are_the_trace_writers(family):
    model = tiny(family)
    layers, targets = discover_targets(model, 'writeback')
    assert len(layers) == TRACE['rows'][family]['layers'] == 2
    # A fused expert weight is a parameter on the experts module; the trace sees
    # the module that performs the write, so fold the parameter path to its owner.
    found = {path if isinstance(module, torch.nn.Module) else path.rsplit('.', 1)[0]
             for _index, _group, _side, path, module in targets}
    traced = {writer['name'] for writer in TRACE['rows'][family]['writers']}
    assert found == traced
    kinds = {(path if isinstance(module, torch.nn.Module) else path.rsplit('.', 1)[0]): group
             for _index, group, _side, path, module in targets}
    assert kinds == {writer['name']: writer['kind'] for writer in TRACE['rows'][family]['writers']}


@pytest.mark.parametrize('family', INSTALLABLE)
def test_an_editor_can_be_built_on_every_installable_family(family):
    model = tiny(family)
    editor = Editor(model, rank=1)
    assert editor.groups == ['attn', 'mlp']
    assert len(editor.targets) == 4
    for index, group, side, _parent, _name, adapter in editor.targets:
        assert index in (0, 1) and group in ('attn', 'mlp') and side == 'output'
        assert adapter.direction_width() == model.config.hidden_size


@pytest.mark.parametrize('family', ['gpt_neox', 'cohere'])
def test_dense_read_surfaces_resolve_for_the_families_that_have_them(family):
    model = tiny(family)
    _layers, targets = discover_targets(model, 'full')
    assert {group for _i, group, _s, _p, _m in targets} == {'attn', 'mlp', 'attn_in', 'mlp_in'}
    # gpt_neox: fused qkv read + one FFN read => 4 per layer. cohere: q/k/v and
    # gate/up read separately => 7 per layer.
    assert len(targets) == {'gpt_neox': 8, 'cohere': 14}[family]


@pytest.mark.parametrize('family', ('mixtral', 'olmoe', 'granitemoe'))
def test_fused_expert_reads_are_refused_not_silently_skipped(family):
    model = tiny(family)
    with pytest.raises(ValueError, match='Input-side editing needs a dense Linear'):
        discover_targets(model, 'full')


def test_gpt2_conv1d_storage_is_refused_by_the_source_side_adapter():
    """The GGUF side resolves; the torch side says exactly why it cannot."""
    model = tiny('gpt2')
    with pytest.raises(ValueError, match='Unsupported output weight layout'):
        discover_targets(model, 'writeback')
