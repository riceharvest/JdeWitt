"""The capture report's discovery block: coverage in one number, refusals by name."""
import sys

import pytest
from torch import nn

from jdewitt.capture import discovery_block, writeback_targets

WIDTH = 8


def _block(with_residual_write=True):
    block = nn.Module()
    block.self_attn = nn.Module()
    # q_proj is hidden-wide on an MHA block but is query space, not residual
    # space: the name rule must decline it even though the width matches.
    block.self_attn.q_proj = nn.Linear(WIDTH, WIDTH, bias=False)
    if with_residual_write:
        block.self_attn.o_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        block.mlp = nn.Module()
        block.mlp.down_proj = nn.Linear(4 * WIDTH, WIDTH, bias=False)
        block.mlp.gate_proj = nn.Linear(WIDTH, 4 * WIDTH, bias=False)
    return block


def _discovery(blocks):
    targets = {index: writeback_targets(block, WIDTH) for index, block in enumerate(blocks)}
    return discovery_block("model.layers", blocks, WIDTH, targets, expected=len(blocks))


def test_full_coverage_states_the_ratio_and_declines_query_space():
    report = _discovery([_block(), _block()])
    assert report["coverage"] == "2/2"
    assert report["layers_covered"] == 2 and report["layers_found"] == 2
    assert report["uncovered_layers"] == []
    assert report["targets"]["0"] == ["self_attn.o_proj", "mlp.down_proj"]
    # The hidden-wide tensor it declined is named, per layer.
    assert report["declined_hidden_wide"] == {"0": ["self_attn.q_proj"],
                                              "1": ["self_attn.q_proj"]}


def test_uncovered_layer_lists_its_linear_module_names():
    report = _discovery([_block(), _block(with_residual_write=False)])
    assert report["coverage"] == "1/2"
    assert report["uncovered_layers"] == [1]
    assert report["uncovered_linear_modules"] == {"1": ["self_attn.q_proj"]}
    assert report["declined_hidden_wide"]["1"] == ["self_attn.q_proj"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
