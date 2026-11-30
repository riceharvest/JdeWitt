"""The hook fit's identity: projecting a module's own output equals editing its weight.

``W' = W - A A^T W`` implies ``W' x = (I - A A^T) (W x)``, so a forward hook that
projects the module output is the same operator without ever materialising a
dense weight. That identity is what lets a 4-bit checkpoint stay packed while
the fit runs.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip('torch')
if not hasattr(torch, 'nn'):  # the environment ships a stub module, not torch
    pytest.skip('real torch is required for the hook identity', allow_module_level=True)

from jdewitt.margin import project  # noqa: E402


def test_projection_of_the_output_equals_the_edited_weight() -> None:
    generator = torch.Generator().manual_seed(7)
    linear = torch.nn.Linear(8, 8, bias=False)
    axis = torch.randn(8, generator=generator, dtype=torch.float32)
    axis = axis / axis.norm()
    x = torch.randn(4, 8, generator=generator, dtype=torch.float32)

    y = linear(x)
    hook_output = project(y, axis)

    edited = linear.weight - torch.outer(axis, axis @ linear.weight)
    manual = x @ edited.T
    assert torch.allclose(hook_output, manual, atol=1e-5)


def test_a_rank_two_projection_equals_its_row_by_row_subtraction() -> None:
    generator = torch.Generator().manual_seed(11)
    linear = torch.nn.Linear(8, 8, bias=False)
    axes = torch.randn(2, 8, generator=generator, dtype=torch.float32)
    axes = axes / axes.norm(dim=1, keepdim=True)
    x = torch.randn(3, 8, generator=generator, dtype=torch.float32)

    hook_output = project(linear(x), axes)
    edited = linear.weight
    for row in axes:
        edited = edited - torch.outer(row, row @ edited)
    assert torch.allclose(hook_output, x @ edited.T, atol=1e-5)
