# SPDX-License-Identifier: AGPL-3.0-or-later
"""XeBit reader: the generator the sign vector comes from, and the layout gate.

The sign vector decides the basis every XeBit read is expressed in, and the cutter generates
it with ``std::mt19937``, not with numpy — so the port is pinned to the reference known-answer
vector for seed 5489 rather than to this repo's own output.

No checkpoint, no GPU, no torch.
"""
import pytest

from jdewitt import xebit


def test_mt19937_matches_reference_vector():
    """The reference MT19937 outputs for seed 5489 (init_genrand + tempering)."""
    generator = xebit._Mt19937(5489)
    assert [generator.next() for _ in range(5)] == [
        3499211612, 581869302, 3890346734, 3586334585, 545404204,
    ]


def test_int8_layout_pair_is_enforced():
    assert xebit._int8_layout({'int8': {'group_size': 128, 'had_block': 0}})[0] == 'int8_g128'
    assert xebit._int8_layout({'int8': {'group_size': 0, 'had_block': 128}})[0] == 'int8_had128'
    for declared in ({'int8': {'group_size': 64, 'had_block': 32}}, {}):
        with pytest.raises(xebit.XebitRefused):
            xebit._int8_layout(declared)


def test_unverifiable_sign_hash_is_refused():
    """A width with no published hash, or the wrong one, is refused rather than rotated blind."""
    with pytest.raises(xebit.XebitRefused):
        xebit.hadamard_signs(128, {'had_seed': 101})
    with pytest.raises(xebit.XebitRefused):
        xebit.hadamard_signs(128, {'had_seed': 101,
                                   'hadamard_sign_sha256': {'128': '0' * 64}})


def test_sign_width_must_be_a_whole_number_of_blocks():
    with pytest.raises(xebit.XebitRefused):
        xebit.hadamard_signs(100, {'had_seed': 101,
                                   'hadamard_sign_sha256': {'100': '0' * 64}})
