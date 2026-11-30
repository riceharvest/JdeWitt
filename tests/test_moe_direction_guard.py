"""The router-axis separability guard.

A mean-difference direction always yields a positive ``gap``, so alpha used to
be calibrated even when the direction separated nothing (a real run drove a
router 22x its own RMS and produced damaged output). The guard refuses below a
stated AUROC floor unless the caller opts into measuring a weak direction.
"""
from __future__ import annotations

import numpy as np
import pytest

from jdewitt import moe


def test_auroc_of_a_separable_direction_is_near_one() -> None:
    rng = np.random.default_rng(1)
    refusal = rng.normal(size=(40, 8)) + 2.0
    harmless = rng.normal(size=(40, 8)) - 2.0
    direction = refusal.mean(axis=0) - harmless.mean(axis=0)
    direction = direction / np.linalg.norm(direction)
    assert moe.direction_auroc(refusal, harmless, direction) > 0.99


def test_a_chance_direction_is_refused() -> None:
    rng = np.random.default_rng(0)
    refusal, harmless = rng.normal(size=(30, 8)), rng.normal(size=(30, 8))
    weight = rng.normal(size=(4, 8))
    with pytest.raises(moe.MoeAxesRefused, match='AUROC'):
        moe.derive_router_axis(refusal, harmless, weight, top_k=2, target_shift=1.0)


def test_allow_weak_returns_the_measurement_instead_of_raising() -> None:
    rng = np.random.default_rng(0)
    refusal, harmless = rng.normal(size=(30, 8)), rng.normal(size=(30, 8))
    weight = rng.normal(size=(4, 8))
    entry = moe.derive_router_axis(refusal, harmless, weight, top_k=2, target_shift=1.0,
                                   allow_weak=True)
    provenance = entry['provenance']
    assert provenance['direction_auroc'] < 0.75
    assert provenance['alpha_over_router_rms'] is not None
