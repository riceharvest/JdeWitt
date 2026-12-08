# SPDX-License-Identifier: AGPL-3.0-or-later
"""Method parity adapters and the offline lab (plan Phase 6, Task 6.3).

The plan names this package ``jdewitt/methods/``. It cannot be that name:
:mod:`jdewitt.methods` is a module the edit path imports (``fit_directions``,
``fit_ara``, the signed ``IMPLEMENTED`` catalogue), and a package called
``methods`` would shadow it for every importer and every doc that cites
``methods.py``. The adapters therefore live here, next to the module they
describe rather than on top of it, and the catalogue in :mod:`jdewitt.methods`
is what a caller reads.

Three pieces:

``records``    torch-free reader for the capture's own ``records*.pt``, the
               matched-operand builder, and a fixture whose answer is planted.
``operators``  one numpy fit per method, same signature, for the lab.
``lab``        one harness, one metric set, every method, three seeds and a
               family-level bootstrap, with the behavioural rows left unmeasured.

Nothing here is an edit path and nothing here certifies anything.
"""
from __future__ import annotations

__all__ = ['operators', 'records', 'status']

from . import operators, records  # noqa: E402  (no cycle: neither imports jdewitt.*)


def status():
    """Per-method adapter status; imported lazily so ``-m jdewitt.methodparity.lab``
    does not import the module it is about to run."""
    from .lab import lab_status

    return lab_status()
