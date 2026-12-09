# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the realized-edit audit from a checkout: ``python scripts/scale_audit.py``.

The engine lives in :mod:`jdewitt.scaleaudit` so ``jdewitt scale-audit`` and this script
are one implementation; see that module's docstring for what the number means.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jdewitt.scaleaudit import main  # noqa: E402  (path set up above)

if __name__ == '__main__':
    raise SystemExit(main())
