# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-local compiler paths for the Intel level-zero runtime.

Nothing here imports a model runtime: it only appends the oneAPI include and library
directories to ``CPATH``/``LIBRARY_PATH`` when they exist under ``~/.local``.

It lives in its own module because ``jdewitt doctor`` used to reach it through
``jdewitt.pipeline``, and pipeline imports optuna, torch and huggingface_hub at module
scope. On a plain install the device check then died with ``EXTRA_MISSING: optuna``
even though the only thing it needs is torch: the message named a package the user did
not ask for and could not act on. Moving the helper out means ``doctor`` now refuses
with the package it actually needs. ``jdewitt.pipeline`` re-exports this function, so
every existing import keeps working.
"""
from __future__ import annotations

import os
from pathlib import Path


def configure_compiler_paths():
    # Process-local setup only, never mutate shell rc files or global oneAPI installs.
    root = Path.home() / '.local'
    if (root / 'include/level_zero/ze_api.h').is_file():
        os.environ['CPATH'] = str(root / 'include') + (
            ':' + os.environ['CPATH'] if os.environ.get('CPATH') else '')
    if (root / 'lib/libze_loader.so').exists():
        os.environ['LIBRARY_PATH'] = str(root / 'lib') + (
            ':' + os.environ['LIBRARY_PATH'] if os.environ.get('LIBRARY_PATH') else '')
