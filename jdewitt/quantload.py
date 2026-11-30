# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lazy 4-bit (bitsandbytes nf4) loading for the capture/fit half.

The capture side reads residuals off a live HF checkpoint. A full bf16 copy of a
large checkpoint does not fit the box that runs the capture, so the capture needs a
4-bit weight path. That path is an *optional extra*: ``torch``, ``transformers`` and
``bitsandbytes`` are the ``fit`` extra, never core dependencies, and every GGUF-side
command (edit, route, bank, revert, verify) must keep working with none of them
installed.

Two rules this module enforces:

* **Nothing is imported until a 4-bit load is actually requested.** Importing this
  module imports ``importlib.util`` and ``sys`` and nothing else, so a help path, a
  ``commands`` manifest or a bank edit never wakes torch up. The probe and the
  config builder import on call and on success only.
* **A missing or unusable runtime is a typed refusal that names the extra.** A bare
  ``ImportError`` from inside ``transformers`` reads like a broken installation; the
  operator needs to know that this is the optional half and what to install. So the
  refusal carries ``LOAD_4BIT_EXTRA_MISSING`` (the package is not installed) or
  ``LOAD_4BIT_UNUSABLE`` (the package is installed but cannot produce a 4-bit
  module) and the message names ``pip install "jdewitt[fit]"``.

What "usable" means here is deliberately narrow and measured, not assumed: the
package imports, it exposes ``nn.Linear4bit`` and ``functional.dequantize_4bit``, and
``transformers`` exposes ``BitsAndBytesConfig``. A host with a bitsandbytes that
imports but cannot quantize (a CPU-only wheel of an old revision, a broken CUDA
build) is ``LOAD_4BIT_UNUSABLE`` with its own error text, not a silent fall back to
full precision — a silent fall back is how a capture ends up labelled ``4-bit``
while holding bf16 weights.

The compute dtype is bf16, matching the rest of the tool: ``dtype='bfloat16'`` maps
to ``bnb_4bit_compute_dtype=torch.bfloat16`` and ``bnb_4bit_quant_type='nf4'`` with
double quantization on. The stored weight becomes ``uint8`` packed NF4, which is
also why an in-memory residual-write projection cannot be applied to it: the
4-bit weights are packed codes, not dense floats, so ``--load-4bit`` together with
``--apply-axis`` is refused (``LOAD_4BIT_INCOMPATIBLE``) instead of quietly editing
packed bytes.
"""
from __future__ import annotations

import importlib.util

# The extra that carries torch/transformers/bitsandbytes (pyproject `[project.optional-dependencies]`).
FIT_EXTRA = 'fit'
INSTALL_HINT = 'pip install "jdewitt[fit]"'

# What a usable runtime has to expose. Kept as data so the probe's message names the
# missing capability instead of "something went wrong".
REQUIRED_BITSANDBYTES = ('nn.Linear4bit', 'functional.dequantize_4bit')

QUANT_TYPES = ('nf4', 'fp4')


def _spec(name):
    """``importlib.util.find_spec`` behind one seam, so absence is testable."""
    return importlib.util.find_spec(name)


def _import(name):
    """``importlib.import_module`` behind one seam, so a broken import is testable."""
    import importlib
    return importlib.import_module(name)


def probe():
    """Availability of the 4-bit runtime as JSON-safe facts; never raises.

    ``available`` is true only when the probe reached a real ``Linear4bit`` and the
    dequantizer; ``reason`` says which requirement failed when it is false. This
    imports bitsandbytes (and therefore torch) when it is installed, so callers that
    must stay model-free do not call it.
    """
    report = {'available': False, 'bitsandbytes': None, 'transformers': None,
              'missing': [], 'reason': None, 'extra': FIT_EXTRA, 'install': INSTALL_HINT}
    for name in ('bitsandbytes', 'transformers'):
        if _spec(name) is None:
            report['missing'].append(name)
    if report['missing']:
        report['reason'] = ('not installed: ' + ', '.join(report['missing'])
                            + f' (the {FIT_EXTRA!r} extra: {INSTALL_HINT})')
        return report
    try:
        bnb = _import('bitsandbytes')
    except Exception as error:  # a broken shared library, not a missing package
        report['reason'] = (f'bitsandbytes is installed but failed to import '
                            f'({type(error).__name__}: {error}); reinstall the '
                            f'{FIT_EXTRA!r} extra: {INSTALL_HINT}')
        return report
    report['bitsandbytes'] = str(getattr(bnb, '__version__', 'unknown'))
    absent = [name for name in REQUIRED_BITSANDBYTES
              if getattr(getattr(bnb, name.split('.')[0], None), name.split('.')[1], None) is None]
    if absent:
        report['reason'] = (f'bitsandbytes {report["bitsandbytes"]} does not expose '
                            + ', '.join(absent)
                            + f'; this build cannot quantize ({INSTALL_HINT})')
        return report
    try:
        transformers = _import('transformers')
    except Exception as error:
        report['reason'] = (f'transformers is installed but failed to import '
                            f'({type(error).__name__}: {error}); reinstall the '
                            f'{FIT_EXTRA!r} extra: {INSTALL_HINT}')
        return report
    report['transformers'] = str(getattr(transformers, '__version__', 'unknown'))
    if getattr(transformers, 'BitsAndBytesConfig', None) is None:
        report['reason'] = (f'transformers {report["transformers"]} exposes no BitsAndBytesConfig; '
                            f'4-bit loading needs transformers >= 4.30 ({INSTALL_HINT})')
        return report
    report['available'] = True
    return report


def refusal_for(report):
    """The typed refusal for an unusable probe, or ``None`` when it is usable."""
    from .errors import Load4BitRefused

    if report['available']:
        return None
    code = 'LOAD_4BIT_EXTRA_MISSING' if report['missing'] else 'LOAD_4BIT_UNUSABLE'
    return Load4BitRefused(code, f'--load-4bit needs the {FIT_EXTRA!r} extra: {report["reason"]}')


def require():
    """The probe's report, or the typed refusal naming the extra."""
    report = probe()
    refusal = refusal_for(report)
    if refusal is not None:
        raise refusal
    return report


def quantization_config(compute_dtype='bfloat16', quant_type='nf4', double_quant=True):
    """A transformers ``BitsAndBytesConfig`` for nf4 with bf16 compute.

    Imports transformers on call only, after the probe, so an absent or broken
    runtime raises :class:`~jdewitt.errors.Load4BitRefused` instead of an
    ``ImportError`` from deep inside the loader.
    """
    from .errors import Load4BitRefused

    if quant_type not in QUANT_TYPES:
        raise Load4BitRefused('LOAD_4BIT_INCOMPATIBLE',
                              f'binary 4-bit quant type must be one of {QUANT_TYPES}; got {quant_type!r}')
    if compute_dtype not in ('bfloat16', 'float16'):
        raise Load4BitRefused('LOAD_4BIT_INCOMPATIBLE',
                              f'binary compute dtype must be bfloat16 or float16; got {compute_dtype!r}')
    report = require()
    import torch
    from transformers import BitsAndBytesConfig

    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=quant_type,
                                bnb_4bit_compute_dtype=getattr(torch, compute_dtype),
                                bnb_4bit_use_double_quant=bool(double_quant))
    return config, report


def describe(compute_dtype='bfloat16', quant_type='nf4', double_quant=True):
    """JSON-safe record of the 4-bit path a run used (goes into a capture identity)."""
    config, report = quantization_config(compute_dtype, quant_type, double_quant)
    return {'enabled': True, 'quant_type': quant_type, 'compute_dtype': compute_dtype,
            'double_quant': bool(double_quant),
            'storage': 'uint8 packed NF4 with fp32/fp16 absmax',
            'bitsandbytes': report['bitsandbytes'], 'transformers': report['transformers'],
            'config': type(config).__name__, 'extra': FIT_EXTRA,
            'note': 'weights load at 4 bits; activations and compute stay at the declared compute dtype, '
                    'so a captured residual is the 4-bit model\'s own and is not a bf16 capture'}


def kwargs(load_4bit=False, compute_dtype='bfloat16', apply_axis=None):
    """``from_pretrained`` kwargs for the capture loader.

    Returns ``{}`` when ``load_4bit`` is false, so the full-precision path is byte-for-byte
    the old one. With ``load_4bit`` true, refuses the one combination that cannot work:
    an in-memory residual-write projection applied to packed uint8 4-bit weights.
    """
    from .errors import Load4BitRefused

    if not load_4bit:
        return {}
    if apply_axis is not None:
        raise Load4BitRefused(
            'LOAD_4BIT_INCOMPATIBLE',
            f'--load-4bit and --apply-axis cannot be combined: a 4-bit weight is uint8 packed NF4 '
            f'codes, so a dense rank-1 projection has no float matrix to subtract from. Capture '
            f'unedited with --load-4bit, or drop --load-4bit to re-probe with the axis applied in '
            f'memory ({apply_axis})')
    config, _report = quantization_config(compute_dtype)
    return {'quantization_config': config}
