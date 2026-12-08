# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lazy 4-bit (bitsandbytes nf4) loading for the capture/fit half.

The capture side reads residuals off a live HF checkpoint. A full bf16 copy of a
large checkpoint does not fit the box that runs the capture, so the capture needs a
4-bit weight path. That path is an *optional extra*: ``torch``, ``transformers`` and
``bitsandbytes`` are the ``fit`` extra, never core dependencies, and the GGUF-side
commands (edit, route, revert, verify over two saved GGUF files) must keep working with
none of them installed.

A bank is the exception, and it is a format fact rather than a choice here: the pinned
bundle carries a torch-saved ``plan.pt`` (``jdewitt/registry.py`` ``BUNDLE_FORMAT``), so
``bank-apply`` and ``plan-unbundle`` need torch from the same extra on the CPU. What
must not happen is a bank *manifest* read -- ``bank-check``, the bank's geometry, a
plan listing -- waking torch, and it does not.

Two rules this module enforces:

* **Nothing is imported until a 4-bit load is actually requested.** Importing this
  module imports ``importlib.util`` and ``sys`` and nothing else, so a help path, a
  ``commands`` manifest or a bank manifest read never wakes torch up. The probe and the
  config builder import on call and on success only. (Reading a bank's *payload* is a
  different path and does need torch: see the exception above.)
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


def describe(compute_dtype='bfloat16', quant_type='nf4', double_quant=True, report=None):
    """JSON-safe record of the 4-bit path a run used (goes into a capture identity).

    ``report`` is an already-completed :func:`probe` report; passing it avoids a
    second import of bitsandbytes/transformers when the caller has one.
    """
    config, probed = quantization_config(compute_dtype, quant_type, double_quant)
    report = report or probed
    return {'enabled': True, 'quant_type': quant_type, 'compute_dtype': compute_dtype,
            'double_quant': bool(double_quant),
            'storage': 'uint8 packed NF4 with fp32/fp16 absmax',
            'bitsandbytes': report['bitsandbytes'], 'transformers': report['transformers'],
            'config': type(config).__name__, 'extra': FIT_EXTRA,
            'note': 'weights load at 4 bits; activations and compute stay at the declared compute dtype, '
                    'so a captured residual is the 4-bit model\'s own and is not a bf16 capture'}


def kwargs(load_4bit=False, compute_dtype='bfloat16', apply_axis=None, quant_type='nf4'):
    """``from_pretrained`` kwargs for the capture loader.

    Returns ``{}`` when ``load_4bit`` is false, so the full-precision path is byte-for-byte
    the old one. With ``load_4bit`` true, refuses the one combination that cannot work:
    an in-memory residual-write projection applied to packed uint8 4-bit weights.
    ``quant_type`` is the storage layout the probe/quantiser is asked for; it is
    ``nf4`` everywhere this tool measures, and ``fp4`` is accepted because the
    capture flag accepts it (recording which one was asked for is the point).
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
    config, _report = quantization_config(compute_dtype, quant_type)
    return {'quantization_config': config}


# ---------- the dequantised weight view (fit side) ----------
#
# A bnb ``Params4bit`` is a ``torch.nn.Parameter`` whose DATA is uint8 packed
# NF4 codes (one byte per two weights), not a float matrix. ``.float()`` on it
# returns the *packed bytes* -- for a 1536x8960 ``down_proj`` that is
# ``[6881280, 1]``, which is what a fit that treated the parameter as a weight
# once did, and it is why the first manual seam died on a shape error instead of
# fitting. The view below is the float matrix the projection actually needs: the
# quantised storage dequantised to ``[out, in]`` in the model's compute dtype.
#
# What is optimised is stated in the code, not left to a comment in a log: only
# the direction block ``a`` is optimised. The weight is a *frozen fp32
# dequantised copy*; the packed codes are never rewritten, because bitsandbytes
# has no differentiable quantiser and requantising every step would make the
# loss a step function of ``a``. This is the same basis the GGUF ``edit`` path
# works in (it dequantises a stored tensor to float before ``w -= scale * outer
# (a, a @ w)``), and it is bit-identical to what bnb's own matmul does
# internally: bnb dequantises the packed codes to the compute dtype and runs a
# dense matmul, so substituting the dequantised copy does not change the
# operator, only where its float copy lives.

PARAMS_4BIT = 'Params4bit'


def is_quantized_weight(value):
    """True for a bitsandbytes 4-bit parameter: packed uint8 + a quant state.

    Duck-typed on purpose: the fit seam must recognise the packed parameter
    without importing bitsandbytes (a test injects a fake with the same shape
    contract), and a future bnb that renames the class still announces itself
    through ``quant_state``/``bnb_quant_state``.
    """
    if value is None:
        return False
    if type(value).__name__ == PARAMS_4BIT:
        return True
    return getattr(value, 'quant_state', None) is not None or \
        getattr(value, 'bnb_quant_state', None) is not None


def quant_state_of(value):
    """The bnb quant state of a packed parameter, wherever this bnb version put it."""
    state = getattr(value, 'quant_state', None)
    if state is not None:
        return state
    state = getattr(value, 'bnb_quant_state', None)
    if isinstance(state, dict):
        # bnb keys this dict by device index; a single-device load uses 0.
        if not state:
            return None
        return state.get(0, state.get('0', next(iter(state.values()))))
    return state


def _bnb_dequantizer():
    """The default dequantiser: ``bnb.functional.dequantize_4bit`` on any device.

    Imports bitsandbytes on call only. The packed tensor is moved to its own
    quant state's device; bnb handles a CPU or CUDA packed tensor alike, and the
    fit's own device placement is whatever the model was loaded with.
    """
    def dequantize(param, module=None):
        import bitsandbytes.functional as functional

        state = quant_state_of(param)
        if state is None and module is not None:
            state = getattr(module, 'quant_state', None)
        if state is None:
            from .errors import Load4BitRefused

            raise Load4BitRefused(
                'LOAD_4BIT_UNUSABLE',
                f'{type(param).__name__} carries no quant state, so its uint8 bytes cannot be '
                f'dequantised; the checkpoint is not a bitsandbytes 4-bit weight')
        data = param.data if hasattr(param, 'data') else param
        return functional.dequantize_4bit(data.contiguous(), quant_state=state)

    return dequantize


def dequantized_weight(value, *, module=None, dequantizer=None, dtype=None):
    """A frozen weight as a float ``[out, in]`` matrix, dequantising 4-bit storage.

    A dense weight is returned unchanged in content (detached, cast). A packed
    ``Params4bit`` is dequantised through ``dequantizer`` (default: bnb) and the
    result is shape-checked: a 2-D matrix whose element count is not the packed
    byte count. The old failure -- the uint8 packed tensor handed to the
    projection as if it were the weight -- is refused here by that check rather
    than surfacing as a shape error four frames deeper.
    """
    import torch

    target_dtype = dtype or torch.float32
    if not is_quantized_weight(value):
        return value.detach().to(target_dtype)
    dequantizer = dequantizer or _bnb_dequantizer()
    tensor = dequantizer(value, module=module)
    if tensor.dim() != 2:
        # dequantize_4bit returns the storage's logical shape; a 1-D result means
        # this bnb revision did not reshape, and the projection needs [out, in].
        tensor = tensor.reshape(-1, tensor.shape[-1]) if tensor.dim() > 2 else tensor.reshape(1, -1)
    packed = getattr(value, 'data', value)
    if tensor.numel() == packed.numel() and tensor.dtype == torch.uint8:
        from .errors import Load4BitRefused

        raise Load4BitRefused(
            'LOAD_4BIT_UNUSABLE',
            f'the dequantiser returned the packed uint8 storage ({tuple(tensor.shape)}) instead '
            f'of a float matrix; the weight view cannot be built from packed codes')
    return tensor.detach().to(target_dtype).contiguous()


def dense_linear(module, *, dtype=None, dequantizer=None):
    """An ``nn.Linear`` holding the dequantised weight of a 4-bit module.

    The replacement is a plain frozen linear with the same ``[out, in]`` weight
    and bias, so ``torch.func.functional_call`` can substitute a per-step edited
    weight through the same module name. Its weight is a float copy: the packed
    codes are dropped, not rewritten, which is what makes the fit's basis
    explicit (see :func:`dequantized_weight`).
    """
    import torch

    weight = dequantized_weight(module.weight, module=module, dequantizer=dequantizer, dtype=dtype)
    bias = getattr(module, 'bias', None)
    bias = None if bias is None else bias.detach().to(weight.dtype)
    dense = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None,
                            device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        dense.weight.copy_(weight)
        if bias is not None:
            dense.bias.copy_(bias)
    dense.requires_grad_(False)
    return dense
