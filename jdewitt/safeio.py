# SPDX-License-Identifier: AGPL-3.0-or-later
"""Restricted deserialization for axis, record, checkpoint and plan ``.pt`` files.

Every ``.pt`` document jdewitt reads from disk goes through ``torch.load`` with
``weights_only=True``: the weights-only unpickler refuses arbitrary globals, so a
crafted axis or capture cannot run code while it is being loaded. This module is
the one place that call is made. It

  * names the failures as typed codes -- ``AXIS_UNREADABLE`` for a direction
    file, ``RECORDS_UNREADABLE`` for a capture, ``CHECKPOINT_UNREADABLE`` for
    resumable optimiser state;
  * adds torch's own ``TorchVersion`` metadata class to the allowlist and
    normalizes it to a plain ``str`` after the load. Writers stored
    ``torch.__version__``, which is a ``str`` subclass; refusing those files
    would break committed axes without making anyone safer;
  * validates the loaded object against an explicit allowlist -- the container
    types (dict/list/tuple/set/frozenset), primitive scalars and torch tensors --
    and refuses anything else;
  * never falls back to the full pickle loader. A torch too old to know
    ``weights_only`` is a typed refusal, not a silent downgrade.
"""
from __future__ import annotations

from contextlib import nullcontext

AXIS_UNREADABLE = 'AXIS_UNREADABLE'
RECORDS_UNREADABLE = 'RECORDS_UNREADABLE'
CHECKPOINT_UNREADABLE = 'CHECKPOINT_UNREADABLE'


class SafeLoadError(ValueError):
    """A ``.pt`` document that is not a weights-only payload jdewitt can read."""

    code = 'UNREADABLE'

    def __init__(self, code, source, detail):
        self.code = code
        self.source = str(source)
        self.detail = str(detail)
        super().__init__(f'{self.code}: {self.source}: {self.detail}')


class AxisUnreadable(SafeLoadError):
    code = AXIS_UNREADABLE

    def __init__(self, source, detail):
        super().__init__(self.code, source, detail)


class RecordsUnreadable(SafeLoadError):
    code = RECORDS_UNREADABLE

    def __init__(self, source, detail):
        super().__init__(self.code, source, detail)


class CheckpointUnreadable(SafeLoadError):
    code = CHECKPOINT_UNREADABLE

    def __init__(self, source, detail):
        super().__init__(self.code, source, detail)


def _name(source):
    """The operand as the user wrote it. A path IS the name; `<memory>` is a last resort.

    Reading `source.name` alone reported every path operand as `<memory>`, so a
    refusal for `/tmp/missing.pt` named no path and the reader had to guess which
    operand was wrong.
    """
    if isinstance(source, (str, bytes)) or hasattr(source, '__fspath__'):
        return str(source)
    name = getattr(source, 'name', None)
    return name if isinstance(name, str) and name else '<memory>'


def torch_state():
    """``(state, detail)``: can this interpreter read a torch document, and if not, why.

    ``state`` is ``absent``, ``hollow``, ``broken`` or ``usable``. A *directory* named
    torch on sys.path satisfies ``importlib.util.find_spec`` but imports as an empty
    namespace package with no ``load``: that is ``hollow``, the state that used to
    arrive as an AttributeError out of a loader. It is decided from the spec, so a
    caller that only needs the verdict -- a header-only check in a Space, before any
    download -- never pays for the import. The import runs only when a real module is
    on the path, which is the only case where importing can answer anything.
    """
    import importlib.util

    try:
        spec = importlib.util.find_spec('torch')
    except (ImportError, ValueError) as error:
        return 'broken', str(error)
    if spec is None:
        return 'absent', 'torch is not installed'
    if spec.origin in (None, 'namespace'):
        return 'hollow', f'{spec.origin} via {list(spec.submodule_search_locations or [])}'
    try:
        import torch
    except ImportError as error:
        return 'broken', str(error)
    except Exception as error:  # noqa: BLE001 - a torch that raises on import is unusable
        return 'broken', f'{type(error).__name__}: {error}'
    if not hasattr(torch, 'load') or not hasattr(torch, 'Tensor'):
        return 'hollow', getattr(torch, '__file__', None)
    return 'usable', getattr(torch, '__version__', None)


def _import_torch(refusal, source):
    state, detail = torch_state()
    if state in ('absent', 'broken'):
        raise refusal(_name(source),
                      f'reading a .pt file needs torch from the "fit" extra; install it '
                      f'with `pip install "jdewitt[fit]"` ({detail})')
    if state == 'hollow':
        # A directory named torch on sys.path imports as an empty namespace package;
        # saying so beats an AttributeError traceback out of a refusal path.
        raise refusal(_name(source),
                      f'the torch this interpreter imports is not a usable build '
                      f'({detail}); install the "fit" extra with '
                      f'`pip install "jdewitt[fit]"` -- this loader reads torch documents '
                      f'only, and the .npy/.npz interchange is accepted by the commands '
                      f'that advertise it (--moe-axes, --protect-basis, .npy deltas), not '
                      f'by this path')
    import torch
    return torch


def _version_globals(torch):
    """torch's own ``TorchVersion`` metadata class, or nothing on a build without it."""
    module = getattr(torch, 'torch_version', None)
    cls = getattr(module, 'TorchVersion', None)
    return [cls] if cls is not None else []


def _allowlist(torch, classes):
    """A context that permits exactly ``classes`` beyond torch's own allowlist."""
    if not classes:
        return nullcontext()
    serialization = torch.serialization
    context = getattr(serialization, 'safe_globals', None)
    if context is not None:
        return context(classes)
    add = getattr(serialization, 'add_safe_globals', None)
    if add is not None:
        add(classes)
    return nullcontext()


def _normalize(value, torch, where='payload'):
    """``TorchVersion`` -> ``str``; validate every node against the allowlist."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, str):
        # TorchVersion subclasses str; the payload carries its text, never the class.
        return str(value)
    if value is None or isinstance(value, (bytes, bytearray, int, float, bool, complex)):
        return value
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            normalized_key = _normalize(key, torch, f'{where} key')
            if isinstance(normalized_key, (dict, list, set)) or isinstance(normalized_key, torch.Tensor):
                raise TypeError(f'{where} has a {type(key).__name__} key; only scalar or '
                                f'tuple-of-scalar keys are allowed')
            out[normalized_key] = _normalize(item, torch, f'{where}[{key!r}]')
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_normalize(item, torch, f'{where}[{index}]')
                 for index, item in enumerate(value)]
        if isinstance(value, tuple):
            return tuple(items)
        if isinstance(value, list):
            return items
        if isinstance(value, set):
            return set(items)
        return frozenset(items)
    raise TypeError(f'{where} holds {type(value).__module__}.{type(value).__name__}, which '
                    f'is outside the tensor/container allowlist')


def _load(source, refusal, map_location, mmap=False):
    # Existence BEFORE the runtime. A nonexistent --records used to answer "the torch
    # this interpreter imports is not a usable build", which blames the toolchain for a
    # typo in an operand: the same misdiagnosis class as an OOM reported as a bad
    # checkpoint. The operand is checked first, and the refusal names it.
    if isinstance(source, (str, bytes)) or hasattr(source, '__fspath__'):
        from pathlib import Path as _Path
        path = _Path(source)
        if not path.exists():
            raise refusal(str(source), 'this file does not exist; nothing was read (check the '
                                       'operand path, not the torch install)')
        if path.is_dir():
            raise refusal(str(source), 'this operand is a directory; a records/axis file is a '
                                       'single .pt document')
    torch = _import_torch(refusal, source)
    extra = {'mmap': True} if mmap else {}
    try:
        with _allowlist(torch, _version_globals(torch)):
            payload = torch.load(source, map_location=map_location, weights_only=True, **extra)
    except TypeError as error:
        raise refusal(_name(source),
                      f'this torch build cannot read a weights-only document '
                      f'({type(error).__name__}: {error}); no full-pickle fallback is '
                      f'offered -- upgrade torch, or re-export the data as .npy/.npz for a '
                      f'command that accepts that interchange (this loader does not)') from error
    except Exception as error:
        raise refusal(_name(source), f'{type(error).__name__}: {error}') from error
    try:
        return _normalize(payload, torch)
    except TypeError as error:
        raise refusal(_name(source), str(error)) from error


def load_axis(source, *, map_location='cpu', mmap=False):
    """An axis/plan payload: tensors and metadata only, never a pickled object."""
    return _load(source, AxisUnreadable, map_location, mmap)


def load_records(source, *, map_location='cpu', mmap=False):
    """A capture/records payload: tensors and metadata only, never a pickled object."""
    return _load(source, RecordsUnreadable, map_location, mmap)


def load_checkpoint(source, *, map_location='cpu', mmap=False):
    """Resumable optimiser state: tensors and metadata only, never a pickled object.

    ``mmap`` is passed through for a payload that must not be copied into RAM
    (a multi-GB fitted lens read to pick one checkpoint): the allowlist walk
    reads structure, never tensor data, so the mapping stays lazy.
    """
    return _load(source, CheckpointUnreadable, map_location, mmap)
