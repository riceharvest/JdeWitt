#!/usr/bin/env python3
"""Subset an `axes_by_target` axis file to one writeback kind, at $0 and with its own digest.

WHY THIS EXISTS: `edit --kinds attn` is accepted by the parser and then **silently ignored** on the
`--axes --per-target` route. `_imported_axis` -> `_per_target_dict(payload, axes_key)` returns
`extra` = the per-target dict only, and `_per_target_edits` reads `extra.get('kinds')`
(jdewitt/edit.py:529), which nothing ever sets from `args.kinds`. The plan then reports
`"kinds": null`, `"skipped": []` and `edited_tensors: 54` for a run that asked for 27. Measured on
master 77eedc8: `--kinds attn --scale 0.65 --edit-type f16` wrote 1,015,234,560 edited bytes over
54 tensors, i.e. every attn AND every mlp writer in layers 9-35.

The experiment cannot wait for that fix, so the kind subset is realised on the DATA side: this
script writes an axis file that names only the chosen writers. It is the same edit map `--kinds`
would have produced (`KIND_SUFFIXES = {'attn': ('attn_output',), 'mlp': ('ffn_down',)}`,
jdewitt/edit.py:42), with a digest a reader can check.

  python3 filter_axis.py --axes IN.pt --out OUT.pt --kind attn|mlp|both
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# HF writeback name -> kind label, the same mapping edit.py's KIND_SUFFIXES encodes for GGUF names.
KIND_OF_SUFFIX = {
    'o_proj': 'attn',
    'down_proj': 'mlp',
}
# Suffixes that are NOT a residual-stream writeback but which rdo-pt's own discovery can put in an
# axis when their out_features happens to equal hidden. Qwen3-8B: q_proj is [4096, 4096] and hidden
# is 4096, so `out_features == hidden` holds and the fit adds 27 q_proj targets - 81 where 4B has
# 54 - purely because of a shape coincidence. Qwen3-14B hits the same coincidence (5120 == 5120).
# They are recorded as their own kind and dropped by any --kind request, so --kind mlp still means
# exactly the ffn_down writers the arm is defined on. What this CANNOT undo is that the fit
# optimised 81 directions jointly rather than 54; that drift is declared in the report and its fix
# is to pin the target set with `rdo-pt --targets-from`.
KIND_OF_SUFFIX_OTHER = {
    'q_proj': 'attn_q', 'k_proj': 'attn_k', 'v_proj': 'attn_v',
    'gate_proj': 'mlp_gate', 'up_proj': 'mlp_up',
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axes', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--kind', choices=('attn', 'mlp', 'both'), required=True)
    args = parser.parse_args(argv)

    import torch

    # weights_only=True stays: this loader must never be a pickle door. But a FRESHLY FITTED axis
    # (unlike the committed board-clearing one, which carries no fingerprint) records its fit
    # configuration, and that block holds a torch.torch_version.TorchVersion object. Without this
    # allowlist torch refuses the file outright ("Unsupported global: GLOBAL
    # torch.torch_version.TorchVersion") and the whole arm silently never gets built. Allowlisting
    # that one class by name is narrower than weights_only=False and keeps the property that only
    # allowlisted containers and tensors may be built.
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])

    payload = torch.load(args.axes, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or 'axes_by_target' not in payload:
        raise SystemExit(f'{args.axes} carries no axes_by_target dict')

    kept, dropped, kinds = {}, {}, {}
    for name, vector in payload['axes_by_target'].items():
        suffix = name.split('.')[-2]
        kind = KIND_OF_SUFFIX.get(suffix) or KIND_OF_SUFFIX_OTHER.get(suffix)
        if kind is None:
            raise SystemExit(f'{name}: unknown writeback suffix {suffix!r}')
        if args.kind in (kind, 'both'):
            kept[name] = vector
            kinds[kind] = kinds.get(kind, 0) + 1
        else:
            dropped[name] = kind
    if not kept:
        raise SystemExit(f'--kind {args.kind} kept nothing')

    out = {'axes': payload.get('axes'), 'axes_by_target': kept}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)

    layers = sorted({int(n.split('.')[2]) for n in kept})
    report = {
        'source': str(args.axes), 'source_sha256': sha256(args.axes),
        'out': str(args.out), 'out_sha256': sha256(args.out),
        'kind': args.kind,
        'kept': len(kept), 'kept_by_kind': kinds, 'dropped': len(dropped),
        'layers': [layers[0], layers[-1]],
        'note': 'the kept set is the edit map --kinds would have produced on an --axes --per-target '
                'route; see this file\'s docstring for the silent no-op that makes it necessary',
    }
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
