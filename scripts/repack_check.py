#!/usr/bin/env python
"""One command that re-derives every number in docs/REPACK.md.

    python scripts/repack_check.py            # synthetic fixture + loop-fixture GGUF
    python scripts/repack_check.py --quick    # synthetic fixture only

What it prints, and why each line is a distinct claim:

  1. per-scheme round-trip — quantize, dequantize in numpy from the *written* bytes,
     and the per-tensor max/mean absolute error against the float source;
  2. bound check — measured error vs the format's provable bound, per tensor;
  3. independent decode — the same bytes decoded by the codecs `fp4-edit`/`fp8-edit`
     already ship (`jdewitt.fp4`), compared with the manifest's declared numbers;
  4. reload check — every written shard reopened through `safetensors.safe_open`,
     tensor set / dtype / shape compared against the plan;
  5. gate check — a crossed ceiling refuses and leaves no output directory.

No torch, no device, no network, no model load. The loop-fixture half additionally
runs `export-hf` on the repo's Q4_K_M GGUF to produce the float safetensors it repacks,
so the measured numbers cover a real (if tiny) quantized artifact as well as synthetic
tensors.

Exit code is 0 only if every check holds; any disagreement is a non-zero exit with the
failing tensor named.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt.errors import RepackRefused                          # noqa: E402
from jdewitt.fp4 import (decode_e4m3, dequantize_mxfp4,  # noqa: E402
                         dequantize_nvfp4)
from jdewitt.repack import (export_mlx, export_vllm, read_safetensors,  # noqa: E402
                            source_tensors)

LOOP_GGUF = (ROOT / 'verification/space/fixtures/loop/repos/'
             'jdewitt__loop-fixture/model-Q4_K_M.gguf')


# ------------------------------------------------------------------- the fixture
def synthetic(directory):
    """Two layers of 64-wide f32 weights with outliers and exact zeros."""
    rng = np.random.default_rng(11)
    from safetensors import TensorSpec, serialize_file

    def matrix(rows, cols, scale=0.5):
        values = rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)
        flat = values.reshape(-1)
        picks = rng.choice(flat.size, size=3, replace=False)
        flat[picks] = rng.choice([-1.0, 1.0], size=3) * rng.uniform(3.0, 9.0, 3)
        flat[rng.choice(flat.size, size=4, replace=False)] = 0.0
        return values

    tensors = {'model.embed_tokens.weight': matrix(17, 64, 0.35)}
    for layer in range(2):
        prefix = f'model.layers.{layer}'
        for name, rows, cols, scale in [
                ('self_attn.q_proj', 64, 64, 0.5), ('self_attn.k_proj', 64, 64, 0.4),
                ('self_attn.v_proj', 64, 64, 0.4), ('self_attn.o_proj', 64, 64, 0.3),
                ('mlp.gate_proj', 128, 64, 0.5), ('mlp.up_proj', 128, 64, 0.5),
                ('mlp.down_proj', 64, 128, 0.4)]:
            tensors[f'{prefix}.{name}.weight'] = matrix(rows, cols, scale)
        tensors[f'{prefix}.input_layernorm.weight'] = rng.normal(1.0, 0.05, 64).astype(np.float32)
    tensors['model.norm.weight'] = rng.normal(1.0, 0.05, 64).astype(np.float32)
    tensors['lm_head.weight'] = matrix(17, 64, 0.35)
    tensors['model.layers.0.self_attn.q_proj.bias'] = rng.normal(0.0, 0.01, 64).astype(np.float32)

    directory.mkdir(parents=True, exist_ok=True)
    specs = {}
    for name, array in tensors.items():
        buffer = np.ascontiguousarray(array)
        specs[name] = TensorSpec(dtype='float32', shape=buffer.shape,
                                 data_ptr=buffer.ctypes.data, data_len=buffer.nbytes)
    serialize_file(specs, str(directory / 'model.safetensors'), metadata={'format': 'pt'})
    (directory / 'config.json').write_text(json.dumps({
        'model_type': 'synthetic-fixture', 'architectures': ['SyntheticForCausalLM'],
        'hidden_size': 64, 'num_hidden_layers': 2}))
    return directory


# ------------------------------------------------------------------ the checks
def payload(parsed, name):
    info = parsed['header'][name]
    start, end = info['data_offsets']
    return parsed['data'][parsed['base'] + start:parsed['base'] + end], info['dtype'], tuple(info['shape'])


def mlx_decode(packed, scales, biases, bits, group_size, shape):
    """Independent MLX affine unpack: uint32 words, low bits first, per group."""
    pack = 32 // bits
    words = np.frombuffer(packed, np.uint32).reshape(shape[0], shape[1] // pack)
    per_group = group_size // pack
    words = words.reshape(shape[0], -1, per_group)
    mask = np.uint32((1 << bits) - 1)
    codes = np.stack([(words >> np.uint32(shift * bits)) & mask for shift in range(pack)],
                     axis=-1).reshape(shape[0], -1).astype(np.float32)
    scale = np.repeat(np.frombuffer(scales, np.float32).reshape(-1, shape[1] // group_size),
                      group_size, axis=1)
    bias = np.repeat(np.frombuffer(biases, np.float32).reshape(-1, shape[1] // group_size),
                     group_size, axis=1)
    return scale * codes + bias


def independent(directory, module, scheme, shape):
    """Decode one written tensor with the repo's pre-existing codecs (not the writer's).

    FP8 comes in two scale layouts, and the decoder has to honour which one is on
    disk: a (1,)-shaped `weight_scale` is one value for the whole tensor, a
    (rows,)-shaped one is per output channel and must be broadcast row-wise. Reading
    the per-channel file with the per-tensor rule is exactly the bug this misread
    would hide, so the shape decides.
    """
    parsed = read_safetensors(directory / 'model.safetensors')
    if scheme == 'fp8':
        codes, _d, _s = payload(parsed, module + '.weight')
        scale, _sd, sshape = payload(parsed, module + '.weight_scale')
        values = decode_e4m3(np.frombuffer(codes, np.uint8))
        scale = np.frombuffer(scale, np.float32)
        if scale.size == 1:
            return values * scale[0]
        return values.reshape(shape) * scale.reshape(sshape)
    packed, _d, _s = payload(parsed, module + '.weight_packed')
    scale, _sd, _ss = payload(parsed, module + '.weight_scale')
    if scheme == 'nvfp4':
        glob, _gd, _gs = payload(parsed, module + '.weight_global_scale')
        return dequantize_nvfp4(np.frombuffer(packed, np.uint8), np.frombuffer(scale, np.uint8),
                                1.0 / np.frombuffer(glob, np.float32)[0], shape=shape)
    return dequantize_mxfp4(np.frombuffer(packed, np.uint8), np.frombuffer(scale, np.uint8),
                            shape=shape)


def run(source, label, problems, quick):
    originals = {name: values for name, _l, _s, values in source_tensors(source)}
    print(f'\n=== {label} ({len(originals)} source tensors)')
    print(f'{"scheme":10s} {"bits":>4s} {"quant":>5s} {"pass":>4s} {"max_abs":>12s} '
          f'{"max_rel":>9s} {"worst bound slack":>17s} {"indep delta":>12s}')
    for target, function, kwargs in [
            ('fp8 tensor', export_vllm, dict(dtype='fp8', scale_mode='tensor')),
            ('fp8 channel', export_vllm, dict(dtype='fp8', scale_mode='channel')),
            ('nvfp4', export_vllm, dict(dtype='fp4', scheme='nvfp4')),
            ('mxfp4', export_vllm, dict(dtype='fp4', scheme='mxfp4')),
            ('mlx 4/64', export_mlx, dict(bits=4, group_size=64)),
            ('mlx 8/32', export_mlx, dict(bits=8, group_size=32))]:
        out = source.parent / f'{source.name}-{target.replace(" ", "_")}'
        if out.exists():
            import shutil
            shutil.rmtree(out)
        manifest = function(source, out, **kwargs)
        verification = manifest['verification']
        scheme = manifest['output'].get('scheme', 'mlx')
        bits = manifest['output'].get('bits', 8 if scheme == 'fp8' else 4)
        worst_slack = 0.0
        worst_delta = 0.0
        for row in manifest['tensors']:
            module, shape = row['tensor'], tuple(row['shape'])
            measured = row['max_abs_error']
            if measured > row['bound'] + 1e-6 * max(1.0, row['bound']):
                problems.append(f'{label}/{target}: {module} measured {measured} > bound {row["bound"]}')
            worst_slack = max(worst_slack, row['bound'] - measured)
            if manifest['target'] == 'mlx':
                parsed = read_safetensors(out / 'model.safetensors')
                packed, _pd, _ps = payload(parsed, module + '.weight')
                scales, _sd, sshape = payload(parsed, module + '.scales')
                biases, _bd, _bs = payload(parsed, module + '.biases')
                decoded = mlx_decode(packed, scales, biases, bits,
                                     manifest['output']['group_size'], shape)
            else:
                decoded = independent(out, module, scheme, shape)
            delta = abs(float(np.max(np.abs(decoded.reshape(shape) - originals[module + '.weight'])))
                        - measured)
            # float64 on the writer's side and float32 on the decoder's cannot agree
            # to the last bit; a real disagreement (a swapped nibble, a wrong scale)
            # is orders of magnitude larger than one float32 ulp of the value.
            tolerance = 32.0 * float(np.spacing(np.float32(max(measured, 1e-6))))
            if delta > tolerance:
                problems.append(f'{label}/{target}: {module} independent decode differs by {delta:.3g}')
            worst_delta = max(worst_delta, delta)
        if verification['readback_problems']:
            problems.append(f'{label}/{target}: read-back problems {verification["readback_problems"]}')
        if not verification['bounds_held']:
            problems.append(f'{label}/{target}: bounds_held is false')
        print(f'{target:10s} {bits:>4d} {verification["tensors_quantized"]:>5d} '
              f'{verification["tensors_passthrough"]:>4d} '
              f'{verification["max_abs_error"]:>12.6g} {verification["max_rel_error"]:>9.5f} '
              f'{worst_slack:>17.6g} {worst_delta:>12.3g}')

    # the gate: a ceiling below the real error must refuse and leave nothing behind
    gate = source.parent / f'{source.name}-gate'
    if gate.exists():
        import shutil
        shutil.rmtree(gate)
    try:
        export_vllm(source, gate, dtype='fp4', max_abs_error=1e-9)
        problems.append(f'{label}: a crossed ceiling did NOT refuse')
    except RepackRefused as error:
        if error.code != 'ERROR_BOUND_EXCEEDED':
            problems.append(f'{label}: crossed ceiling refused with {error.code}')
        if gate.exists():
            problems.append(f'{label}: a refusal left {gate} behind')
        print(f'gate       : crossed ceiling -> {error.code}, out/ absent={not gate.exists()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--quick', action='store_true', help='synthetic fixture only')
    parser.add_argument('--workdir', type=Path, default=None,
                        help='where to build the fixtures (default: a fresh temp dir)')
    arguments = parser.parse_args()
    if arguments.workdir is None:
        import tempfile
        workdir = Path(tempfile.mkdtemp(prefix='repack-check-'))
    else:
        workdir = arguments.workdir
        workdir.mkdir(parents=True, exist_ok=True)
    problems = []
    fixture = synthetic(workdir / 'synthetic')
    run(fixture, 'synthetic f32', problems, arguments.quick)

    if not arguments.quick:
        if not LOOP_GGUF.is_file():
            print(f'\nloop fixture absent ({LOOP_GGUF}); skipping the artifact half')
        else:
            from jdewitt.export_hf import export_hf
            exported = workdir / 'loop-f32'
            if exported.exists():
                import shutil
                shutil.rmtree(exported)
            export_hf(LOOP_GGUF, exported, dtype='f32')
            tensors = json.loads((exported / 'export.json').read_text())
            print(f'\n=== loop fixture export-hf: {tensors["hf"]["tensors"]} tensors, '
                  f'{tensors["source"]["codecs"]}')
            run(exported, 'loop-fixture Q4_K_M -> f32', problems, arguments.quick)

    print()
    if problems:
        for line in problems:
            print('PROBLEM ' + line)
        raise SystemExit(f'{len(problems)} problem(s)')
    print(f'all checks held; fixtures under {workdir}')


if __name__ == '__main__':
    main()
