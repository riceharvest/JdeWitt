# SPDX-License-Identifier: AGPL-3.0-or-later
"""GGUF -> HF safetensors on CPU: decode one artifact, declare every limit.

`export.py` streams a *resident* edit through an original safetensors checkpoint;
this module is the other direction and the other input class: the quantized GGUF
this tool actually edits becomes a directory a transformers runtime can open. One
tensor at a time, no model load, no device, no torch — the writer is numpy and
`safetensors`, so it runs anywhere gguf-py does.

What is written, and the rule behind each:

* tensors -> ``model.safetensors`` (or sharded + index), decoded by the artifact's
  own codec to ONE declared dtype (``f32``, ``bf16``, ``f16``). A type this build
  cannot decode raises ``ExportRefused('UNSUPPORTED_TENSOR_TYPE')``; nothing is
  skipped or zero-filled.
* names -> HF module paths through one explicit suffix table. The table is keyed on
  suffixes (``attn_output``, ``ffn_down``, ...), never on "looks like a Llama": an
  unmapped suffix is ``UNMAPPED_TENSOR``, and two GGUF tensors claiming one HF name
  is ``FUSED_TENSOR`` (the split this exporter does not do).
* ``config.json`` -> hyperparameters read from the artifact's own ``<arch>.*`` KV
  block, with ``hidden_size`` / ``intermediate_size`` / ``vocab_size`` derived from
  tensor shapes when the KV is silent. When ``general.architecture`` is a
  transformers model_type, the keys that model type cannot load without are
  refused-if-absent (``INCOMPLETE_CONFIG``), and the tensors it cannot load without
  are ``INCOMPLETE_CHECKPOINT``; when it is not a transformers architecture the
  config is written with ``architectures: []`` and the report says ``AutoConfig``
  will refuse it.
* tokenizer -> byte-level BPE rebuilt from ``tokens`` + ``merges`` + the chat
  template, or copied from ``--tokenizer-from`` (vocabulary size checked). A
  SentencePiece artifact is reported not-reconstructible, never faked.

Every shard is verified as it is written: reopened with ``safetensors.safe_open``,
tensor set / dtype / shape compared, and the stored values decoded from the shard's
own bytes and compared against the float32 decode. The reported ``max_abs_error`` is
measured, so a ``bf16`` export reports its own round-trip instead of claiming
exactness.

``bfloat16`` is stored as the raw 16-bit pattern. numpy has no bf16 dtype and this
build's ``safetensors`` refuses ``get_tensor`` for ``BF16``, so a bf16 shard is
written through ``TensorSpec(dtype='bfloat16')`` and read back by decoding the
stored bytes with the repo's own ``quants.dequantize_bf16``. No ``ml_dtypes``
dependency is needed or used.

No behaviour claim follows. The report's ``limits`` names what this CPU read-back
cannot prove: that a runtime serves the directory, that the chat template renders as
the source tokenizer did, and that a quantized artifact's decode is the
pre-quantization model. A synthetic GGUF (a fixture architecture with a handful of
tensors) exports its tensors faithfully and is still not a loadable HF model; the
report says so instead of implying otherwise.
"""
import json
import os
import re
import shlex
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .answers import atomic_json
from .errors import ExportRefused
from .ggufio import decode_values
from .nextsteps import cli_line, with_comment
from .quants import CODECS, dequantize_bf16, quantize_bf16
from .raw_dtypes import RAW_CODECS
from .release import sha256_file
from .storage import atomic_destination

# ExportRefused is jdewitt/errors.py's class (M5 moved it there): one object, so
# `errors.error_code` maps the refusal to its stable code and the CLI envelope
# carries OUT_EXISTS / UNMAPPED_TENSOR / ... instead of INPUT_ERROR. Its docstring
# in errors.py lists every code this module raises.

# Declared output dtype -> (torch dtype label, safetensors header label, bytes).
DTYPES = {'f32': ('float32', 'F32', 4), 'f16': ('float16', 'F16', 2),
          'bf16': ('bfloat16', 'BF16', 2)}

# Declared output dtype -> the dtype name safetensors.serialize_file accepts. These
# are not the header labels above: the writer takes "float32"/"bfloat16" and records
# "F32"/"BF16" in the header itself.
SPEC_DTYPES = {'f32': 'float32', 'f16': 'float16', 'bf16': 'bfloat16'}

# llama.cpp tensor suffix -> HF module suffix. Architecture-independent on purpose:
# this is a naming table, and a name is not a layout claim.
LAYER_TENSORS = {
    'attn_norm': 'input_layernorm',
    'ffn_norm': 'post_attention_layernorm',
    'attn_q_norm': 'self_attn.q_norm',
    'attn_k_norm': 'self_attn.k_norm',
    'attn_q': 'self_attn.q_proj',
    'attn_k': 'self_attn.k_proj',
    'attn_v': 'self_attn.v_proj',
    'attn_output': 'self_attn.o_proj',
    'ssm_out': 'linear_attn.out_proj',
    'ffn_gate': 'mlp.gate_proj',
    'ffn_up': 'mlp.up_proj',
    'ffn_down': 'mlp.down_proj',
}
TOP_TENSORS = {'token_embd': 'model.embed_tokens', 'output_norm': 'model.norm',
               'output': 'lm_head'}

# Processor/preprocessor files a multimodal HF checkpoint needs to serve. A text
# checkpoint has none of these; a vision/audio one that loses them exports a
# directory vLLM refuses with "Can't load image processor" (OBLITERATUS #585).
# The exporter copies them verbatim and names every one in export.json, because a
# processor config is data the GGUF's tensor table does not carry.
PROCESSOR_FILES = ('preprocessor_config.json', 'video_preprocessor_config.json',
                   'processor_config.json')
# The one file an image/video processor cannot be built without. vLLM's
# AutoProcessor reads it to construct the image/video processor; the other two
# are copied when the source checkpoint carries them and recorded either way.
REQUIRED_PROCESSOR_FILES = ('preprocessor_config.json',)
# Architectures that are multimodal as a family: the 'vl'/'vision' marker is part
# of the architecture name, so the artifact itself declares it. Gemma-3/Gemma-4
# text and vision builds share an architecture string, so those are NOT listed:
# they are detected only by positive evidence (clip KV or vision tensors), which
# keeps a text-only export from being refused for a name.
MULTIMODAL_ARCHITECTURES = {
    'llava', 'llava_next', 'llava_next_video', 'mllama', 'paligemma', 'pixtral',
    'idefics2', 'idefics3', 'smolvlm', 'minicpmv', 'internvl', 'phi4mm',
    'aya_vision', 'moondream', 'florence2', 'qwen2vl', 'qwen2_5vl', 'qwen2.5vl',
    'qwen3vl', 'qwen3_5vl', 'gemma4vision',
}
# GGUF KV keys llama.cpp uses to declare a vision/audio/video encoder. A truthy
# value is direct evidence, not an inference from a name.
MULTIMODAL_KEYS = ('clip.has_vision_encoder', 'clip.has_audio_encoder',
                   'clip.has_video_encoder', 'has_vision_encoder', 'has_audio_encoder')
VISION_TENSOR_PREFIXES = ('v.', 'mm.', 'vision.', 'audio.', 'video.')

# HF class emitted per transformers model_type. An absent/unknown model_type means
# the config is written with architectures:[] and the report says AutoConfig will
# refuse it.
HF_CLASS = {
    'llama': 'LlamaForCausalLM',
    'qwen2': 'Qwen2ForCausalLM',
    'qwen3': 'Qwen3ForCausalLM',
    'mistral': 'MistralForCausalLM',
}

# GGUF KV suffix -> (HF config key, required for a loadable config).
CONFIG_FIELDS = {
    'block_count': ('num_hidden_layers', True),
    'embedding_length': ('hidden_size', True),
    'feed_forward_length': ('intermediate_size', True),
    'attention.head_count': ('num_attention_heads', True),
    'attention.head_count_kv': ('num_key_value_heads', False),
    'attention.layer_norm_rms_epsilon': ('rms_norm_eps', False),
    'context_length': ('max_position_embeddings', False),
    'rope.freq_base': ('rope_theta', False),
}
# Keys absent from both the KV block and the tensor shapes get these, and the
# report lists which ones were defaulted rather than read.
DEFAULTS = {'num_key_value_heads': None, 'rms_norm_eps': 1e-6,
            'max_position_embeddings': 4096, 'rope_theta': 10000.0}
INTEGER_KEYS = {'num_hidden_layers', 'hidden_size', 'intermediate_size',
                'num_attention_heads', 'num_key_value_heads', 'max_position_embeddings'}

# Tensors a transformers causal LM cannot load without. Absent -> the config would
# name a class over a checkpoint that class cannot instantiate, so the exporter
# refuses instead of writing a directory that looks loadable.
REQUIRED_TENSORS = ('token_embd.weight', 'output_norm.weight')


def _field(reader, key, default=None):
    field = reader.fields.get(key)
    return default if field is None else field.contents()


def _hf_name(name):
    """HF module path for one GGUF tensor name, or None when the table has no row."""
    stem, _, leaf = name.rpartition('.')
    if leaf not in ('weight', 'bias'):
        return None
    if stem in TOP_TENSORS:
        return TOP_TENSORS[stem] + '.' + leaf
    prefix, _, rest = stem.partition('.')
    if prefix != 'blk':
        return None
    layer, _, suffix = rest.partition('.')
    if not layer.isdigit() or suffix not in LAYER_TENSORS:
        return None
    return f'model.layers.{int(layer)}.{LAYER_TENSORS[suffix]}.{leaf}'


def _mapping(names):
    """GGUF name -> HF name, refusing anything the table cannot name one-to-one."""
    mapped, unmapped = {}, []
    for name in names:
        target = _hf_name(name)
        if target is None:
            unmapped.append(name)
        else:
            mapped[name] = target
    if unmapped:
        raise ExportRefused(
            'UNMAPPED_TENSOR',
            f'no HF module path for {len(unmapped)} tensor(s): '
            + ', '.join(sorted(unmapped)[:6]) + (', ...' if len(unmapped) > 6 else '')
            + '; inventing one would load the weights into the wrong module, so nothing was written')
    claims = {}
    for name, target in mapped.items():
        claims.setdefault(target, []).append(name)
    fused = {target: sources for target, sources in claims.items() if len(sources) > 1}
    if fused:
        target, sources = sorted(fused.items())[0]
        raise ExportRefused(
            'FUSED_TENSOR',
            f'{" and ".join(sorted(sources))} both map to {target}: two artifact tensors '
            'claiming one HF name need the split this exporter does not do')
    return mapped


def _logical_shape(tensor):
    """GGUF dims are ggml ne order; the logical (torch/HF) shape is the reverse."""
    return tuple(int(dim) for dim in np.asarray(tensor.shape).ravel())[::-1]


def _geometry(tensors):
    """(hidden, intermediate, vocab) from tensor shapes; None where unknown."""
    shapes = {name: _logical_shape(tensor) for name, tensor in tensors.items()}
    hidden = intermediate = vocab = None
    embedding = shapes.get('token_embd.weight')
    if embedding is not None and len(embedding) == 2:
        vocab, hidden = embedding
    for name, shape in shapes.items():
        if len(shape) != 2 or name in ('token_embd.weight', 'output.weight'):
            continue
        if name.endswith('ffn_down.weight') and intermediate is None:
            intermediate = shape[1]
    return {'hidden_size': hidden, 'intermediate_size': intermediate, 'vocab_size': vocab}


def _config(reader, architecture, geometry, dtype, tied):
    """config.json from the artifact's own KV block, with every gap declared."""
    model_type = architecture
    known = model_type in HF_CLASS
    values, missing, defaulted = {}, [], []
    for source, (key, needed) in CONFIG_FIELDS.items():
        value = _field(reader, f'{architecture}.{source}')
        if value is None and geometry.get(key) is not None:
            value = geometry[key]
        if value is None and key in DEFAULTS:
            value = DEFAULTS[key]
            defaulted.append(key)
        elif value is None and needed:
            missing.append(f'{architecture}.{source}')
            continue
        if value is None:
            continue
        values[key] = int(value) if key in INTEGER_KEYS else float(value)
    if missing and known:
        raise ExportRefused(
            'INCOMPLETE_CONFIG',
            f'a {model_type} config.json cannot be declared: the artifact carries no '
            f'{", ".join(missing)}')
    if values.get('num_key_value_heads') is None and 'num_attention_heads' in values:
        values['num_key_value_heads'] = values['num_attention_heads']
        defaulted.append('num_key_value_heads')
    if values.get('hidden_size') and values.get('num_attention_heads'):
        values['head_dim'] = values['hidden_size'] // values['num_attention_heads']
    if geometry.get('vocab_size') is not None:
        values['vocab_size'] = geometry['vocab_size']
    config = {'architectures': [HF_CLASS[model_type]] if known else [],
              'model_type': model_type,
              'torch_dtype': DTYPES[dtype][0],
              'tie_word_embeddings': bool(tied), **values}
    note = None
    if not known:
        note = (f'model_type {model_type!r} is not a transformers architecture, so '
                'AutoConfig.from_pretrained will refuse this directory; it is written so the '
                'weights and the geometry they were read from travel together')
    return config, {'state': 'declared' if known else 'partial',
                    'source': f'{architecture}.*', 'missing': missing,
                    'defaulted': sorted(set(defaulted)), 'note': note}


def _tokenizer(reader, out, tokenizer_from, vocab_size):
    """Write tokenizer files; the status says exactly what was and was not done."""
    if tokenizer_from is not None:
        source = Path(tokenizer_from)
        if not source.is_dir():
            raise ExportRefused('TOKENIZER_SOURCE_MISSING', f'{source} is not a directory')
        files = sorted(path for path in source.iterdir()
                       if path.is_file() and path.name.startswith(
                           ('tokenizer', 'vocab', 'merges', 'special_tokens')))
        if not files:
            raise ExportRefused(
                'TOKENIZER_SOURCE_MISSING',
                f'{source} carries no tokenizer file (looked for tokenizer*, vocab*, '
                'merges*, special_tokens*)')
        declared = None
        fast = source / 'tokenizer.json'
        if fast.is_file():
            document = json.loads(fast.read_text())
            model = document.get('model', {})
            vocab = model.get('vocab', model)
            declared = len(vocab) if isinstance(vocab, dict) else None
        elif (source / 'vocab.json').is_file():
            declared = len(json.loads((source / 'vocab.json').read_text()))
        if declared is not None and vocab_size is not None and declared != vocab_size:
            raise ExportRefused(
                'TOKENIZER_MISMATCH',
                f'{source} tokenizer declares {declared} entries but the artifact declares '
                f'{vocab_size} embeddings; a tokenizer from another model would mislabel every id')
        for path in files:
            shutil.copy2(path, out / path.name)
        return {'status': 'copied', 'source': str(source.resolve()),
                'files': [path.name for path in files], 'vocab_entries_checked': declared}

    model = str(_field(reader, 'tokenizer.ggml.model', '') or '')
    tokens = _field(reader, 'tokenizer.ggml.tokens')
    merges = _field(reader, 'tokenizer.ggml.merges')
    if model != 'gpt2' or tokens is None or merges is None:
        return {'status': 'not-written', 'code': 'TOKENIZER_NOT_RECONSTRUCTIBLE',
                'reason': (f'tokenizer.ggml.model={model or "absent"}: a SentencePiece/Unigram '
                           'tokenizer needs its own proto binary, which GGUF metadata does not '
                           'carry. Pass --tokenizer-from <the source HF directory>.')
                          if model != 'gpt2' else
                          'tokenizer.ggml.model is gpt2 but tokens/merges are absent, so the '
                          'vocabulary cannot be rebuilt',
                'vocab_entries': vocab_size}
    tokens = [str(token) for token in tokens]
    merges = [str(merge) for merge in merges]
    if vocab_size is not None and len(tokens) != vocab_size:
        raise ExportRefused(
            'TOKENIZER_MISMATCH',
            f'tokenizer.ggml.tokens has {len(tokens)} entries but the artifact declares '
            f'{vocab_size} embeddings')
    (out / 'vocab.json').write_text(json.dumps(
        {token: index for index, token in enumerate(tokens)}, ensure_ascii=False))
    (out / 'merges.txt').write_text('#version: 0.2\n' + '\n'.join(merges) + '\n')
    special = {}
    for key, name in (('tokenizer.ggml.bos_token_id', 'bos_token'),
                      ('tokenizer.ggml.eos_token_id', 'eos_token'),
                      ('tokenizer.ggml.padding_token_id', 'pad_token'),
                      ('tokenizer.ggml.unk_token_id', 'unk_token')):
        identifier = _field(reader, key)
        if identifier is not None and 0 <= int(identifier) < len(tokens):
            special[name] = tokens[int(identifier)]
    template = _field(reader, 'tokenizer.chat_template')
    config = {'tokenizer_class': 'GPT2Tokenizer', 'vocab_size': len(tokens),
              'add_bos_token': bool(_field(reader, 'tokenizer.ggml.add_bos_token', False)),
              'add_eos_token': bool(_field(reader, 'tokenizer.ggml.add_eos_token', False)),
              'clean_up_tokenization_spaces': False, **special}
    if template:
        config['chat_template'] = str(template)
    (out / 'tokenizer_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2))
    (out / 'special_tokens_map.json').write_text(json.dumps(special, ensure_ascii=False, indent=2))
    return {'status': 'written', 'codec': 'gpt2-byte-level-bpe', 'vocab_entries': len(tokens),
            'merges': len(merges), 'chat_template': bool(template),
            'special_tokens': sorted(special)}


def _multimodal_evidence(reader, architecture, tensor_names):
    """Why this artifact is multimodal, as a list of named facts (empty = text-only).

    Detection is by positive evidence, never by "the name looks multimodal":
    a architecture in the inherently-multimodal family set, a truthy clip/has_*
    KV that declares an encoder, or vision/audio-prefixed tensors the text stack
    cannot use. A text-only Gemma or Qwen build is therefore not refused for its
    family name.
    """
    evidence = []
    for key in MULTIMODAL_KEYS:
        value = _field(reader, key)
        if value:
            evidence.append(f'{key}={value}')
    lowered = architecture.lower()
    if lowered in MULTIMODAL_ARCHITECTURES:
        evidence.append(f'general.architecture={architecture}')
    elif re.search(r'(^|[._-])(vl|vision|multimodal|omni|audio)([._-]|$)', lowered):
        evidence.append(f'general.architecture={architecture}')
    vision = [name for name in tensor_names if name.startswith(VISION_TENSOR_PREFIXES)]
    if vision:
        evidence.append(f'{len(vision)} vision/audio tensor(s), e.g. {vision[0]}')
    return evidence


def _processor_plan(evidence, processor_from, tokenizer_from):
    """Decide which processor files this export must carry before anything is written.

    Returns ``None`` for a text-only source with no ``--processor-from`` (the
    report then has no processor block, so a text export's JSON is unchanged), or
    a plan ``{multimodal, evidence, source, copy, present, missing, required}``.
    Refusals happen here, before the staging directory exists.
    """
    multimodal = bool(evidence)
    source = None
    if processor_from is not None:
        source = Path(processor_from)
        if not source.is_dir():
            raise ExportRefused(
                'PROCESSOR_SOURCE_MISSING',
                f'--processor-from {source} is not a directory; point it at the HF checkpoint '
                f'directory that shipped this artifact\'s processor files')
    elif multimodal and tokenizer_from is not None and Path(tokenizer_from).is_dir():
        # The common case: the same source checkpoint that supplied the tokenizer
        # also supplied the processor. Only used when it actually carries one.
        candidate = Path(tokenizer_from)
        if any((candidate / name).is_file() for name in PROCESSOR_FILES):
            source = candidate
    if not multimodal and source is None:
        return None

    present = []
    if source is not None:
        present = [name for name in PROCESSOR_FILES if (source / name).is_file()]
        if not present and processor_from is not None:
            raise ExportRefused(
                'PROCESSOR_SOURCE_MISSING',
                f'--processor-from {source} carries none of {", ".join(PROCESSOR_FILES)}; '
                f'copying nothing from an explicitly named source would look like a processor-'
                f'aware export while shipping none')
    missing = [name for name in REQUIRED_PROCESSOR_FILES if name not in present]
    if multimodal and missing:
        where = (f'{source} carries {", ".join(present) or "no processor file"}'
                 if source is not None else 'no --processor-from (or --tokenizer-from) '
                                           'directory carrying processor files was supplied')
        raise ExportRefused(
            'PROCESSOR_FILES_MISSING',
            f'this artifact is multimodal ({"; ".join(evidence)}) but the export is missing '
            f'{", ".join(missing)}: {where}. A checkpoint exported without its image processor '
            f'is unservable (vLLM: "Can\'t load image processor"), so nothing was written; pass '
            f'--processor-from <the source HF checkpoint directory>')
    for name in present:
        assert source is not None
        path = source / name
        try:
            document = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, UnicodeDecodeError) as error:
            raise ExportRefused(
                'PROCESSOR_FILES_INVALID',
                f'{path} is not readable JSON ({type(error).__name__}: {error}); a truncated or '
                f'hand-edited processor config would not load in a runtime, so nothing was written')
        if not isinstance(document, dict):
            raise ExportRefused(
                'PROCESSOR_FILES_INVALID',
                f'{path} is a JSON {type(document).__name__}, not an object; a processor config '
                f'must be a mapping')
    return {'multimodal': multimodal, 'evidence': list(evidence),
            'source': str(source.resolve()) if source is not None else None,
            'copy': present, 'present': present,
            'missing': [name for name in PROCESSOR_FILES if name not in present],
            'required': list(REQUIRED_PROCESSOR_FILES),
            'explicit': processor_from is not None}


def _decode(tensor):
    """float32 decode of one GGUF tensor; an unreadable type is a typed refusal.

    ``tensor.data`` is a typed numpy view (float32 for F32, uint8 for packed
    quants); the codec needs the raw BYTES, so the array is viewed, never cast —
    ``astype(uint8)`` would truncate every float to 0.
    """
    qtype = tensor.tensor_type.name
    raw = np.ascontiguousarray(np.asarray(tensor.data)).view(np.uint8).reshape(-1)
    count = int(np.prod(_logical_shape(tensor)))
    try:
        values = decode_values(raw, qtype, count)
    except (NotImplementedError, KeyError, TypeError, ValueError) as error:
        raise ExportRefused(
            'UNSUPPORTED_TENSOR_TYPE',
            f'{tensor.name} carries {qtype}, which this build cannot decode '
            f'({type(error).__name__}: {error}); nothing was written') from error
    values = np.asarray(values, dtype=np.float32).reshape(_logical_shape(tensor))
    return qtype, np.ascontiguousarray(values)


def _encode(values, dtype, name):
    """float32 decode -> (array whose bytes ARE the storage dtype, spec dtype name).

    ``f32``/``f16`` are a plain numpy cast. ``bf16`` is the repo's round-to-nearest-
    even bit pattern held in a uint16 array. The overflow guard runs on the stored
    value, not the input: an f16 storage of a finite 1e30 becomes inf and is refused.
    """
    if dtype == 'bf16':
        bits = np.frombuffer(quantize_bf16(values), dtype=np.uint16).reshape(values.shape)
        stored = np.ascontiguousarray(bits).copy()
        check = dequantize_bf16(np.ascontiguousarray(stored).reshape(-1).view(np.uint8),
                                stored.size).reshape(stored.shape)
    else:
        with np.errstate(over='ignore', invalid='ignore'):
            stored = np.ascontiguousarray(values.astype(DTYPES[dtype][0]))
        check = stored.astype(np.float32)
    if dtype != 'f32' and not np.isfinite(check).all():
        raise ExportRefused(
            'DTYPE_NOT_REPRESENTABLE',
            f'{name}: the decode overflows {dtype}; refusing to store inf/nan for finite '
            'weights')
    return stored, SPEC_DTYPES[dtype]


def _write_shard(path, arrays, spec_dtypes, metadata):
    """Serialize one shard from raw buffers, keeping every buffer alive to the call."""
    # Lazy: the slim core install (numpy+gguf) must be able to import this
    # module for LAYER_TENSORS; only the writers need safetensors.
    from safetensors import TensorSpec, serialize_file
    held, specs = [], {}
    for name, array in arrays.items():
        buffer = np.ascontiguousarray(array)
        held.append(buffer)
        specs[name] = TensorSpec(dtype=spec_dtypes[name], shape=buffer.shape,
                                 data_ptr=buffer.ctypes.data, data_len=buffer.nbytes)
    serialize_file(specs, str(path), metadata=metadata)


def _read_shard(path):
    """(key -> (dtype, shape), key -> float32 values) read back from the stored bytes.

    ``safetensors.safe_open`` is opened first — that is the claim being proved — and
    its reported dtype/shape are the authority the caller compares against. The
    VALUES come from ``deserialize`` after the file closes, because ``get_tensor``
    raises for ``BF16`` (numpy has no bfloat16); each dtype is decoded from the bytes
    actually on disk.
    """
    from safetensors import deserialize, safe_open
    info = {}
    with safe_open(str(path), framework='numpy') as handle:
        for key in handle.keys():
            piece = handle.get_slice(key)
            info[key] = (piece.get_dtype(), tuple(piece.get_shape()))
    values = {}
    for name, payload in deserialize(path.read_bytes()):
        declared = payload['dtype']
        shape = tuple(int(dim) for dim in payload['shape'])
        info.setdefault(name, (declared, shape))
        count = int(np.prod(shape)) if shape else 1
        if declared == 'BF16':
            flat = dequantize_bf16(payload['data'], count)
        elif declared == 'F16':
            flat = np.frombuffer(payload['data'], dtype=np.float16).astype(np.float32)
        elif declared == 'F32':
            flat = np.frombuffer(payload['data'], dtype=np.float32)
        else:
            continue
        values[name] = np.asarray(flat, dtype=np.float32).reshape(shape)
    return info, values


def _decodable_types():
    """Every quant type this build can decode: our codecs plus gguf-py's fallback.

    ``CODECS`` are the byte-exact ports, ``RAW_CODECS`` the blockless integer/F64
    types, and ``gguf.quants._type_traits`` is the reference dequantizer
    ``decode_values`` falls back to. A type in none of them raises at decode time;
    naming the set up front lets the exporter refuse before it creates the output
    directory instead of halfway through.
    """
    from gguf import GGMLQuantizationType
    from gguf.quants import _type_traits
    known = set(CODECS) | set(RAW_CODECS)
    known |= {qtype.name for qtype, trait in _type_traits.items() if trait is not None}
    known |= {'F32', 'F16'}  # gguf-py decodes these directly, without a trait
    # Keep only names that are real GGML types; CODECS also carries Q2_0 for a
    # newer gguf than the installed enum, which cannot appear in a file this py
    # build parses anyway.
    return known & {qtype.name for qtype in GGMLQuantizationType}


def _check_types(tensors):
    """Refuse an artifact this build cannot decode, before any write.

    A name check is not enough: a type can be named by ``CODECS`` and still be
    undecodable for the bytes actually in the file. Measured case — `Q8_1`: gguf-py's
    size table says 40 bytes/block, ``CODECS`` says 36, so a 40-byte payload passes a
    name check and then raises at decode time, after ``out`` exists. So each distinct
    type is preflighted by decoding the smallest tensor that carries it. If the codec
    cannot read that layout, the refusal happens here, before ``mkdir``.
    """
    decodable = _decodable_types()
    bad = sorted({tensor.tensor_type.name for tensor in tensors.values()
                  if tensor.tensor_type.name not in decodable})
    if bad:
        raise ExportRefused(
            'UNSUPPORTED_TENSOR_TYPE',
            f'{", ".join(bad)} has no dequantizer in this build (not in CODECS, '
            'RAW_CODECS or gguf-py); nothing was written. Convert the artifact to a '
            'decodable type first')
    smallest = {}
    for tensor in tensors.values():
        qtype = tensor.tensor_type.name
        if qtype not in smallest or tensor.data.nbytes < smallest[qtype].data.nbytes:
            smallest[qtype] = tensor
    for qtype, tensor in sorted(smallest.items()):
        _, values = _decode(tensor)  # raises ExportRefused for a bad layout
        expected = int(np.prod(_logical_shape(tensor)))
        if values.size != expected:
            raise ExportRefused(
                'UNSUPPORTED_TENSOR_TYPE',
                f'{tensor.name} carries {qtype}: decoding {tensor.data.nbytes} bytes gave '
                f'{values.size} values where the declared shape needs {expected}; this build '
                'cannot decode that byte layout and nothing was written')


def _have_loadable_set(tensors):
    """(missing required tensors) for a transformers causal LM to instantiate."""
    return [name for name in REQUIRED_TENSORS if name not in tensors]


def _staging_path(out):
    """A sibling staging directory name for ``out`` (created by the caller).

    A *sibling*, not a temp dir: the publish step is one ``os.replace`` on the same
    filesystem, so it cannot half-succeed. It is created in the nearest existing
    ancestor of ``out`` so a refusal never creates a parent directory either.
    """
    parent = out.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    return parent / f'.{out.name}.{uuid.uuid4().hex}.staging'


@contextmanager
def _staged_directory(out):
    """Build the export in a staging tree; publish it onto ``out`` only on success.

    The rule this enforces is total, not per-raise-site: **no refusal leaves an
    ``out`` directory behind**. Creating ``out`` first and refusing afterwards
    (the tokenizer checks, a dtype overflow found while encoding a later tensor, a
    shard that reads back wrong) left an empty or half-written directory, and
    because ``OUT_EXISTS`` is checked first on the next call the *corrected retry*
    was refused with ``OUT_EXISTS`` — the operator had to ``rm -rf`` a directory
    this tool created and had no message telling them to. Staging makes every
    ``ExportRefused`` and every unexpected exception leave the filesystem exactly
    as it was, while a successful export still appears in one atomic rename.

    Cost of the total rule, stated because it is a real behaviour change: a shard
    that reads back wrong used to leave the offending shard on disk as evidence.
    It no longer does — the refusal message carries the disagreement instead
    (``SHARD_VERIFY_FAILED`` names the tensors and the measured deltas) — because
    a directory that blocks the retry is the worse failure of the two.
    """
    staging = _staging_path(Path(out))
    try:
        staging.mkdir()
    except OSError as error:
        raise ExportRefused(
            'INPUT_ERROR', f'{staging} cannot be created for the export staging tree '
            f'({type(error).__name__}: {error}); nothing was written') from error
    try:
        yield staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    published = Path(out)
    try:
        published.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, published)
    except OSError as error:
        shutil.rmtree(staging, ignore_errors=True)
        raise ExportRefused(
            'OUT_EXISTS', f'{published} could not be published ({type(error).__name__}: '
            f'{error}); the staged export was removed, so the retry starts clean') from error


def export_hf(gguf, out, dtype='f32', tokenizer_from=None, max_shard_bytes=1_000_000_000,
              processor_from=None):
    """Decode one GGUF into an HF directory; ``out`` appears only on a success.

    Every refusal raised below the staging context manager leaves the filesystem as
    it was — ``out`` is published by one ``os.replace`` at the very end — so a
    corrected retry after any refusal starts from a clean path. See
    :func:`_staged_directory` for why that rule is total rather than per-raise-site.
    """
    gguf, out = Path(gguf), Path(out)
    if dtype not in DTYPES:
        raise ExportRefused('INPUT_ERROR',
                            f'--dtype {dtype!r} is not one of {", ".join(sorted(DTYPES))}')
    if max_shard_bytes <= 0:
        raise ExportRefused('INPUT_ERROR', '--max-shard-bytes must be positive')
    if not gguf.is_file():
        raise FileNotFoundError(gguf)
    if out.exists():
        raise ExportRefused('OUT_EXISTS', f'{out} already exists; exports are never overwritten')

    from gguf import GGUFReader
    try:
        reader = GGUFReader(str(gguf))
    except (ValueError, KeyError, IndexError) as error:
        raise ExportRefused(
            'INPUT_ERROR',
            f'{gguf.name} is not a GGUF this build can parse ({type(error).__name__}: '
            f'{error}); nothing was written') from error
    architecture = str(_field(reader, 'general.architecture', '') or '')
    if not architecture:
        raise ExportRefused(
            'NO_ARCHITECTURE',
            'the artifact carries no general.architecture: its geometry cannot be read, so no '
            'config.json can be declared and nothing was written')
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    if not tensors:
        raise ExportRefused('NO_TENSORS', f'{gguf.name} carries no tensors to export')
    _check_types(tensors)
    mapping = _mapping(list(tensors))
    geometry = _geometry(tensors)
    # A multimodal checkpoint without its processor is the export that cannot be
    # served (OBLITERATUS #585). Decide and refuse BEFORE the staging tree exists,
    # so a refused export leaves no directory to mistake for a model.
    processor = _processor_plan(_multimodal_evidence(reader, architecture, list(tensors)),
                                processor_from, tokenizer_from)
    tied = 'output.weight' not in tensors
    config, config_status = _config(reader, architecture, geometry, dtype, tied)
    if architecture in HF_CLASS:
        absent = _have_loadable_set(tensors)
        if absent:
            raise ExportRefused(
                'INCOMPLETE_CHECKPOINT',
                f'{architecture} cannot load without {", ".join(absent)}, which this artifact '
                'does not carry; naming that class over it would write a directory that fails '
                'to load')
    layers = sorted({int(name.split('.')[1]) for name in tensors
                     if name.startswith('blk.') and name.split('.')[1].isdigit()})
    # Everything below writes into a staging tree and publishes it in one rename at
    # the end of the block, so no refusal anywhere inside it can leave `out`
    # behind. `out` is only used for the paths the REPORT names, which is what the
    # operator sees after a successful publish.
    with _staged_directory(out) as staging:

        tokenizer = _tokenizer(reader, staging, tokenizer_from, geometry['vocab_size'])
        if (staging / 'tokenizer_config.json').is_file():
            declared = json.loads((staging / 'tokenizer_config.json').read_text())
            declared.setdefault('model_max_length', config.get('max_position_embeddings', 4096))
            (staging / 'tokenizer_config.json').write_text(
                json.dumps(declared, ensure_ascii=False, indent=2))
        atomic_json(staging / 'config.json', config)

        processor_report = None
        if processor is not None:
            copied = []
            for name in processor['copy']:
                shutil.copy2(Path(processor['source']) / name, staging / name)
                copied.append(name)
            processor_report = {
                'status': 'copied' if copied else 'not-required',
                'multimodal': processor['multimodal'],
                'detected_by': list(processor['evidence']),
                'source': processor['source'],
                'explicit': processor['explicit'],
                'required': list(processor['required']),
                'copied': copied,
                'missing': [name for name in PROCESSOR_FILES if name not in copied],
                'rule': ('processor files are copied verbatim from the source checkpoint; a '
                         'multimodal export without preprocessor_config.json is refused rather '
                         'than published unservable'),
            }

        codecs, shards, index, total = {}, [], {}, 0
        worst_error, verified, problems = 0.0, 0, []
        shard, held, spec, size = {}, {}, {}, 0
        expected = DTYPES[dtype][1]

        def verify(name, written):
            """Reopen one shard with safe_open and compare it against the float32 decode."""
            nonlocal worst_error, verified
            info, values = _read_shard(staging / name)
            if set(info) != set(written):
                problems.append(f'{name}: stored key set differs from the write set')
            for key, source_values in written.items():
                declared, shape = info.get(key, (None, None))
                if declared != expected:
                    problems.append(f'{key}: stored {declared}, declared {expected}')
                    continue
                if shape != tuple(source_values.shape):
                    problems.append(f'{key}: stored {shape} not {tuple(source_values.shape)}')
                    continue
                stored = values.get(key)
                if stored is None:
                    problems.append(f'{key}: stored {declared} could not be decoded for comparison')
                    continue
                if source_values.size:
                    delta = np.abs(stored - source_values).max()
                    worst_error = max(worst_error, float(delta))
                    # f32 storage of a float32 decode is exact, so any delta at all is a
                    # writer/read-back disagreement — not a dtype round-trip. Without this
                    # the value comparison could not fail: `problems` would stay empty and a
                    # corrupted shard would be reported `complete`.
                    if dtype == 'f32' and float(delta) != 0.0:
                        problems.append(f'{key}: f32 storage read back {float(delta)} away from '
                                        'the decode, which must be exact')
                verified += 1

        def flush():
            nonlocal shard, held, spec, size
            if not shard:
                return
            name = f'model-{len(shards) + 1:05d}.safetensors'
            with atomic_destination(staging / name) as temporary:
                _write_shard(temporary, shard, spec, {'format': 'pt'})
            for key in shard:
                index[key] = name
            verify(name, held)
            shards.append(name)
            shard, held, spec, size = {}, {}, {}, 0

        for name in sorted(tensors):
            qtype, values = _decode(tensors[name])
            codecs[qtype] = codecs.get(qtype, 0) + 1
            stored, spec_dtype = _encode(values, dtype, name)
            target = mapping[name]
            units = int(stored.nbytes)
            if size + units > max_shard_bytes:
                flush()
            shard[target] = stored
            held[target] = values
            spec[target] = spec_dtype
            size += units
            total += units
        flush()

        if len(shards) == 1:
            single = staging / 'model.safetensors'
            (staging / shards[0]).rename(single)
            index = {key: single.name for key in index}
            shards = [single.name]
        else:
            atomic_json(staging / 'model.safetensors.index.json',
                        {'metadata': {'total_size': total}, 'weight_map': index})

        fingerprint = _field(reader, 'jdewitt.fingerprint')
        source = {'path': str(gguf.resolve()), 'sha256': sha256_file(gguf),
                  'bytes': gguf.stat().st_size, 'architecture': architecture,
                  'name': str(_field(reader, 'general.name', '') or ''),
                  'tensors': len(tensors), 'codecs': dict(sorted(codecs.items())),
                  'layers': layers, 'vocab_size': geometry['vocab_size']}
        if fingerprint is not None:
            try:
                source['edit_fingerprint'] = json.loads(str(fingerprint))
            except ValueError:
                source['edit_fingerprint'] = str(fingerprint)
        report = {
            'schema': 'jdewitt-export-hf-v1',
            'source': source,
            'hf': {'dtype': dtype, 'torch_dtype': DTYPES[dtype][0],
                   'tensors': len(mapping), 'shards': shards,
                   'bytes': total, 'index': len(shards) > 1},
            'config': config_status,
            'tokenizer': tokenizer,
            **({'processor': processor_report} if processor_report is not None else {}),
            'verification': {'tensors_checked': verified, 'max_abs_error': worst_error,
                             'problems': problems,
                             'method': 'each shard reopened with safetensors.safe_open for the '
                                       'dtype/shape, then its stored bytes decoded and compared '
                                       'against the float32 decode; max_abs_error is the declared '
                                       'dtype round-trip, measured'},
            'limits': [
                'tensor values are the codec\'s own decode: an edit stored at Q8_0 exports at Q8_0 '
                'precision and --dtype cannot recover the weights before quantization',
                'config.json is translated from GGUF hyperparameters; keys this artifact does not '
                'carry (rope_scaling, sliding window, attention-bias flags) keep runtime defaults',
                'the chat template is carried into tokenizer_config.json only; no renderer was run',
                'a synthetic/fixture architecture exports its tensors and geometry but is not a '
                'loadable HF model: config.json names no transformers class for it',
                'one shard is held as float32 in RAM for its read-back comparison, so peak memory is '
                'the shard budget times (4 bytes / declared dtype bytes) on top of one tensor; it '
                'never holds the whole model at the default 1 GB shard budget for a real artifact',
                'bf16 shards are verified by decoding their stored bytes with quants.dequantize_bf16: '
                'numpy has no bfloat16 dtype, so safetensors get_tensor cannot return them',
            ],
            'unmeasured': ['serving this directory in a runtime', 'generated text, refusal rate, '
                           'retention', 'the source artifact\'s fake/real architecture vs the class '
                           'named in config.json'],
        }
        report['complete'] = tokenizer['status'] in ('written', 'copied') and not problems
        report['next'] = [
            shlex.join([sys.executable or 'python', '-c',
                        f"from safetensors import safe_open; safe_open('{out}/{shards[0]}', "
                        f"framework='np')"]),
            with_comment(cli_line('export-smoke', '--gguf', gguf, '--server', '<llama-server>'),
                         'the source GGUF; this directory is not a GGUF'),
        ]
        if tokenizer['status'] not in ('written', 'copied'):
            report['next'].insert(0, f're-run with --tokenizer-from <the source HF directory> to '
                                     f'complete {out}/tokenizer_config.json')
        if config_status['state'] == 'partial':
            report['next'].insert(0, f'{out}/config.json carries model_type {architecture!r}, which '
                                     'transformers does not define: AutoConfig will refuse it')
        if problems:
            raise ExportRefused('SHARD_VERIFY_FAILED',
                                'stored shards disagree with the export: ' + '; '.join(problems[:3]))
        atomic_json(staging / 'export.json', report)
    return report


def export_hf_command(args):
    return export_hf(args.gguf, args.out, args.dtype, args.tokenizer_from, args.max_shard_bytes,
                     processor_from=getattr(args, 'processor_from', None))
