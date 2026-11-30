#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-run the graph trace for the six trace-discovered families and record what it saw.

This is evidence provenance, not product code. It needs ``jdewitt/graphtrace.py``
from the trace workspace (the module lives there, not at master 8239a6e), torch and
transformers; it never touches a GPU or a checkpoint. Copy the module in for the run
and delete it afterwards -- it is not part of the registry diff:

    cp /home/dario/trace-ws/jdewitt/graphtrace.py jdewitt/graphtrace.py
    PYTHONPATH=/home/dario/registry6-ws \
    JDEWITT_LAYOUTS=/home/dario/registry6-ws/registry \
    /home/dario/trace-venv/bin/python verification/registry6/dump_trace.py \
        --out verification/registry6/trace-writers.json
    rm jdewitt/graphtrace.py

The script refuses to write unless the imported trace module is byte-identical to
the one in the trace workspace, so the recorded writers cannot come from a
different tracer. For every row the recorded ``reconciliation`` says how the
trace's writers line up with the declared ones: ``matched`` 4, ``graph_only`` 0,
``registry_only`` 0 for all six is the claim REGISTRY6.md makes.
"""
import argparse
import hashlib
import json
from pathlib import Path

TYPES = ('mixtral', 'olmoe', 'granitemoe', 'gpt2', 'gpt_neox', 'cohere')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-workspace', default='/home/dario/trace-ws')
    parser.add_argument('--out', default='verification/registry6/trace-writers.json')
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    from jdewitt import graphtrace, layouts
    from jdewitt.architectures import ARCHITECTURES

    imported = Path(graphtrace.__file__).resolve()
    origin = (Path(args.trace_workspace) / 'jdewitt' / 'graphtrace.py').resolve()
    digest = hashlib.sha256(imported.read_bytes()).hexdigest()
    if not origin.is_file() or digest != hashlib.sha256(origin.read_bytes()).hexdigest():
        raise SystemExit(f'refusing to write evidence: the imported trace module {imported} is not '
                         f'the one in {origin}')

    source = layouts.load_registry()['source']
    expected = Path(__file__).resolve().parents[2] / 'registry'
    if Path(source) != expected / 'layouts':
        raise SystemExit(f'refusing to write evidence: the registry resolved to {source!r}, '
                         f'not the edited copy at {expected / "layouts"}; '
                         f'set JDEWITT_LAYOUTS={expected}')

    rows = {}
    for model_type in TYPES:
        config = AutoConfig.for_model(model_type, vocab_size=128, hidden_size=32,
                                      intermediate_size=48, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2,
                                      max_position_embeddings=64, moe_intermediate_size=24,
                                      num_experts=6, num_local_experts=6, num_experts_per_tok=2,
                                      shared_expert_intermediate_size=40)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config)
        ids = torch.randint(0, 128, (1, 64))
        report = graphtrace.discover_graph(model, kwargs={'input_ids': ids, 'use_cache': False})
        spec = ARCHITECTURES[model_type]
        layers_path = next(path for path in spec['layers']
                           if hasattr(model, path.split('.')[0]) and _resolves(model, path))
        layer_module = _get(model, f'{layers_path}.0')
        rows[model_type] = {
            'config': {key: getattr(model.config, key, None) for key in
                       ('model_type', 'num_hidden_layers', 'hidden_size', 'num_attention_heads',
                        'num_key_value_heads', 'num_experts', 'num_local_experts',
                        'num_experts_per_tok', 'tie_word_embeddings')},
            'layers_path': layers_path,
            'layers': len(_get(model, layers_path)),
            'writers': [{'name': writer['name'], 'kind': writer['kind'],
                         'layer': writer['layer'], 'linear_write': writer['linear_write'],
                         'via': writer['via'], 'params': list(writer['tensors'])}
                        for writer in report['writers']],
            'gates': [{'module': gate['module'], 'kind': gate['kind'],
                       'topk': gate['topk'], 'width': gate['width'],
                       'gates': gate['gates']} for gate in report['gates']],
            'executed_modules': report['executed_modules'],
            'module_children': {name: [child for child, _ in module.named_children()]
                                for name, module in model.named_modules()},
            'module_params': {name: [param for param, _ in module.named_parameters(recurse=False)]
                              for name, module in model.named_modules()},
            'layer_module_children': [child for child, _ in layer_module.named_children()],
            'reconciliation': {
                'counts': report['reconciliation']['counts'],
                'matched': report['reconciliation']['matched'],
                'graph_only': report['reconciliation']['graph_only'],
                'registry_only': report['reconciliation']['registry_only'],
                'kind_disagreements': report['reconciliation']['kind_disagreements'],
                'registry': report['reconciliation']['registry'],
            },
        }
    body = {
        'schema': 'jdewitt-trace-writers-v1',
        'provenance': {
            'torch': torch.__version__,
            'transformers': transformers.__version__,
            'trace_workspace': str(Path(args.trace_workspace).resolve()),
            'trace_module_sha256': digest,
            'trace_base': 'master 8239a6e plus its two pushed fixes (the trace module is not at 8239a6e)',
            'registry_source': source,
            'command': 'JDEWITT_LAYOUTS=<copy>/registry python verification/registry6/dump_trace.py',
            'note': ('Random tiny weights on CPU. The trace reads data flow, not values, so a '
                     'report over random weights is the architecture, not a checkpoint claim.'),
        },
        'rows': rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(body, indent=1) + '\n')
    print(json.dumps({name: row['reconciliation']['counts'] for name, row in rows.items()}, indent=1))


def _resolves(model, path):
    try:
        _get(model, path)
        return True
    except (AttributeError, IndexError, TypeError):
        return False


def _get(obj, path):
    for part in path.split('.'):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


if __name__ == '__main__':
    main()
