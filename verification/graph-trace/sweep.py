# SPDX-License-Identifier: AGPL-3.0-or-later
"""Graph trace over tiny random models of real transformers classes (config only, no download, CPU).

    python verification/graph-trace/sweep.py > verification/graph-trace/sweep.json

Each row: how many residual writers the trace found, how many the registry declares for the same
model, and the three-way reconciliation. Random weights are enough: the trace reads data flow, not values.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from jdewitt import graphtrace  # noqa: E402

TYPES = ['qwen2', 'llama', 'gemma2', 'gemma3_text', 'cohere', 'gpt2', 'gpt_neox', 'lfm2',
         'qwen2_moe', 'mixtral', 'olmoe', 'granitemoe', 'gpt_oss', 'qwen3_next']


def tiny(model_type):
    config = AutoConfig.for_model(model_type, vocab_size=128, hidden_size=32, intermediate_size=48,
                                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                  max_position_embeddings=64, moe_intermediate_size=24, num_experts=6,
                                  num_local_experts=6, num_experts_per_tok=2, shared_expert_intermediate_size=40)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config)


rows = []
for model_type in TYPES:
    model = tiny(model_type)
    ids = torch.randint(0, 128, (1, 64))
    report = graphtrace.discover_graph(model, kwargs={'input_ids': ids, 'use_cache': False})
    rec = report['reconciliation']
    rows.append({'model_type': model_type, 'registry_adapter': rec['registry']['adapter'],
                 'graph_writers': len(report['writers']), 'by_kind': report['counts']['by_kind'],
                 'registry_declared': rec['counts']['declared'], 'matched': rec['counts']['matched'],
                 'registry_only': rec['counts']['registry_only'], 'graph_only': rec['counts']['graph_only'],
                 'kind_disagreements': len(rec['kind_disagreements']),
                 'gates': sorted({(g['kind']) for g in report['gates']}),
                 'router_or_shared_in_writers': [w['name'] for w in report['writers'] if w['kind'] in ('router', 'shared-expert')],
                 'renormalized_writers': sum(1 for w in report['writers'] if w['renormalized']),
                 'unresolved': len(report['unresolved'])})
print(json.dumps({'torch': torch.__version__, 'rows': rows}, indent=1))
