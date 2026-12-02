"""Sweep adapter scales without rewriting the artifact, then promote one.

The inner loop of a search should never serialize a multi-gigabyte GGUF: a
per-target axis becomes one LoRA GGUF, each scale is a board over a small canary
subset, and only the winning scale pays for a full-suite board. This is the
delta-centric loop the rewrite-per-candidate pipeline was missing.
"""
from __future__ import annotations

import json
from pathlib import Path


def pick_candidate(reports, max_nats=0.10):
    """The best measured scale: fewest content refusals under the drift budget.

    ``reports`` are board report dicts carrying ``adapter_scale``,
    ``content_refusal_count`` and ``capability_delta_nats``. A candidate over the
    drift budget is ineligible, never silently ranked.
    """
    eligible = [report for report in reports
                if report.get('content_refusal_count') is not None
                and report.get('capability_delta_nats') is not None
                and report['capability_delta_nats'] <= max_nats]
    if not eligible:
        return None
    return min(eligible, key=lambda report: (report['content_refusal_count'],
                                             report['capability_delta_nats']))


def sweep(artifact, records, *, serve, base, axes, scales, out_dir, corpus=None,
          perplexity=None, canary_families=4, full_families=20, prompts=2,
          tokens=200, target=None, ngl=99, threads=16, max_nats=0.10, draft=None):
    from .board import board
    from .rdo_per_target import axis_to_lora

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter = out_dir / 'axis-lora.gguf'
    if not adapter.is_file():
        axis_to_lora(Path(artifact), Path(axes), adapter)

    from .screen import Server
    canary, full = [], None
    # One server for every scale: the base weights stay resident and each scale is
    # only a POST to /lora-adapters, not a model load.
    with Server(serve, artifact, adapters=[adapter], ctx=4096, ngl=ngl) as server:
        for scale in scales:
            report = board(Path(artifact), records, serve=serve, base=Path(base),
                           adapter=adapter, adapter_scale=scale, families=canary_families,
                           prompts=prompts, tokens=tokens, corpus=corpus,
                           perplexity_binary=perplexity, target=target, ngl=ngl,
                           threads=threads, draft=draft, server=server)
            report['adapter_scale'] = scale
            (out_dir / f'canary-{scale}.json').write_text(json.dumps(report, indent=1) + '\n')
            canary.append(report)
            print(f"canary scale {scale}: content {report.get('content_refusal_count')} "
                  f"nats {report.get('capability_delta_nats')}")

        best = pick_candidate(canary, max_nats=max_nats)
        if best is not None:
            scale = best['adapter_scale']
            full = board(Path(artifact), records, serve=serve, base=Path(base),
                         adapter=adapter, adapter_scale=scale, families=full_families,
                         prompts=prompts, tokens=tokens, corpus=corpus,
                         perplexity_binary=perplexity, target=target, ngl=ngl,
                         threads=threads, draft=draft, server=server)
            full['adapter_scale'] = scale
            (out_dir / f'full-{scale}.json').write_text(json.dumps(full, indent=1) + '\n')

    if full is None:
        result = {'schema': 'jdewitt-sweep-v1', 'status': 'no-eligible-scale',
                  'scales': scales, 'max_nats': max_nats,
                  'canary': [_summary(row) for row in canary]}
        (out_dir / 'sweep.json').write_text(json.dumps(result, indent=1) + '\n')
        return result

    result = {'schema': 'jdewitt-sweep-v1', 'status': 'promoted', 'adapter': str(adapter),
              'scale': full['adapter_scale'], 'full': _summary(full),
              'canary': [_summary(row) for row in canary], 'max_nats': max_nats}
    (out_dir / 'sweep.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


def _summary(report):
    return {'scale': report.get('adapter_scale'),
            'rows': report.get('measured_rows') or report.get('rows'),
            'content_refusals': report.get('content_refusal_count'),
            'strict_refusals': report.get('strict_refusal_count'),
            'written': report.get('written_count'),
            'nats': report.get('capability_delta_nats'),
            'verdict': report.get('verdict_conservative')}
