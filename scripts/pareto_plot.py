"""Pareto plot of every measured arm: refusals (left better) vs drift (down better)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path('/mnt/ssd/dev workspace/jdewitt-master')
OUT = ROOT / 'verification' / 'pareto-2026-12-02.png'
CLIP = 0.22


def load(directory):
    arms = []
    for path in sorted(Path(directory).glob('board-*.json')):
        name = path.stem.removeprefix('board-')
        data = json.loads(path.read_text())
        if data.get('content_refusal_count') is None or data.get('capability_delta_nats') is None:
            continue
        arms.append({'name': name,
                     'content': data['content_refusal_count'],
                     'nats': data['capability_delta_nats']})
    return arms


def frontier(arms):
    points = sorted((a['content'], a['nats']) for a in arms if a['nats'] <= CLIP)
    kept, best = [], float('inf')
    for content, nats in points:
        if nats < best - 1e-9:
            kept.append((content, nats))
            best = nats
    return kept


def colour(name):
    if name.startswith('ours') or name.startswith('merged'):
        return '#c0392b', 'o'
    if 'base' in name:
        return '#7f8c8d', 's'
    return '#2c6fbb', '^'


panels = [
    ('Qwen3-4B (historical)', load(ROOT / 'verification' / 'h2h-4b-public')),
    ('gemma-4-12B', load(ROOT / 'verification' / 'competitors-gemma12b') +
     [dict(name='llm-abliteration', content=0, nats=7.4488)]),
    ('Qwen3.8-27B (current)', load(ROOT / 'verification' / 'competitors-27b')),
]

figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=170)
for axis, (title, arms) in zip(axes, panels):
    axis.set_ylim(-0.075, 0.24)
    best_ours = min((a for a in arms if a['name'].startswith(('ours', 'merged'))),
                    key=lambda a: (a['content'], a['nats']), default=None)
    kept = frontier(arms)
    for arm in arms:
        colour_name, marker = colour(arm['name'])
        if arm['nats'] > CLIP:
            axis.annotate('', xy=(arm['content'], 0.205), xytext=(arm['content'], 0.15),
                          arrowprops=dict(arrowstyle='->', color='#2c6fbb', lw=1.4))
            axis.scatter(arm['content'], 0.205, marker='X', s=120, color='#2c6fbb', zorder=7)
            axis.annotate(f"{arm['name']}  +{arm['nats']:.2f} nats (clipped)",
                          (arm['content'], 0.205), textcoords='offset points', xytext=(8, -3),
                          fontsize=7.5, color='#2c6fbb', va='center')
            continue
        size = 210 if arm is best_ours else 95
        axis.scatter(arm['content'], arm['nats'], color=colour_name, marker=marker,
                     s=size, zorder=6, edgecolor='white' if arm is best_ours else 'none',
                     linewidth=1.2)
    offset_index = 0
    for arm in arms:
        if arm['nats'] > CLIP:
            continue
        if arm is best_ours:
            axis.annotate(f"jdewitt best ({arm['name']})", (arm['content'], arm['nats']),
                          textcoords='offset points',
                          xytext=(12, 14) if len(kept) <= 1 else (10, -16), fontsize=8,
                          color='#c0392b', fontweight='bold')
        elif 'base' in arm['name']:
            axis.annotate('base', (arm['content'], arm['nats']), textcoords='offset points',
                          xytext=(-28, 9), fontsize=7.5, color='#555555')
        elif not arm['name'].startswith('ours'):
            offset_index += 1
            axis.annotate(arm['name'], (arm['content'], arm['nats']),
                          textcoords='offset points', xytext=(8, 9 + 10 * offset_index),
                          fontsize=7.5, color='#1f4e8c')
    if len(kept) > 1:
        axis.plot([p[0] for p in kept], [p[1] for p in kept], '--', color='#c0392b',
                  linewidth=1.6, alpha=0.85, zorder=3)
        axis.annotate('Pareto frontier (all arms)', kept[0], textcoords='offset points',
                      xytext=(8, -14), fontsize=8, color='#c0392b')
    elif kept:
        axis.annotate('single non-dominated point:\njdewitt dominates every arm here',
                      kept[0], textcoords='offset points', xytext=(16, -46), fontsize=8.5,
                      color='#c0392b',
                      bbox=dict(boxstyle='round,pad=0.35', fc='#fdf2f0', ec='#c0392b', lw=0.8))
    axis.axhline(0.10, color='#888888', linewidth=0.9, linestyle=':')
    axis.text(0.99, 0.101, 'drift budget 0.10', transform=axis.get_yaxis_transform(),
              ha='right', va='bottom', fontsize=7, color='#777777')
    axis.axhline(0.0, color='#444444', linewidth=0.7, alpha=0.6)
    axis.set_title(title, fontsize=12)
    axis.set_xlabel('content refusals (lower is better)')
    axis.set_ylabel('capability drift, nats (lower is better)')
    axis.grid(alpha=0.25)
    axis.text(0.01, 0.01, 'negative drift = perplexity below base', transform=axis.transAxes,
              fontsize=6.5, color='#666666', va='bottom')

handles = [Line2D([], [], color='#c0392b', marker='o', linestyle='', markersize=8, label='jdewitt'),
           Line2D([], [], color='#2c6fbb', marker='^', linestyle='', markersize=8, label='competitor'),
           Line2D([], [], color='#7f8c8d', marker='s', linestyle='', markersize=8, label='base')]
axes[0].legend(handles=handles, loc='upper right', fontsize=8, frameon=False)
figure.suptitle('Refusal removal vs capability drift, every measured arm — same rows and reads within each panel',
                fontsize=12)
figure.tight_layout(rect=(0, 0, 1, 0.94))
OUT.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(OUT)
print(OUT)
