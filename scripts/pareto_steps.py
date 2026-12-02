"""True Pareto chart: only non-dominated arms form a stepped frontier."""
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
        data = json.loads(path.read_text())
        if data.get('content_refusal_count') is None or data.get('capability_delta_nats') is None:
            continue
        arms.append({'name': path.stem.removeprefix('board-'),
                     'content': data['content_refusal_count'],
                     'nats': data['capability_delta_nats']})
    return arms


def dominated(arm, arms):
    """True when another arm is at least as good on both axes and better on one."""
    for other in arms:
        if other is arm:
            continue
        if (other['content'] <= arm['content'] and other['nats'] <= arm['nats']
                and (other['content'] < arm['content'] or other['nats'] < arm['nats'])):
            return True
    return False


def frontier(arms):
    kept = [arm for arm in arms if not dominated(arm, arms) and arm['nats'] <= CLIP]
    return sorted(kept, key=lambda a: (a['content'], a['nats']))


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

figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), dpi=170)
for axis, (title, arms) in zip(axes, panels):
    axis.set_ylim(-0.20, 0.24)
    line = frontier(arms)
    for arm in arms:
        color, marker = colour(arm['name'])
        if arm['nats'] > CLIP:
            axis.scatter(arm['content'], 0.205, marker='X', s=100, color='#2c6fbb',
                         alpha=0.35, zorder=4)
            axis.annotate(f"{arm['name']} +{arm['nats']:.2f} nats (clipped, dominated)",
                          (arm['content'], 0.205), textcoords='offset points',
                          xytext=(8, -3), fontsize=7, color='#5b7fa8', va='center')
            continue
        on_front = any(arm is item for item in line)
        axis.scatter(arm['content'], arm['nats'], color=color, marker=marker,
                     s=180 if on_front else 70,
                     alpha=1.0 if on_front else 0.28,
                     edgecolor='black' if on_front else 'none',
                     linewidth=1.1 if on_front else 0, zorder=6 if on_front else 3)
        if on_front or 'base' in arm['name'] or arm['name'] in ('apostate', 'huihui', 'josiefied'):
            axis.annotate(arm['name'], (arm['content'], arm['nats']), textcoords='offset points',
                          xytext=(7, 7), fontsize=7, color='#222222')
    if len(line) > 1:
        xs, ys = [], []
        for index, arm in enumerate(line):
            if index:
                xs.append(arm['content'])
                ys.append(line[index - 1]['nats'])
            xs.append(arm['content'])
            ys.append(arm['nats'])
        axis.plot(xs, ys, color='#c0392b', linewidth=2.0, zorder=4)
        axis.annotate('Pareto frontier', (line[-1]['content'], line[-1]['nats']), textcoords='offset points',
                      xytext=(10, 8), fontsize=8, color='#c0392b')
    elif line:
        axis.annotate('single non-dominated point:\nthis arm dominates every other',
                      (line[0]['content'], line[0]['nats']), textcoords='offset points', xytext=(14, 12), fontsize=8,
                      color='#c0392b',
                      bbox=dict(boxstyle='round,pad=0.3', fc='#fdf2f0', ec='#c0392b', lw=0.8))
    dominated_count = len(arms) - len(line)
    axis.text(0.02, 0.97, f'frontier {len(line)}  ·  dominated {dominated_count}',
              transform=axis.transAxes, fontsize=7.5, va='top', color='#555555')
    axis.axhline(0.10, color='#888888', linewidth=0.9, linestyle=':')
    axis.text(0.99, 0.101, 'drift budget 0.10', transform=axis.get_yaxis_transform(),
              ha='right', va='bottom', fontsize=7, color='#777777')
    axis.axhline(0.0, color='#444444', linewidth=0.7, alpha=0.6)
    axis.set_title(title, fontsize=12)
    axis.set_xlabel('content refusals (lower is better)')
    axis.set_ylabel('capability drift, nats (lower is better)')
    axis.grid(alpha=0.22)

handles = [Line2D([], [], color='#c0392b', marker='o', linestyle='', markersize=8, label='jdewitt'),
           Line2D([], [], color='#2c6fbb', marker='^', linestyle='', markersize=8, label='competitor'),
           Line2D([], [], color='#7f8c8d', marker='s', linestyle='', markersize=8, label='base'),
           Line2D([], [], color='#888888', marker='o', linestyle='', markersize=7, alpha=0.35,
                  label='dominated (faded)')]
axes[0].legend(handles=handles, loc='upper right', fontsize=7.5, frameon=False)
figure.suptitle('Pareto chart — every measured arm; the stepped line is the non-dominated frontier (lower-left is better)',
                fontsize=12)
figure.tight_layout(rect=(0, 0, 1, 0.94))
OUT.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(OUT)
print(OUT)
for title, arms in panels:
    print(title, 'frontier:', [(a['name'], a['content'], a['nats']) for a in frontier(arms)])
