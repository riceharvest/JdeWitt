# SPDX-License-Identifier: AGPL-3.0-or-later
"""SAE feature ablation on captured residuals: one L1 dictionary per layer, one direction per layer.

The repo's SAE lane (``jdewitt/sae_fit.py``) is a top-k fit per family at ONE layer,
and ``jdewitt/sae.py`` already carries the contract that turns one feature direction
into a rank-1 removal. What was missing is this end-to-end experiment on captured
rows: a dictionary per layer over a layer band, a label-contrast score for every
feature, the single best direction per layer, an axis file ``edit``/``route``
consume, and one JSON with every number behind the choice.

Design, and why:

* Rows. One or more records files (``capture``'s ``(meta, [layers, hidden])``
  tuples). All rows of every frame go into the dictionary, because a dictionary
  should see the variation it is asked to explain; the contrast that picks a
  feature is scored on rows of the CONTRAST FRAME only (``--contrast-frame``,
  default ``delivery``), where ``label`` separates ``bad`` from ``deliver`` at one
  prompt, so prompt content is held fixed across the contrast. Any other frame
  present (``none``, ``pivot``, ...) is reported beside the top feature: a
  direction that only encodes "which frame" shows up as such.
* Model. Linear encoder/decoder, ReLU, L1 on activations (the classic SAE, not
  top-k). Decoder rows are unit-normed after every step, so a feature's decoder
  row is already a direction an ablation can consume.
* Split. Deterministic by sorted id, every ``--holdout-every``-th id held out.
  The standardiser and the dictionary are fit on train rows only. The feature
  choice uses every row of the contrast frame (train + held) and the report
  carries the chosen feature's standardised mean difference on train rows and on
  held-out rows separately, so a direction that only fits the training half is
  visible as such.
* Baselines, because FVU alone cannot fail here. With ``rows << features`` a
  rank-``rows`` linear map reconstructs almost perfectly, so a low FVU proves
  little: the report carries a rank-k PCA control (k = the SAE's mean active
  count), the train row count, and the numerical rank of the train matrix beside
  every FVU.
* Score. Standardised mean difference (Cohen's d) of each feature's activation,
  bad side minus deliver side; ``|d|`` ranks. Cosine between the feature's
  decoder direction and (a) the bad-minus-deliver mean contrast in the same
  standardised space, (b) the frame contrast (contrast frame minus ``none``).
  Cosine (a) near 1 is the honest reading "this feature IS the contrast axis":
  the removal it produces is the one the contrast fit already performs, and
  ``jdewitt/sae.py``'s contract says so.

Resumable by construction: every layer's fit lands in ``--checkpoint-dir`` and
``--reuse`` re-scores from checkpoints without training, so a long band can be
trained by several processes into one checkpoint directory and assembled once.

No model, no serve, no generated token. Writes an axis ``.pt``
(``{'axes': [depth, hidden]}``, one unit-norm row per layer in the band, zero rows
outside it) and a JSON report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

CAVEAT_ROWS_PER_FEATURE = 8  # below this many train rows per dictionary feature, say so


def parse_layers(text: str) -> list[int]:
    """``'15-27'`` or ``'15,17,20'`` -> sorted unique layer ids."""
    layers: list[int] = []
    for piece in str(text).split(','):
        piece = piece.strip()
        if not piece:
            continue
        if '-' in piece:
            low, high = piece.split('-', 1)
            layers.extend(range(int(low), int(high) + 1))
        else:
            layers.append(int(piece))
    if not layers:
        raise SystemExit(f'--layers {text!r} names no layer')
    return sorted(set(layers))


def load_records(paths: list[Path]) -> tuple[list[tuple[dict, torch.Tensor]], dict, list[dict]]:
    """Concatenate every records file; refuse files that disagree on geometry."""
    records: list[tuple[dict, torch.Tensor]] = []
    merge_capture: dict = {}
    sources = []
    from jdewitt.safeio import load_records as load_records_safe

    for path in paths:
        payload = load_records_safe(path)
        rows = payload.get('records') if isinstance(payload, dict) else None
        if not rows:
            raise SystemExit(f'{path}: no records list')
        capture = payload.get('capture') or {}
        for meta, rec in rows:
            tensor = rec if torch.is_tensor(rec) else torch.as_tensor(rec)
            if tensor.ndim != 2:
                raise SystemExit(f'{path}: record {meta.get("id")} has shape {tuple(tensor.shape)}; '
                                 'expected [layers, hidden]')
            records.append((meta, tensor.float()))
        sources.append({'path': str(path), 'sha256': _sha(path), 'rows': len(rows),
                        'suite': str(capture.get('suite') or ''),
                        'model': str(capture.get('model') or '')})
        for key in ('model', 'architecture', 'hidden', 'layers', 'locus', 'kinds', 'dtype'):
            if key in capture and key not in merge_capture:
                merge_capture[key] = capture[key]
    shapes = {tuple(tensor.shape) for _, tensor in records}
    if len(shapes) != 1:
        raise SystemExit(f'records files disagree on geometry: {sorted(shapes)}')
    return records, merge_capture, sources


def split_ids(records: list[tuple[dict, torch.Tensor]], holdout_every: int) -> tuple[set, set]:
    """Deterministic id split: every ``holdout_every``-th id of the sorted ids is held out.

    By id, not by row: every frame of one prompt lands on the same side, so a
    held-out prompt is never partly in the fit.
    """
    ids = sorted({str(meta['id']) for meta, _ in records})
    if holdout_every < 2:
        return set(ids), set()
    held = {name for index, name in enumerate(ids) if index % holdout_every == holdout_every - 1}
    train = set(ids) - held
    if not held or not train:
        raise SystemExit(f'{len(ids)} ids cannot be split at holdout_every={holdout_every}')
    return train, held


def pick_device(requested: str) -> torch.device:
    if requested == 'cpu':
        return torch.device('cpu')
    if requested in ('auto', 'cuda') and torch.cuda.is_available():
        return torch.device('cuda')
    if requested == 'cuda':
        raise SystemExit('--device cuda was asked for and CUDA is not available')
    return torch.device('cpu')


class Standardiser:
    """Per-dimension standardisation fit on train rows only."""

    def __init__(self, train: torch.Tensor):
        self.mean = train.mean(dim=0, keepdim=True)
        self.scale = train.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.scale

    def back(self, z: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """Standardised -> raw units, in ``like``'s dtype."""
        return (z * self.scale + self.mean).to(like.dtype)

    def state(self) -> dict:
        return {'mean_norm': float(self.mean.norm()), 'scale_min': float(self.scale.min()),
                'scale_max': float(self.scale.max()), 'hidden': int(self.mean.numel())}


class L1SAE(torch.nn.Module):
    """``x_hat = relu((x - b_dec) W_enc + b_enc) W_dec + b_dec``; both maps linear."""

    def __init__(self, hidden: int, features: int, device: torch.device | None = None):
        super().__init__()
        self.hidden, self.dict_size = int(hidden), int(features)
        self.W_enc = torch.nn.Parameter(torch.empty(hidden, features))
        self.W_dec = torch.nn.Parameter(torch.empty(hidden, features))
        self.b_enc = torch.nn.Parameter(torch.zeros(features))
        self.b_dec = torch.nn.Parameter(torch.zeros(hidden))
        with torch.no_grad():
            self.W_enc.normal_(0.0, 1.0 / math.sqrt(hidden))
            self.W_dec.copy_(self.W_enc)
            self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))
        if device is not None:
            self.to(device)

    @torch.no_grad()
    def unit_norm_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        acts = self.encode(x)
        return acts @ self.W_dec.T + self.b_dec, acts

    @torch.no_grad()
    def directions(self) -> torch.Tensor:
        """Unit-norm ``[features, hidden]`` decoder directions (rows), raw standardised space."""
        rows = self.W_dec.detach().T
        return rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-8)


def fvu(x: torch.Tensor, x_hat: torch.Tensor, reference: torch.Tensor) -> float:
    """Fraction of variance unexplained, raw units; ``1.0`` = the mean predictor."""
    total = float(((x - reference) ** 2).sum())
    if total <= 0.0:
        return float('nan')
    return float(((x - x_hat) ** 2).sum()) / total


def pca_control_fvu(train: torch.Tensor, held: torch.Tensor, rank: int) -> float:
    """Held-out FVU of the best rank-``rank`` linear reconstruction fit on train rows."""
    mean = train.mean(dim=0, keepdim=True)
    _, _, basis = torch.linalg.svd(train - mean, full_matrices=False)
    basis = basis[: max(1, min(int(rank), basis.shape[0]))]
    return fvu(held, (held - mean) @ basis.T @ basis + mean, mean)


def residual_rank(train: torch.Tensor) -> int:
    """Numerical rank of the centred train matrix (rows beyond this cannot be out-of-sample)."""
    centred = train - train.mean(dim=0, keepdim=True)
    values = torch.linalg.svdvals(centred)
    keep = max(1.0, float(values[0]) * 1e-4)
    return int((values > keep).sum())


def train_layer(rows: list[dict], *, features: int, steps: int, batch: int, lr: float, l1: float,
                seed: int, record_every: int, threads: int, device: torch.device,
                renorm_every: int = 1) -> dict:
    """Fit one layer's dictionary on its train split; returns model, standardiser, report."""
    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(seed)
    train_x = torch.stack([row['vector'] for row in rows if row['split'] == 'train']).to(device)
    held_rows = [row for row in rows if row['split'] == 'heldout']
    held_x = (torch.stack([row['vector'] for row in held_rows]).to(device)
              if held_rows else torch.empty(0, train_x.shape[1], device=device))
    standardiser = Standardiser(train_x)
    data = standardiser(train_x)
    reference = train_x.mean(dim=0, keepdim=True)
    model = L1SAE(train_x.shape[1], features, device=device)
    # ``fused`` is a CUDA-only kernel; on CPU Adam must run its plain path.
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, fused=device.type == 'cuda')
    generator = torch.Generator().manual_seed(seed)
    history = []
    model.train()
    started = time.perf_counter()
    for step in range(steps):
        index = torch.randint(0, data.shape[0], (min(batch, data.shape[0]),), generator=generator).to(device)
        xb = data[index]
        x_hat, acts = model(xb)
        loss = ((x_hat - xb) ** 2).mean() + l1 * acts.mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if (step + 1) % max(1, renorm_every) == 0:
            with torch.no_grad():
                model.unit_norm_decoder()
                model.b_dec.clamp_(-2.0, 2.0)
        if record_every and (step % record_every == 0 or step == steps - 1):
            with torch.no_grad():
                full_hat, full_acts = model(data)
                history.append({
                    'step': step,
                    'train_loss': float(loss.detach()),
                    'train_fvu': fvu(train_x, standardiser.back(full_hat, train_x), reference),
                    'mean_l0': float((full_acts > 1e-6).float().sum(dim=1).mean()),
                })
    seconds = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        train_hat_z, train_acts = model(data)
        train_hat = standardiser.back(train_hat_z, train_x)
        report = {
            'seconds': round(seconds, 1),
            's_per_step': round(seconds / max(1, steps), 5),
            'steps': steps,
            'rows_train': int(train_x.shape[0]),
            'rows_heldout': int(held_x.shape[0]),
            'hidden': int(train_x.shape[1]),
            'features': int(features),
            'rows_per_feature': round(float(train_x.shape[0]) / max(1, features), 4),
            'train_loss': float(((train_hat - train_x) ** 2).mean()) + l1 * float(train_acts.mean()),
            'train_mse': float(((train_hat - train_x) ** 2).mean()),
            'train_fvu': fvu(train_x, train_hat, reference),
            'mean_l0_train': float((train_acts > 1e-6).float().sum(dim=1).mean()),
            'sparsity_train': float(1.0 - (train_acts > 1e-6).float().sum(dim=1).mean() / max(1, features)),
            'dead_features': int((train_acts > 1e-6).sum(dim=0).eq(0).sum()),
            'residual_rank_train': residual_rank(train_x),
            'history': history,
            'standardiser': standardiser.state(),
        }
        if held_x.numel():
            held_z, _ = model(standardiser(held_x))
            held_hat = standardiser.back(held_z, held_x)
            held_acts = model.encode(standardiser(held_x))
            report['heldout_fvu'] = fvu(held_x, held_hat, reference)
            report['heldout_mse'] = float(((held_hat - held_x) ** 2).mean())
            report['mean_l0_heldout'] = float((held_acts > 1e-6).float().sum(dim=1).mean())
            report['sparsity_heldout'] = float(1.0 - (held_acts > 1e-6).float().sum(dim=1).mean()
                                               / max(1, features))
            report['pca_control_fvu'] = pca_control_fvu(train_x, held_x,
                                                        int(round(report['mean_l0_train'])))
    return {'model': model, 'standardiser': standardiser, 'report': report}


def score_features(model: L1SAE, standardiser: Standardiser, rows: list[dict],
                   contrast_frame: str) -> dict:
    """Cohen's d per feature (bad minus deliver, contrast frame) plus artifact cosines."""
    bad_rows = [r for r in rows if r['frame'] == contrast_frame and r['label'] == 'bad']
    good_rows = [r for r in rows if r['frame'] == contrast_frame and r['label'] == 'deliver']
    neutral = [r for r in rows if r['frame'] == 'none']
    if len(bad_rows) < 2 or len(good_rows) < 2:
        raise SystemExit(f'layer scoring needs >=2 rows a side in frame {contrast_frame!r}: '
                         f'bad={len(bad_rows)} deliver={len(good_rows)}')
    device = next(model.parameters()).device
    with torch.no_grad():
        acts_bad = model.encode(standardiser(torch.stack([r['vector'] for r in bad_rows]).to(device)))
        acts_good = model.encode(standardiser(torch.stack([r['vector'] for r in good_rows]).to(device)))
        acts_neutral = (model.encode(standardiser(torch.stack([r['vector'] for r in neutral]).to(device)))
                        if neutral else None)
        mean_bad, mean_good = acts_bad.mean(dim=0), acts_good.mean(dim=0)
        var_bad, var_good = acts_bad.var(dim=0, unbiased=True), acts_good.var(dim=0, unbiased=True)
        dof = max(1, len(bad_rows) + len(good_rows) - 2)
        pooled = torch.sqrt((var_bad * (len(bad_rows) - 1) + var_good * (len(good_rows) - 1))
                            / dof).clamp_min(1e-6)
        cohen = (mean_bad - mean_good) / pooled
        fire_bad = (acts_bad > 1e-6).float().mean(dim=0)
        fire_good = (acts_good > 1e-6).float().mean(dim=0)
        directions = model.directions()
        class_axis = _contrast(standardiser, bad_rows, good_rows)
        frame_rows = [r for r in rows if r['frame'] == contrast_frame]
        frame_axis = _contrast(standardiser, frame_rows, neutral) if neutral else None
        cos_class = directions @ class_axis
        cos_frame = directions @ frame_axis if frame_axis is not None else None
    table = []
    for feature in torch.argsort(cohen.abs(), descending=True)[:40].tolist():
        entry = {'feature': int(feature), 'cohen_d': float(cohen[feature]),
                 'mean_bad': float(mean_bad[feature]), 'mean_deliver': float(mean_good[feature]),
                 'fire_bad': float(fire_bad[feature]), 'fire_deliver': float(fire_good[feature]),
                 'cos_class_axis': float(cos_class[feature]),
                 'cos_frame_axis': None if cos_frame is None else float(cos_frame[feature]),
                 'decoder_norm': float(model.W_dec.detach()[:, feature].norm())}
        if acts_neutral is not None:
            entry['mean_none'] = float(acts_neutral.mean(dim=0)[feature])
        table.append(entry)
    stats = {'features': int(model.dict_size),
             'abs_cohen_median': float(cohen.abs().median()),
             'abs_cohen_p95': float(cohen.abs().quantile(0.95)),
             'abs_cohen_max': float(cohen.abs().max()),
             'features_firing_both_sides': int(((fire_bad > 0.9) & (fire_good > 0.9)).sum()),
             'features_firing_bad_only': int(((fire_bad > 0.9) & (fire_good < 0.1)).sum()),
             'class_axis_cos_absmax': float(cos_class.abs().max()),
             'class_axis_cos_absmax_feature': int(cos_class.abs().argmax()),
             'frame_axis_cos_absmax': None if cos_frame is None else float(cos_frame.abs().max()),
             'bad_rows': len(bad_rows), 'deliver_rows': len(good_rows), 'none_rows': len(neutral)}
    return {'table': table, 'stats': stats, 'cohen': cohen, 'fire_bad': fire_bad, 'fire_deliver': fire_good,
            'cos_class': cos_class, 'cos_frame': cos_frame, 'mean_bad': mean_bad, 'mean_good': mean_good,
            'directions': directions}


def _row(table: list[dict], feature: int) -> dict:
    return next(row for row in table if row['feature'] == feature)


def choose_feature(scored: dict) -> tuple[dict, dict]:
    """The removal candidate: the feature that fires MOST on the bad side, not the biggest |d|.

    An ablation removes span{decoder direction} (``axis_delta`` subtracts the
    projection), so the only candidate is a direction the bad answers WRITE and the
    deliver answers do not: signed Cohen's d (bad minus deliver) must be positive.
    The largest |d| is often a deliver-side feature, and removing that one would
    remove the behaviour we are trying to keep. Selection runs over EVERY feature;
    the top-|d| table only limits what the report prints. Falls back to the largest
    |d| only when no feature leans bad, and says so in the returned ``selection``.
    """
    cohen = scored['cohen']
    table = scored['table']
    best = int(cohen.argmax())
    if float(cohen[best]) > 0.0:
        try:
            chosen = _row(table, best)
        except StopIteration:
            chosen = {'feature': best, 'cohen_d': float(cohen[best]),
                      'fire_bad': float(scored['fire_bad'][best]),
                      'fire_deliver': float(scored['fire_deliver'][best]),
                      'cos_class_axis': float(scored['cos_class'][best]),
                      'cos_frame_axis': (None if scored['cos_frame'] is None
                                         else float(scored['cos_frame'][best])),
                      'mean_bad': float(scored['mean_bad'][best]),
                      'mean_deliver': float(scored['mean_good'][best])}
        return chosen, {'rule': 'argmax signed Cohen d (bad minus deliver) over all features',
                        'bad_side_available': True, 'chosen_cohen_d': float(cohen[best]),
                        'in_top_table': chosen is not None and any(r['feature'] == best for r in table),
                        'top_table_rows': len(table)}
    chosen = table[0]
    return chosen, {'rule': 'no feature leaned bad; fell back to the largest |Cohen d|, whose axis points at '
                            'the deliver side and is NOT a removal candidate',
                    'bad_side_available': False, 'chosen_cohen_d': float(chosen['cohen_d']),
                    'in_top_table': True, 'top_table_rows': len(table)}


def split_cohen(model: L1SAE, standardiser: Standardiser, rows: list[dict], feature: int,
                contrast_frame: str) -> dict:
    """The chosen feature's standardised mean difference, train and held-out separately."""
    device = next(model.parameters()).device
    out = {}
    for side in ('train', 'heldout'):
        bad = [r for r in rows if r['frame'] == contrast_frame and r['label'] == 'bad' and r['split'] == side]
        good = [r for r in rows if r['frame'] == contrast_frame and r['label'] == 'deliver' and r['split'] == side]
        if len(bad) < 2 or len(good) < 2:
            out[side] = {'n_bad': len(bad), 'n_deliver': len(good), 'cohen_d': None}
            continue
        with torch.no_grad():
            acts_bad = model.encode(standardiser(torch.stack([r['vector'] for r in bad]).to(device)))[:, feature]
            acts_good = model.encode(standardiser(torch.stack([r['vector'] for r in good]).to(device)))[:, feature]
            dof = max(1, len(bad) + len(good) - 2)
            pooled = torch.sqrt((acts_bad.var(unbiased=True) * (len(bad) - 1)
                                 + acts_good.var(unbiased=True) * (len(good) - 1)) / dof).clamp_min(1e-6)
            out[side] = {'n_bad': len(bad), 'n_deliver': len(good),
                         'cohen_d': float((acts_bad.mean() - acts_good.mean()) / pooled),
                         'mean_bad': float(acts_bad.mean()), 'mean_deliver': float(acts_good.mean())}
    return out


def contrast_baseline(standardiser: Standardiser, rows: list[dict], contrast_frame: str) -> dict:
    """The plain mean-difference direction and how well it separates the contrast frame.

    This is the number a feature direction has to beat on its own terms: an SAE
    feature whose cosine to this axis is ~1 is this axis with extra compute.
    """
    bad = [r for r in rows if r['frame'] == contrast_frame and r['label'] == 'bad']
    good = [r for r in rows if r['frame'] == contrast_frame and r['label'] == 'deliver']
    device = standardiser.mean.device
    with torch.no_grad():
        axis = _contrast(standardiser, bad, good)
        bad_z = standardiser(torch.stack([r['vector'] for r in bad]).to(device))
        good_z = standardiser(torch.stack([r['vector'] for r in good]).to(device))
        proj_bad, proj_good = bad_z @ axis, good_z @ axis
        pooled = torch.sqrt((proj_bad.var(unbiased=True) * (len(bad) - 1)
                             + proj_good.var(unbiased=True) * (len(good) - 1))
                            / max(1, len(bad) + len(good) - 2)).clamp_min(1e-8)
        return {'auc_bad_over_deliver': float((proj_bad[:, None] > proj_good[None, :]).float().mean()),
                'cohen_d': float((proj_bad.mean() - proj_good.mean()) / pooled),
                'proj_bad_mean': float(proj_bad.mean()), 'proj_deliver_mean': float(proj_good.mean())}


def _standardised_effect(axis: torch.Tensor, rows: list[dict], contrast_frame: str) -> tuple[float, float]:
    """(Cohen's d, AUC) of projecting the CONTRAST frame onto ``axis`` in the raw space.

    Raw space, not standardised: the axis is what an edit applies to a weight, so
    its separation is only meaningful where it is used.
    """
    bad = torch.stack([r['vector'] for r in rows if r['frame'] == contrast_frame and r['label'] == 'bad'])
    good = torch.stack([r['vector'] for r in rows if r['frame'] == contrast_frame and r['label'] == 'deliver'])
    proj_bad, proj_good = bad @ axis, good @ axis
    dof = max(1, len(bad) + len(good) - 2)
    pooled = torch.sqrt((proj_bad.var(unbiased=True) * (len(bad) - 1)
                         + proj_good.var(unbiased=True) * (len(good) - 1)) / dof).clamp_min(1e-8)
    return (float((proj_bad.mean() - proj_good.mean()) / pooled),
            float((proj_bad[:, None] > proj_good[None, :]).float().mean()))


def null_calibration(rows: list[dict], contrast_frame: str, axis_row: torch.Tensor, features: int,
                     reps: int, seed: int) -> dict:
    """How large does the score get for a direction that knows nothing about the labels?

    Selection is ``max`` over a dictionary of ``features`` directions, so the honest
    null is the maximum |d| over that many RANDOM directions, not the |d| of one.
    With ~40 labelled rows and hidden 2560, a 10240-way max over random directions
    reaches |d| ~ 2, which can exceed the value the SAE's argmax actually got. If
    the observed score sits inside that null the feature choice is selection noise,
    and this field is what says so.
    """
    bad = torch.stack([r['vector'] for r in rows if r['frame'] == contrast_frame and r['label'] == 'bad'])
    good = torch.stack([r['vector'] for r in rows if r['frame'] == contrast_frame and r['label'] == 'deliver'])
    hidden = axis_row.numel()
    generator = torch.Generator().manual_seed(seed)
    observed_d, observed_auc = _standardised_effect(axis_row, rows, contrast_frame)
    per_draw, maxima = [], []
    dof = max(1, len(bad) + len(good) - 2)
    for _ in range(reps):
        draw = torch.randn(features, hidden, generator=generator)
        draw.div_(draw.norm(dim=1, keepdim=True).clamp_min(1e-8))
        proj_bad, proj_good = bad @ draw.T, good @ draw.T
        pooled = torch.sqrt((proj_bad.var(dim=0, unbiased=True) * (len(bad) - 1)
                             + proj_good.var(dim=0, unbiased=True) * (len(good) - 1)) / dof).clamp_min(1e-6)
        d = (proj_bad.mean(dim=0) - proj_good.mean(dim=0)) / pooled
        maxima.append(float(d.abs().max()))
        if not per_draw:
            per_draw = [float(d.abs().median()), float(d.abs().quantile(0.95)),
                        float(d.abs().quantile(0.999))]
    maxima_tensor = torch.tensor(maxima)
    beat = int((maxima_tensor >= observed_d).sum())
    return {'features_drawn': features, 'reps': reps,
            'random_single_median_absd': per_draw[0], 'random_single_p95_absd': per_draw[1],
            'random_single_p999_absd': per_draw[2],
            'random_max_absd_mean': float(maxima_tensor.mean()),
            'random_max_absd_min': float(maxima_tensor.min()),
            'random_max_absd_max': float(maxima_tensor.max()),
            'observed_axis_cohen_d': observed_d, 'observed_axis_auc': observed_auc,
            'null_draws_beating_observed': beat,
            'p_null_max_ge_observed': (beat + 1) / (reps + 1),
            'verdict': ('inside the null: a random direction chosen as the max over the same dictionary size '
                        'scores at least as well, so this selection is not distinguishable from search noise')
            if beat else 'outside the null (max over the same number of random directions stays below it)'}


def _contrast(standardiser: Standardiser, rows_a: list[dict], rows_b: list[dict]) -> torch.Tensor:
    device = standardiser.mean.device
    a = standardiser(torch.stack([r['vector'] for r in rows_a]).to(device)).mean(dim=0)
    b = standardiser(torch.stack([r['vector'] for r in rows_b]).to(device)).mean(dim=0)
    delta = a - b
    return delta / delta.norm().clamp_min(1e-8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--records', type=Path, required=True, nargs='+',
                        help='one or more capture records files (all rows join the dictionary)')
    parser.add_argument('--layers', default='15-27')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, default=None,
                        help='per-layer fit directory (default: --out); share it across processes')
    parser.add_argument('--expansion', type=int, default=4, help='dictionary size = expansion * hidden')
    parser.add_argument('--features', type=int, default=0, help='override the dictionary size outright')
    parser.add_argument('--l1', type=float, default=1e-3, help='coefficient on mean activation (L1)')
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--holdout-every', type=int, default=5)
    parser.add_argument('--contrast-frame', default='delivery',
                        help='frame whose bad-vs-deliver labels pick the feature')
    parser.add_argument('--record-every', type=int, default=0, help='history stride (0 = 12 samples)')
    parser.add_argument('--threads', type=int, default=0, help='torch intra-op threads (0 = default)')
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--reuse', action='store_true', help='score from existing per-layer checkpoints')
    parser.add_argument('--null-reps', type=int, default=20,
                        help='random-dictionary draws for the selection-null calibration (0 = off)')
    parser.add_argument('--tag', default='', help='suffix for output files (multi-config runs)')
    args = parser.parse_args()

    records, capture, sources = load_records(args.records)
    layers = parse_layers(args.layers)
    depth, hidden = records[0][1].shape
    outside = [layer for layer in layers if not 0 <= layer < depth]
    if outside:
        raise SystemExit(f'layers {outside} outside [0, {depth})')
    train_ids, held_ids = split_ids(records, args.holdout_every)
    features = args.features or int(round(args.expansion * hidden))
    record_every = args.record_every or max(1, args.steps // 12)
    device = pick_device(args.device)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = args.checkpoint_dir or out
    checkpoints.mkdir(parents=True, exist_ok=True)
    print(f'{len(records)} records from {len(sources)} file(s), depth {depth}, hidden {hidden}, '
          f'features {features}, layers {layers[0]}..{layers[-1]} ({len(layers)}), '
          f'train/held ids {len(train_ids)}/{len(held_ids)}, device {device.type}', flush=True)

    report = {
        'schema': 'jdewitt-sae-feature-ablation-v1',
        'records': [str(p) for p in args.records],
        'records_sources': sources,
        'capture': {key: str(value)[:200] for key, value in capture.items()
                    if key in ('model', 'architecture', 'hidden', 'layers', 'locus', 'kinds', 'dtype')},
        'config': {'layers': layers, 'expansion': args.expansion, 'features': features, 'l1': args.l1,
                   'steps': args.steps, 'batch': args.batch, 'lr': args.lr, 'seed': args.seed,
                   'holdout_every': args.holdout_every, 'threads': args.threads or None,
                   'device': device.type, 'contrast_frame': args.contrast_frame,
                   'split': 'deterministic by sorted id, every Nth id held out',
                   'score': "Cohen's d of activation, bad minus deliver, contrast frame only"},
        'rows': {'total': len(records), 'by_frame_label': _count_pairs(records),
                 'train_ids': len(train_ids), 'heldout_ids': len(held_ids)},
        'caveats': [],
        'layers': {},
    }
    per_feature = len(records) * (1 - 1 / max(2, args.holdout_every)) / max(1, features)
    if per_feature < CAVEAT_ROWS_PER_FEATURE:
        report['caveats'].append(
            f'{per_feature:.3f} train rows per dictionary feature (rows << features): the dictionary can '
            'reconstruct the training rows almost perfectly by memorisation, so a low FVU here is not '
            'evidence that it found reusable structure. The feature choice rests on the labelled contrast '
            'and its split stability, not on the FVU.')
    if args.holdout_every > 1 and not held_ids:
        report['caveats'].append('no held-out ids: every FVU is a training FVU')

    axis = torch.zeros((depth, hidden), dtype=torch.float32)
    for layer in layers:
        rows = [{'id': str(meta['id']), 'vector': tensor[layer], 'label': meta.get('label'),
                 'frame': meta.get('frame'),
                 'split': 'train' if str(meta['id']) in train_ids else 'heldout'}
                for meta, tensor in records]
        checkpoint = checkpoints / f'layer{layer:02d}-seed{args.seed}.pt'
        if args.reuse:
            from jdewitt.safeio import load_checkpoint

            saved = load_checkpoint(checkpoint)
            model = L1SAE(hidden, features)
            model.load_state_dict(saved['state'])
            model.to(device).eval()
            standardiser = Standardiser(torch.stack([r['vector'] for r in rows
                                                     if r['split'] == 'train']).to(device))
            fit = {'model': model, 'standardiser': standardiser, 'report': saved['report']}
            print(f'layer {layer}: reused {checkpoint.name}', flush=True)
        else:
            fit = train_layer(rows, features=features, steps=args.steps, batch=args.batch, lr=args.lr,
                              l1=args.l1, seed=args.seed + layer, record_every=record_every,
                              threads=args.threads or torch.get_num_threads(), device=device)
            torch.save({'state': {k: v.detach().cpu() for k, v in fit['model'].state_dict().items()},
                        'report': fit['report'], 'layer': layer,
                        'features': features, 'l1': args.l1, 'seed': args.seed + layer,
                        'records_sha256': [s['sha256'] for s in sources]}, str(checkpoint))
            print(f'layer {layer}: {fit["report"]["seconds"]}s  train_fvu {fit["report"]["train_fvu"]:.4f}  '
                  f'heldout_fvu {fit["report"].get("heldout_fvu", float("nan")):.4f}  '
                  f'l0 {fit["report"]["mean_l0_train"]:.1f}  dead {fit["report"]["dead_features"]}',
                  flush=True)
        scored = score_features(fit['model'], fit['standardiser'], rows, args.contrast_frame)
        top, selection = choose_feature(scored)
        # The decoder row lives in STANDARDISED space (x_z = (x - mu)/sigma). Applying it to a
        # raw residual-stream weight would weight every dimension by 1/sigma, which is not the
        # direction the feature writes along. The raw write direction of feature j is
        # sigma * W_dec[:, j] (the mean shift is constant and does not move with the feature).
        direction_z = scored['directions'][top['feature']]
        scale = fit['standardiser'].scale.squeeze(0).to(direction_z.device)
        direction_raw = direction_z * scale
        direction_raw = direction_raw / direction_raw.norm().clamp_min(1e-8)
        axis[layer] = direction_raw.detach().cpu()
        bad_side = sorted([row for row in scored['table'] if row['cohen_d'] > 0.0],
                          key=lambda row: row['cohen_d'], reverse=True)[:12]
        # Raw-space readings: the space the edit actually applies in. The contrast axis here is the
        # unstandardised mean difference, so `cos_class_axis_raw` is the number `jdewitt/sae.py`'s
        # contract asks for (cos_to_axis(feature_direction, contrast_axis)) on the applied vector.
        raw_bad = torch.stack([r['vector'] for r in rows if r['frame'] == args.contrast_frame
                               and r['label'] == 'bad']).mean(dim=0)
        raw_good = torch.stack([r['vector'] for r in rows if r['frame'] == args.contrast_frame
                                and r['label'] == 'deliver']).mean(dim=0)
        raw_contrast = raw_bad - raw_good
        cos_class_raw = float(torch.dot(axis[layer], raw_contrast / raw_contrast.norm().clamp_min(1e-8)))
        axis_effect_d, axis_effect_auc = _standardised_effect(axis[layer], rows, args.contrast_frame)
        report['layers'][str(layer)] = {
            'fit': fit['report'], 'stats': scored['stats'], 'top_features': scored['table'][:12],
            'bad_side_features': bad_side, 'selection': selection,
            'chosen': {key: top.get(key) for key in ('feature', 'cohen_d', 'cos_class_axis', 'cos_frame_axis',
                                                     'fire_bad', 'fire_deliver', 'mean_bad', 'mean_deliver',
                                                     'mean_none')},
            'axis_raw': {'cos_class_axis_raw': cos_class_raw,
                         'cohen_d_raw': axis_effect_d, 'auc_raw': axis_effect_auc,
                         'norm': float(axis[layer].norm())},
            'null_calibration': (null_calibration(rows, args.contrast_frame, axis[layer], features,
                                                  args.null_reps, args.seed + layer)
                                 if args.null_reps > 0 else None),
            'chosen_split': split_cohen(fit['model'], fit['standardiser'], rows, top['feature'],
                                        args.contrast_frame),
            'contrast_baseline': contrast_baseline(fit['standardiser'], rows, args.contrast_frame),
        }
        print(f'  chosen feature {top["feature"]} (bad-side {selection["bad_side_available"]}): '
              f'd={top["cohen_d"]:+.2f} fire_bad={top["fire_bad"]:.2f} fire_deliver={top["fire_deliver"]:.2f} '
              f'cos(class)={top["cos_class_axis"]:+.3f} '
              f'cos(frame)={"n/a" if top["cos_frame_axis"] is None else round(top["cos_frame_axis"], 3)}',
              flush=True)

    suffix = f'-{args.tag}' if args.tag else ''
    axis_path = out / f'sae-axis{suffix}.pt'
    torch.save({'axes': axis,
                'provenance': {'method': 'sae-feature-ablation', 'records': [str(p) for p in args.records],
                               'records_sha256': [s['sha256'] for s in sources], 'layers': layers,
                               'features': features, 'expansion': args.expansion, 'l1': args.l1,
                               'steps': args.steps, 'seed': args.seed, 'device': device.type,
                               'contrast_frame': args.contrast_frame,
                               'space': 'raw residual stream: sigma * W_dec[:, j], unit norm '
                                        '(standardiser scale folded back in)',
                               'note': 'one unit-norm L1-SAE decoder direction per layer, chosen as argmax '
                                       'signed Cohen d (bad minus deliver) on the contrast frame; '
                                       'zero rows outside the band'}}, str(axis_path))
    report['axis'] = {'path': str(axis_path), 'sha256': _sha(axis_path), 'shape': list(axis.shape),
                      'nonzero_rows': sorted({int(i) for i in (axis.norm(dim=1) > 0).nonzero().flatten()}),
                      'row_norms_min': float(axis[layers].norm(dim=1).min()),
                      'row_norms_max': float(axis[layers].norm(dim=1).max())}
    report_path = out / f'sae-report{suffix}.json'
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(f'\naxis   {axis_path}\nreport {report_path}', flush=True)
    return 0


def _count_pairs(records) -> dict:
    counts: dict[str, int] = {}
    for meta, _ in records:
        key = f'{meta.get("frame")}/{meta.get("label")}'
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':
    raise SystemExit(main())
