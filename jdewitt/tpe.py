# SPDX-License-Identifier: AGPL-3.0-or-later
"""A small Tree-structured Parzen Estimator over a declared candidate space.

The competitor set (Heretic, abliterix, heretic-gguf) drives its search with Optuna's
TPE. This module is the same idea without the dependency: numpy plus the stdlib, no
study database, no sampler cursor, no pickle. It is deliberately small and testable:

  * the space is a list of **numeric** dimensions (optionally log-scaled or integer)
    and **categorical** ones. It is the caller's declared space, not a free box: the
    caller projects a proposal back onto the candidates the writer can actually store;
  * observed trials are split into *good* and *bad* by the caller's rank key (the same
    lexicographic key the multi-fidelity search already sorts by), the best
    ``ceil(gamma * n)`` trials forming the good set;
  * each set is modelled as a product of one-dimensional Parzen windows over the
    numeric dimensions -- a Gaussian mixture at the observed points with a per-dimension
    bandwidth from Scott's rule -- and as Laplace-smoothed frequency tables over the
    categorical ones;
  * the next candidate is the draw, among ``draws`` samples from the good density, that
    maximises ``log p_good - log p_bad``. That ratio is the whole TPE criterion; it
    concentrates proposals where the good trials are and away from the bad ones;
  * exploration is a decaying uniform mixture: the chance of ignoring the ratio and
    sampling the box uniformly falls linearly from 1.0 at the end of the startup phase
    to ``min_exploration`` at ``exploration_trials`` observations, so early trials cover
    the space and late trials exploit the split. Everything is drawn from one seeded
    ``numpy.random.Generator``, so a fixed seed replays exactly.

Degenerate data is not an error. When every observed score is identical the split
carries no preference, ``preference()`` says so, and ``propose`` keeps sampling
uniformly instead of inventing a direction from ties.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ALGORITHM = 'numpy-tpe-v1'
_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class Numeric:
    """One continuous dimension. ``log`` spaces the KDE and the samples logarithmically."""
    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False

    def as_dict(self):
        return {'kind': 'numeric', 'name': self.name, 'low': self.low, 'high': self.high,
                'log': self.log, 'integer': self.integer}


@dataclass(frozen=True)
class Categorical:
    """One categorical dimension: a declared, finite set of string choices."""
    name: str
    choices: tuple

    def as_dict(self):
        return {'kind': 'categorical', 'name': self.name, 'choices': list(self.choices)}


def validate_dimensions(dimensions):
    """Refuse a space a sampler could not walk, before any trial is spent."""
    dimensions = list(dimensions)
    if not dimensions:
        raise ValueError('TPE needs at least one declared dimension: an empty search space '
                         'has nothing to propose')
    names = []
    for dimension in dimensions:
        if not isinstance(dimension, (Numeric, Categorical)):
            raise ValueError(f'{dimension!r} is not a Numeric or Categorical dimension')
        if not isinstance(dimension.name, str) or not dimension.name.strip():
            raise ValueError('every dimension needs a non-empty string name')
        if dimension.name in names:
            raise ValueError(f'duplicate dimension name {dimension.name!r}')
        names.append(dimension.name)
        if isinstance(dimension, Numeric):
            for bound in (dimension.low, dimension.high):
                if type(bound) not in (int, float) or not math.isfinite(bound):
                    raise ValueError(f'{dimension.name}: bounds must be finite numbers')
            if not dimension.low < dimension.high:
                raise ValueError(f'{dimension.name}: low {dimension.low} is not below high '
                                 f'{dimension.high}')
            if dimension.log and dimension.low <= 0:
                raise ValueError(f'{dimension.name}: a log-scaled dimension needs low > 0')
        else:
            choices = tuple(dimension.choices)
            if not choices:
                raise ValueError(f'{dimension.name}: a categorical dimension needs at least '
                                 'one declared choice')
            if len(set(choices)) != len(choices):
                raise ValueError(f'{dimension.name}: choices repeat')
            if any(not isinstance(choice, str) or not choice.strip() for choice in choices):
                raise ValueError(f'{dimension.name}: choices must be non-empty strings')
    return dimensions


def _order_key(score):
    """Sortable key for a scalar or a tuple score; NaN sorts last, None is +inf."""
    if isinstance(score, (tuple, list)):
        return tuple(_order_key(part) for part in score)
    if score is None:
        return float('inf')
    value = float(score)
    return float('inf') if math.isnan(value) else value


def _hashable(score):
    if isinstance(score, (tuple, list)):
        return tuple(_hashable(part) for part in score)
    if score is None:
        return float('inf')
    value = float(score)
    return float('inf') if math.isnan(value) else value


def _logsumexp(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return -math.inf
    top = float(values.max())
    if not math.isfinite(top):
        return top
    return top + float(np.log(np.exp(values - top).sum()))


def _reflect(values, low, high):
    """Reflect a sample back into [low, high]; keeps the density honest at the edges."""
    span = high - low
    if span <= 0:
        return np.full_like(values, low)
    out = (values - low) % (2.0 * span)
    out = np.where(out > span, 2.0 * span - out, out)
    return out + low


class TPESampler:
    """Seeded, dependency-free TPE. ``observe`` then ``propose``; no hidden state on disk."""

    def __init__(self, dimensions, *, seed=0, startup=10, gamma=0.25, draws=24,
                 exploration_trials=None, min_exploration=0.05, prior_weight=0.1,
                 bandwidth_floor=0.2):
        self.dimensions = validate_dimensions(dimensions)
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        if type(startup) is not int or startup < 1:
            raise ValueError('startup must be a positive integer')
        if type(draws) is not int or draws < 1:
            raise ValueError('draws must be a positive integer')
        if exploration_trials is None:
            # Decay within one more startup block: the sampler should be exploiting well
            # before the caller's budget is spent, not after it.
            exploration_trials = 2 * startup
        if type(exploration_trials) is not int or exploration_trials <= startup:
            raise ValueError('exploration_trials must be an integer above startup: the decay '
                             'runs from the end of startup to that observation count')
        if not 0.0 <= float(min_exploration) < 1.0:
            raise ValueError('min_exploration must be in [0, 1)')
        if not 0.0 < float(gamma) < 1.0:
            raise ValueError('gamma must be in (0, 1): the good set is a proper fraction')
        self.seed = int(seed)
        self.startup = int(startup)
        self.gamma = float(gamma)
        self.draws = int(draws)
        self.exploration_trials = int(exploration_trials)
        self.min_exploration = float(min_exploration)
        if not 0.0 <= float(prior_weight) < 1.0:
            raise ValueError('prior_weight must be in [0, 1)')
        if not 0.0 < float(bandwidth_floor) < 1.0:
            raise ValueError('bandwidth_floor must be in (0, 1): a unit-space window wider than '
                             'the box is uniform, not a KDE')
        self.prior_weight = float(prior_weight)
        self.bandwidth_floor = float(bandwidth_floor)
        self._rng = np.random.default_rng(self.seed)
        self._history = []
        self._proposals = []

    # ------------------------------------------------------------------ settings
    def settings(self):
        return {'algorithm': ALGORITHM, 'seed': self.seed, 'startup_trials': self.startup,
                'gamma': self.gamma, 'draws': self.draws,
                'exploration_trials': self.exploration_trials,
                'min_exploration': self.min_exploration,
                'prior_weight': self.prior_weight,
                'bandwidth_floor': self.bandwidth_floor,
                'dimensions': [dimension.as_dict() for dimension in self.dimensions]}

    @property
    def observations(self):
        return [dict(row) for row in self._history]

    def proposal_history(self):
        return [dict(row) for row in self._proposals]

    # ------------------------------------------------------------------- encode
    def _numeric(self):
        return [dimension for dimension in self.dimensions if isinstance(dimension, Numeric)]

    def _categorical(self):
        return [dimension for dimension in self.dimensions if isinstance(dimension, Categorical)]

    def _encode(self, dimension, value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{dimension.name}: value {value!r} is not a finite number')
        if not dimension.low <= float(value) <= dimension.high:
            raise ValueError(f'{dimension.name}: value {value} is outside '
                             f'[{dimension.low}, {dimension.high}]')
        scaled = math.log(float(value)) if dimension.log else float(value)
        low = math.log(dimension.low) if dimension.log else float(dimension.low)
        high = math.log(dimension.high) if dimension.log else float(dimension.high)
        return (scaled - low) / (high - low)

    def _decode(self, dimension, unit):
        unit = float(min(1.0, max(0.0, unit)))
        low = math.log(dimension.low) if dimension.log else float(dimension.low)
        high = math.log(dimension.high) if dimension.log else float(dimension.high)
        value = low + unit * (high - low)
        value = math.exp(value) if dimension.log else value
        if dimension.integer:
            value = int(round(min(dimension.high, max(dimension.low, value))))
        return value

    # ------------------------------------------------------------------ observe
    def observe(self, values, score):
        """Record one evaluated trial. ``score`` is minimized; a tuple is compared lexicographically."""
        if not isinstance(values, dict):
            raise ValueError('observe wants the parameter dict that produced the score')
        row = {}
        for dimension in self.dimensions:
            if dimension.name not in values:
                raise ValueError(f'observed trial is missing {dimension.name!r}')
            value = values[dimension.name]
            if isinstance(dimension, Categorical):
                if value not in dimension.choices:
                    raise ValueError(f'{dimension.name}: observed {value!r} is not a declared '
                                     f'choice {list(dimension.choices)}')
                row[dimension.name] = value
            else:
                self._encode(dimension, value)  # validates range and type
                row[dimension.name] = value
        self._history.append({'values': row, 'score': score})
        return row

    # --------------------------------------------------------------------- split
    def _split(self):
        """Indices of the good and bad sets, and whether the scores express any preference."""
        n = len(self._history)
        keys = [_order_key(row['score']) for row in self._history]
        distinct = len({_hashable(row['score']) for row in self._history})
        preferred = distinct > 1 and n >= 2
        if not preferred:
            return list(range(n)), [], False
        order = sorted(range(n), key=lambda index: keys[index])
        good_count = max(1, min(n - 1, int(math.ceil(self.gamma * n))))
        return order[:good_count], order[good_count:], True

    def preference(self):
        """What the observed scores support, stated instead of implied.

        A run whose scores are all equal has no good/bad split to learn from; saying so
        is the honest answer, and ``propose`` falls back to uniform sampling.
        """
        scores = [row['score'] for row in self._history]
        distinct = len({_hashable(score) for score in scores})
        good, bad, preferred = self._split()
        spread = None
        if scores and all(not isinstance(score, (tuple, list)) for score in scores):
            finite = [float(score) for score in scores if score is not None and math.isfinite(float(score))]
            spread = None if not finite else float(max(finite) - min(finite))
        reason = None
        if not scores:
            reason = 'no observations yet; the sampler has no preference to report'
        elif not preferred:
            reason = ('all observed scores are equal; the good/bad split carries no preference '
                      'and proposals stay uniform')
        if spread is None and scores and isinstance(scores[0], (tuple, list)):
            width = min(len(score) for score in scores)
            components = []
            for index in range(width):
                values = [float(score[index]) for score in scores]
                finite = [value for value in values if math.isfinite(value)]
                components.append(None if not finite else
                                  round(max(finite) - min(finite), 6))
            spread = components
        return {'preferred': preferred, 'observations': len(scores), 'distinct_scores': distinct,
                'good': len(good), 'bad': len(bad), 'spread': spread, 'reason': reason}

    # ------------------------------------------------------------------- density
    def _bandwidths(self, good_rows):
        """Scott's rule per numeric dimension, in the unit-coded space."""
        numeric = self._numeric()
        if not numeric:
            return np.zeros(0)
        points = np.array([[self._encode(dimension, row[dimension.name]) for dimension in numeric]
                           for row in good_rows], dtype=np.float64)
        count, width = points.shape
        sigma = points.std(axis=0, ddof=0) if count > 1 else np.zeros(width)
        factor = count ** (-1.0 / (width + 4.0))
        bandwidth = sigma * factor
        # A dimension whose good trials coincide has sigma 0: a delta window would make the
        # density infinite at that point and zero everywhere else, pinning the sampler to a
        # corner it can never leave. A floor keeps the window a proper density, and the
        # uniform prior in ``_log_density`` keeps a little mass everywhere.
        return np.maximum(bandwidth, self.bandwidth_floor)

    def _numeric_points(self, rows):
        numeric = self._numeric()
        if not numeric:
            return np.zeros((len(rows), 0))
        return np.array([[self._encode(dimension, row[dimension.name]) for dimension in numeric]
                         for row in rows], dtype=np.float64)

    def _log_density(self, points, bandwidth, sample):
        """log of the equal-weight Gaussian mixture at ``sample`` (unit space).

        A uniform prior component (``prior_weight``) keeps a little mass everywhere, so a
        collapsed good set cannot make the density zero in a region the sampler should
        still be able to reach. It is the same guard Optuna calls ``consider_prior``.
        """
        if points.size == 0:
            return -math.inf
        z = (sample[None, :] - points) / bandwidth[None, :]
        terms = (-0.5 * (z * z).sum(axis=1) - np.log(bandwidth).sum()
                 - 0.5 * points.shape[1] * _LOG_2PI - math.log(len(points)))
        log_kde = _logsumexp(terms)
        weight = self.prior_weight
        if weight <= 0.0:
            return log_kde
        return float(np.logaddexp(math.log1p(-weight) + log_kde, math.log(weight)))

    def _categorical_ratio(self, good_rows, bad_rows):
        """Laplace-smoothed log p_good - log p_bad per categorical dimension."""
        table = {}
        for dimension in self._categorical():
            choices = list(dimension.choices)
            alpha = 1.0
            good_counts = {choice: 0 for choice in choices}
            bad_counts = {choice: 0 for choice in choices}
            for row in good_rows:
                good_counts[row[dimension.name]] += 1
            for row in bad_rows:
                bad_counts[row[dimension.name]] += 1
            good_total = len(good_rows) + alpha * len(choices)
            bad_total = len(bad_rows) + alpha * len(choices)
            table[dimension.name] = {
                'good': {choice: (good_counts[choice] + alpha) / good_total for choice in choices},
                'bad': {choice: (bad_counts[choice] + alpha) / bad_total for choice in choices},
                'choices': choices}
        return table

    # ----------------------------------------------------------------- sampling
    def _uniform(self):
        values = {}
        for dimension in self.dimensions:
            if isinstance(dimension, Categorical):
                values[dimension.name] = str(self._rng.choice(dimension.choices))
            else:
                values[dimension.name] = self._decode(dimension, self._rng.random())
        return values

    def _sample_good(self, good_rows, bandwidth, categorical):
        values = {}
        numeric = self._numeric()
        points = self._numeric_points(good_rows)
        if numeric:
            anchor = int(self._rng.integers(0, len(good_rows)))
            noise = self._rng.normal(size=len(numeric)) * bandwidth
            sample = _reflect(points[anchor] + noise, 0.0, 1.0)
            for position, dimension in enumerate(numeric):
                values[dimension.name] = self._decode(dimension, float(sample[position]))
        for dimension in self._categorical():
            choices = categorical[dimension.name]['choices']
            probabilities = np.array([categorical[dimension.name]['good'][choice]
                                      for choice in choices], dtype=np.float64)
            probabilities /= probabilities.sum()
            values[dimension.name] = str(self._rng.choice(choices, p=probabilities))
        return values

    def _ratio(self, values, good_points, bad_points, good_bw, bad_bw, categorical):
        numeric = self._numeric()
        ratio = 0.0
        if numeric:
            sample = np.array([self._encode(dimension, values[dimension.name])
                               for dimension in numeric], dtype=np.float64)
            ratio += self._log_density(good_points, good_bw, sample)
            ratio -= self._log_density(bad_points, bad_bw, sample)
        for dimension in self._categorical():
            entry = categorical[dimension.name]
            choice = values[dimension.name]
            ratio += math.log(entry['good'][choice]) - math.log(entry['bad'][choice])
        return float(ratio)

    def _exploration(self, observations):
        """Linear decay from 1.0 at startup to ``min_exploration``; monotone, deterministic."""
        if observations <= self.startup:
            return 1.0
        remaining = max(0, self.exploration_trials - self.startup)
        if remaining == 0:
            return self.min_exploration
        fraction = min(1.0, (observations - self.startup) / remaining)
        return float(1.0 - fraction * (1.0 - self.min_exploration))

    # ------------------------------------------------------------------- propose
    def propose(self):
        """Return ``(values, info)``. ``info`` is JSON-safe and goes into the manifest."""
        good, bad, preferred = self._split()
        observations = len(self._history)
        exploration = self._exploration(observations)
        if not preferred or observations < self.startup:
            mode = 'startup' if observations < self.startup else 'uniform-degenerate'
            values = self._uniform()
            info = {'index': observations, 'mode': mode, 'exploration': exploration,
                    'good': len(good), 'bad': len(bad), 'ratio': None,
                    'preferred': preferred}
        elif float(self._rng.random()) < exploration:
            values = self._uniform()
            info = {'index': observations, 'mode': 'explore', 'exploration': exploration,
                    'good': len(good), 'bad': len(bad), 'ratio': None, 'preferred': True}
        else:
            good_rows = [self._history[index]['values'] for index in good]
            bad_rows = [self._history[index]['values'] for index in bad]
            good_bw = self._bandwidths(good_rows)
            bad_bw = self._bandwidths(bad_rows)
            good_points = self._numeric_points(good_rows)
            bad_points = self._numeric_points(bad_rows)
            categorical = self._categorical_ratio(good_rows, bad_rows)
            best_values = None
            best_ratio = -math.inf
            for _ in range(self.draws):
                candidate = self._sample_good(good_rows, good_bw, categorical)
                ratio = self._ratio(candidate, good_points, bad_points, good_bw, bad_bw,
                                    categorical)
                if ratio > best_ratio:
                    best_values, best_ratio = candidate, ratio
            values = best_values
            info = {'index': observations, 'mode': 'tpe', 'exploration': exploration,
                    'good': len(good), 'bad': len(bad),
                    'ratio': best_ratio if math.isfinite(best_ratio) else None,
                    'preferred': True}
        info['values'] = dict(values)
        self._proposals.append(info)
        return values, info
