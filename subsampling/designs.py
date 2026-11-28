"""Sampling, auxiliary predictions, and design-based variance formulas."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit


FLOOR_MIX = 0.10
PILOT_RIDGE = 4.0


@dataclass(frozen=True)
class Auxiliary:
    log_odds: np.ndarray
    second_moment: np.ndarray
    subject_sd: np.ndarray
    grid: np.ndarray
    population_means: np.ndarray

    @classmethod
    def fit(cls, history, groups, weights):
        """Fit only on historical rows. Approximate E(R²|item) with held-out rows."""
        model_count = len(history)
        correct = history.sum(axis=0, dtype=float)
        propensity = (correct + 1) / (model_count + 2)
        odds = logit(propensity)
        loo = logit((correct - history + 1) / (model_count + 1))
        calibrated = expit(loo + fit_shift(history, loo)[:, None])
        empirical_m2 = np.square(history - calibrated).mean(axis=0)
        # Shrink toward a cell mean, using subject and fixed difficulty bins.
        subject = np.searchsorted(np.cumsum([len(group) for group in groups]), np.arange(len(weights)), side="right")
        cells = 5 * subject + np.minimum((propensity * 5).astype(int), 4)
        counts = np.bincount(cells)
        cell_mean = np.bincount(cells, weights=empirical_m2)[cells] / counts[cells]
        second_moment = 0.8 * empirical_m2 + 0.2 * cell_mean
        subject_sd = np.sqrt([history[:, group].var(axis=1, ddof=1).mean() for group in groups])
        grid = np.linspace(-8, 8, 801)
        population_means = expit(grid[:, None] + odds) @ weights
        return cls(odds, second_moment, subject_sd, grid, population_means)

    def pilot(self, ids, observed):
        shift = fit_shift(observed.transpose(0, 2, 1), self.log_odds[ids][:, None, :])
        # Quantization lets sampled predictions and their population total use
        # the exact same fixed auxiliary vector; no approximate total is used.
        return np.clip(np.rint((shift - self.grid[0]) / (self.grid[1] - self.grid[0])),
                       0, len(self.grid) - 1).astype(int)

    def predict(self, ids, calibration):
        return expit(self.log_odds[ids, None] + self.grid[calibration][:, None, :])

    def with_log_odds(self, log_odds, weights):
        population_means = expit(self.grid[:, None] + log_odds) @ weights
        return Auxiliary(log_odds, self.second_moment, self.subject_sd, self.grid, population_means)


def fit_shift(observed, log_odds):
    """Regularized intercept calibration with fixed historical item logits."""
    shift = np.zeros(observed.shape[:-1])
    for _ in range(10):
        pred = expit(log_odds + shift[..., None])
        gradient = (observed - pred).sum(axis=-1) - PILOT_RIDGE * shift
        curvature = (pred * (1 - pred)).sum(axis=-1) + PILOT_RIDGE
        shift += np.clip(gradient / curvature, -1.5, 1.5)
    return shift


def allocate(budget, importance, capacity):
    """Bounded integer Neyman allocation via marginal variance reduction."""
    if not len(capacity) <= budget <= capacity.sum():
        raise ValueError("A stratified budget must cover all strata and fit the population")
    counts = np.ones_like(capacity)
    for _ in range(budget - counts.sum()):
        gain = np.where(counts < capacity, importance**2 / (counts * (counts + 1)), -1)
        counts[gain.argmax()] += 1
    return counts


def sample_wor(rng, population, count, repeats):
    return np.array([rng.choice(population, count, replace=False) for _ in range(repeats)])


def sample_residual_wr(probability, pilot, uniforms):
    """Use the proposal conditional on excluding the paid pilot items."""
    q_remaining = np.broadcast_to(probability, (len(pilot), len(probability))).copy()
    np.put_along_axis(q_remaining, pilot, 0.0, axis=1)
    q_remaining /= q_remaining.sum(axis=1, keepdims=True)
    cdf = q_remaining.cumsum(axis=1)
    # Rescale by the last CDF entry rather than introducing a jump at the tail.
    ids = np.array([np.searchsorted(row, u * row[-1], side="right") for row, u in zip(cdf, uniforms)])
    return ids, np.take_along_axis(q_remaining, ids, axis=1)


def mean_variance(values, population_size=None):
    count = values.shape[1]
    correction = 1 if population_size is None else 1 - count / population_size
    return values.mean(axis=1), correction * values.var(axis=1, ddof=1) / count


def distinct_count(ids):
    ordered = np.sort(ids, axis=1)
    return 1 + np.count_nonzero(np.diff(ordered, axis=1), axis=1)


def proposal(weights, second_moment):
    raw = weights * np.sqrt(second_moment)
    return (1 - FLOOR_MIX) * raw / raw.sum() + FLOOR_MIX * weights
