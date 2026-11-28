"""Metrics over repeated sampling designs and fixed anchor panels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


Z95 = norm.ppf(0.975)
STRESS = ("ma_overconfident", "ma_reversed", "ors_reversed")


@dataclass
class Measured:
    estimate: np.ndarray
    variance: np.ndarray
    unique: np.ndarray
    pilot: int
    budget: int

    @classmethod
    def empty(cls, repeats, models, pilot, budget):
        return cls(np.empty((repeats, models)), np.empty((repeats, models)), np.empty(repeats), pilot, budget)

    def record(self, start, count, mean, variance, unique):
        rows = slice(start, start + count)
        self.estimate[rows] = mean
        self.variance[rows] = variance
        self.unique[rows] = unique


def score(values, models, truth, keys):
    error = values.estimate - truth
    squared = error**2
    repeats = len(error)
    has_ci = np.isfinite(values.variance).all()
    half_width = Z95 * np.sqrt(values.variance)
    return pd.DataFrame({
        **keys, "model": models, "truth": truth, "repeats": repeats,
        "bias": error.mean(axis=0) if repeats > 1 else np.nan,
        "mean_error": error.mean(axis=0),
        "variance": error.var(axis=0, ddof=1) if repeats > 1 else np.nan,
        "bias_mcse": error.std(axis=0, ddof=1) / np.sqrt(repeats) if repeats > 1 else np.nan,
        "mse": squared.mean(axis=0), "rmse": np.sqrt(squared.mean(axis=0)),
        "mae": np.abs(error).mean(axis=0),
        "coverage_95": (np.abs(error) <= half_width).mean(axis=0) if has_ci else np.nan,
        "ci_length_95": 2 * half_width.mean(axis=0),
        "mean_unique": values.unique.mean(), "min_unique": values.unique.min(),
        "max_unique": values.unique.max(), "pilot_draws": values.pilot,
        "actual_draws": values.budget if repeats > 1 else values.unique[0],
    })


def score_pairs(values, models, truth, keys):
    rows, cols = np.triu_indices(len(models), k=1)
    error = values.estimate - truth
    error_mean = error.mean(axis=0)
    mse = (error**2).mean(axis=0)
    delta = truth[rows] - truth[cols]
    blocks = []
    for start in range(0, len(rows), 256):
        sub = slice(start, start + 256)
        left, right = rows[sub], cols[sub]
        gap_error = error[:, left] - error[:, right]
        gap = delta[sub]
        estimated_gap = values.estimate[:, left] - values.estimate[:, right]
        direction = np.sign(np.where(np.abs(estimated_gap) <= 1e-12, 0, estimated_gap))
        sign_accuracy = (direction == np.sign(gap)).mean(axis=0)
        blocks.append(pd.DataFrame({
            **keys, "model_a": models[left], "model_b": models[right], "true_gap": gap,
            "gap_mean_error": gap_error.mean(axis=0), "gap_mse": (gap_error**2).mean(axis=0),
            "independent_gap_mse": mse[left] + mse[right] - 2 * error_mean[left] * error_mean[right]
            if len(error) > 1 else np.nan,
            "sign_accuracy": np.where(np.abs(gap) > 1e-12, sign_accuracy, np.nan),
        }))
    return pd.concat(blocks, ignore_index=True)


def score_ranking(values, truth, keys):
    truth_ranks = rankdata(truth)
    ranks = rankdata(values.estimate, axis=1)
    centered = ranks - ranks.mean(axis=1, keepdims=True)
    true_centered = truth_ranks - truth_ranks.mean()
    denominator = np.linalg.norm(centered, axis=1) * np.linalg.norm(true_centered)
    rho = np.divide(centered @ true_centered, denominator,
                    out=np.full(len(ranks), np.nan), where=denominator > 0)
    k = min(10, len(truth))
    truth_top = np.argsort(-truth, kind="stable")[:k]
    estimated_top = np.argsort(-values.estimate, axis=1, kind="stable")[:, :k]
    overlap = np.isin(estimated_top, truth_top).mean(axis=1)
    finite = rho[np.isfinite(rho)]
    return {**keys, "repeats": len(rho), "defined_spearman_repeats": len(finite),
            "spearman_mean": finite.mean() if len(finite) else np.nan,
            "spearman_p05": np.quantile(finite, .05) if len(finite) > 1 else np.nan,
            "top10_overlap": overlap.mean()}


def write_results(output, metrics, pairs, rankings):
    per_model = pd.concat(metrics, ignore_index=True)
    groups = ["split", "budget", "method"]
    aggregate = per_model.groupby(groups, sort=False).agg(
        models=("model", "size"), repeats=("repeats", "first"), bias=("bias", "mean"),
        mean_abs_model_bias=("bias", lambda x: x.abs().mean()), mean_error=("mean_error", "mean"),
        variance=("variance", "mean"), mse=("mse", "mean"), mae=("mae", "mean"),
        coverage_95=("coverage_95", "mean"), ci_length_95=("ci_length_95", "mean"),
        mean_unique=("mean_unique", "mean"), min_unique=("min_unique", "min"),
        max_unique=("max_unique", "max"), pilot_draws=("pilot_draws", "first"),
        actual_draws=("actual_draws", "first"),
    ).reset_index()
    aggregate["rmse"] = np.sqrt(aggregate.mse)
    for frame, join_keys in ((aggregate, ["split", "budget"]), (per_model, ["split", "budget", "model"])):
        baseline = frame.loc[frame.method == "uniform_wor"].set_index(join_keys)
        index = pd.MultiIndex.from_frame(frame[join_keys])
        frame["relative_efficiency_mse"] = baseline.mse.reindex(index).to_numpy() / frame.mse
        frame["relative_efficiency_variance"] = baseline.variance.reindex(index).to_numpy() / frame.variance
    aggregate.to_csv(output / "summary.csv", index=False, float_format="%.10g")
    per_model.to_csv(output / "per_model.csv", index=False, float_format="%.10g")
    aggregate.loc[aggregate.method.isin(("uniform_wor", "ma_wor", "optimal_residual_wr", *STRESS)) &
                  aggregate.split.eq("temporal")].to_csv(output / "misspecification.csv", index=False)
    aggregate.loc[aggregate.split.str.startswith("publisher_")].to_csv(output / "transfer.csv", index=False)
    pd.DataFrame(rankings).to_csv(output / "rankings.csv", index=False, float_format="%.10g")

    pair_table = pd.concat(pairs, ignore_index=True)
    pair_table["gap_band"] = pd.cut(pair_table.true_gap.abs(), [0, .01, .03, np.inf],
                                   labels=["0-1 pp", "1-3 pp", ">3 pp"], include_lowest=True)
    pair_table.to_csv(output / "per_pair.csv.gz", index=False, float_format="%.8g",
                      compression={"method": "gzip", "mtime": 0})
    all_gaps = pair_table.assign(gap_band="all")
    bands = pd.concat((pair_table, all_gaps), ignore_index=True)
    gap_summary = bands.groupby([*groups, "gap_band"], sort=False, observed=True).agg(
        pairs=("true_gap", "size"), mse=("gap_mse", "mean"),
        independent_mse=("independent_gap_mse", "mean"), sign_accuracy=("sign_accuracy", "mean"),
    ).reset_index()
    gap_summary["rmse"] = np.sqrt(gap_summary.mse)
    gap_summary["independent_rmse"] = np.sqrt(gap_summary.independent_mse)
    gap_summary.to_csv(output / "pair_summary.csv", index=False, float_format="%.10g")
