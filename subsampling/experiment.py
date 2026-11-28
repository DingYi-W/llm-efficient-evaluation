"""Run the pinned MMLU offline benchmark with shared question sets across targets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from .designs import (
    Auxiliary, allocate, distinct_count, mean_variance, proposal, sample_residual_wr, sample_wor,
)
from .metrics import Measured, score, score_pairs, score_ranking


BUDGETS = (100, 200, 500, 1000, 2000)
BATCH = 24


def srs_scores(observed, weights, ids, auxiliary):
    n_items = len(weights)
    mass = n_items * weights[ids, None]
    mean, variance = mean_variance(mass * observed, n_items)
    yield "uniform_wor", mean, variance
    for name, prediction in auxiliary.items():
        correction, variance = mean_variance(mass * (observed - prediction[ids, None]), n_items)
        yield name, weights @ prediction + correction, variance


def stratified(rng, labels, groups, weights, counts, repeats):
    mean = np.zeros((repeats, labels.shape[1]))
    variance = np.zeros_like(mean)
    for group, count in zip(groups, counts):
        value = labels[sample_wor(rng, group, count, repeats)]
        mass = weights[group].sum()
        mean += mass * value.mean(axis=1)
        if count > 1:
            component = value.var(axis=1, ddof=1) / count
        else:
            # Conservative finite-population bound for a binary outcome.
            component = len(group) / (4 * (len(group) - 1))
        variance += mass**2 * (1 - count / len(group)) * component
    return mean, variance


def control_variate(labels, weights, aux, pilot, observed_pilot, calibration, ids, prob=None):
    pilot_residual = observed_pilot - aux.predict(pilot, calibration)
    base = aux.population_means[calibration] + (weights[pilot, None] * pilot_residual).sum(axis=1)
    observed = labels[ids]
    residual = observed - aux.predict(ids, calibration)
    if prob is None:
        n_left = len(weights) - pilot.shape[1]
        mean, variance = mean_variance(n_left * weights[ids, None] * residual, n_left)
    else:
        mean, variance = mean_variance((weights[ids] / prob)[..., None] * residual)
    return base + mean, variance


def anchors(history, weights, budget, seed):
    """Rebuild tinyBenchmarks correctness anchors on historical models only."""
    representations = np.ascontiguousarray(history.T, dtype=np.float32)
    kmeans = MiniBatchKMeans(n_clusters=budget, random_state=seed, n_init=1,
                            batch_size=1024, max_iter=40, max_no_improvement=12)
    cluster = kmeans.fit_predict(representations)
    distance = np.square(representations - kmeans.cluster_centers_[cluster]).sum(axis=1)
    closest = np.lexsort((np.arange(len(cluster)), distance, cluster))
    occupied, start = np.unique(cluster[closest], return_index=True)
    anchor_ids = closest[start]
    mass = np.bincount(cluster, weights=weights, minlength=budget)[occupied]
    return anchor_ids, mass


def run_budget(history, labels, weights, groups, aux, budget, repeats, seed, analysis):
    n_items = len(weights)
    capacity = np.array([len(group) for group in groups])
    p = proposal(weights, aux.second_moment)
    macro_cdf = weights.cumsum()
    equal_counts = allocate(budget, np.ones(len(groups)), capacity)
    neyman_counts = allocate(budget, aux.subject_sd, capacity)
    pilot_n = min(budget // 5, 50)
    base = expit(aux.log_odds)
    predictions = {"ma_wor": base}
    wrong_aux = None
    if analysis == "primary":
        predictions.update(ma_overconfident=expit(3 * aux.log_odds + 1), ma_reversed=1 - base)
        wrong_aux = aux.with_log_odds(-aux.log_odds, weights)
    out = {}
    rng = np.random.default_rng(np.random.SeedSequence([seed, budget]))

    for start in range(0, repeats, BATCH):
        batch = min(BATCH, repeats - start)

        def add(method, mean, variance, unique=budget, pilot=0):
            if method not in out:
                out[method] = Measured.empty(repeats, labels.shape[1], pilot, budget)
            out[method].record(start, batch, mean, variance, unique)

        wor = sample_wor(rng, n_items, budget, batch)
        for name, mean, variance in srs_scores(labels[wor], weights, wor, predictions):
            add(name, mean, variance)

        u = rng.random((batch, budget))
        wr = (u * n_items).astype(int)
        add("uniform_wr", *mean_variance(n_items * weights[wr, None] * labels[wr]), distinct_count(wr))
        macro = np.searchsorted(macro_cdf, u * macro_cdf[-1], side="right")
        add("macro_wr", *mean_variance(labels[macro]), distinct_count(macro))

        pilot = wor[:, :pilot_n]
        pilot_labels = labels[pilot]
        calibration = aux.pilot(pilot, pilot_labels)
        tail = wor[:, pilot_n:]
        add("pilot_ma_wor", *control_variate(labels, weights, aux, pilot, pilot_labels, calibration, tail),
            budget, pilot_n)
        for name, q in (("pilot_ma_macro_wr", weights), ("optimal_residual_wr", p)):
            ids, prob = sample_residual_wr(q, pilot, u[:, pilot_n:])
            add(name, *control_variate(labels, weights, aux, pilot, pilot_labels, calibration, ids, prob),
                pilot_n + distinct_count(ids), pilot_n)
        if wrong_aux is not None:
            wrong_calibration = wrong_aux.pilot(pilot, pilot_labels)
            add("ors_reversed", *control_variate(labels, weights, wrong_aux, pilot, pilot_labels,
                                                wrong_calibration, ids, prob), pilot_n + distinct_count(ids), pilot_n)

        # Reserve these streams in both transfer arms for matched randomness.
        strat_seed = rng.integers(2**31, size=2)
        if analysis == "transfer":
            continue
        for name, counts, stratum_seed in zip(("stratified", "neyman"),
                                               (equal_counts, neyman_counts), strat_seed):
            add(name, *stratified(np.random.default_rng(stratum_seed), labels, groups, weights, counts, batch))

    if analysis == "primary":
        ids, mass = anchors(history, weights, budget, seed)
        fixed = Measured.empty(1, labels.shape[1], 0, budget)
        fixed.record(0, 1, mass @ labels[ids], np.nan, len(ids))
        out["correctness_anchors"] = fixed
    return out


def run(data_dir, output, budgets, repeats, seed):
    started = perf_counter()
    data = data_dir / "processed"
    with np.load(data / "mmlu.npz") as matrix:
        scores = matrix["scores"]
    models = pd.read_csv(data / "models.csv", keep_default_na=False)
    items = pd.read_csv(data / "items.csv")
    weights = items.subject_macro_weight.to_numpy()
    weights /= weights.sum()
    groups = list(items.groupby("subject", sort=False).indices.values())
    history_index = (models.split == "historical").to_numpy()
    target_index = (models.split == "target").to_numpy()
    train_publishers = set(models.loc[history_index, "publisher"])
    transfer_index = target_index & models.publisher.isin(train_publishers).to_numpy()
    transfer_publishers = set(models.loc[transfer_index, "publisher"])
    restricted_index = history_index & ~models.publisher.isin(transfer_publishers).to_numpy()
    metrics, pairs, rankings = [], [], []
    partitions = (("temporal", history_index, target_index, "primary"),
                  ("publisher_reference", history_index, transfer_index, "transfer"),
                  ("publisher_holdout", restricted_index, transfer_index, "transfer"))
    partition_log = []
    output.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=2):
        for name, historical, targets, analysis in partitions:
            if analysis == "transfer" and not targets.any():
                raise ValueError("No target publishers overlap historical publishers")
            history = scores[historical]
            labels = np.ascontiguousarray(scores[targets].T)
            target_names = models.loc[targets, "model"].to_numpy()
            aux = Auxiliary.fit(history, groups, weights)
            partition_log.append({"split": name, "historical": len(history), "target": len(target_names)})
            for budget in budgets:
                measured = run_budget(history, labels, weights, groups, aux, budget, repeats, seed, analysis)
                # Full target vectors first enter the estimator evaluation here.
                truth = weights @ labels
                for method, values in measured.items():
                    keys = {"split": name, "budget": budget, "method": method}
                    metrics.append(score(values, target_names, truth, keys))
                    if analysis == "primary":
                        pairs.append(score_pairs(values, target_names, truth, keys))
                        rankings.append(score_ranking(values, truth, keys))
                print(f"{name} n={budget} complete ({perf_counter() - started:.1f}s)", flush=True)

    from .metrics import write_results

    write_results(output, metrics, pairs, rankings)
    info = {"seed": seed, "repeats": repeats, "budgets": list(budgets), "partitions": partition_log,
            "transfer_publishers": sorted(transfer_publishers), "runtime_seconds": round(perf_counter() - started, 2)}
    (output / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/recomputed"))
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS, choices=BUDGETS)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20241118)
    args = parser.parse_args()
    if args.repeats < 2 or args.seed < 0 or len(set(args.budgets)) != len(args.budgets):
        parser.error("Use at least 2 repeats, a nonnegative seed, and distinct budgets")
    run(args.data_dir, args.output, sorted(args.budgets), args.repeats, args.seed)
