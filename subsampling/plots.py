"""Render publication-ready evaluation figures from the result tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import pandas as pd


METHODS = {
    "uniform_wor": ("Uniform WOR", "#546276", "o", "--"),
    "uniform_wr": ("Uniform WR", "#8e96a6", "x", ":"),
    "macro_wr": ("Subject-balanced WR", "#9b6cab", "^", ":"),
    "stratified": ("Stratified", "#cc9000", "v", "--"),
    "neyman": ("Neyman", "#a55119", "s", "-"),
    "ma_wor": ("Model-assisted WOR", "#2878a6", "s", "--"),
    "pilot_ma_wor": ("Pilot model-assisted WOR", "#205f93", "P", "-."),
    "pilot_ma_macro_wr": ("Pilot model-assisted macro WR", "#45a5c6", "d", "--"),
    "optimal_residual_wr": ("Optimal residual WR", "#008267", "o", "-"),
    "correctness_anchors": ("Correctness anchors", "#353146", "*", ":"),
    "ma_overconfident": ("MA WOR, overconfident", "#ce7637", "^", "-."),
    "ma_reversed": ("MA WOR, reversed", "#b13e53", "x", "--"),
    "ors_reversed": ("Optimal residual WR, reversed", "#772f72", "X", "-."),
}
KEY_METHODS = ("uniform_wor", "neyman", "ma_wor", "pilot_ma_macro_wr",
               "optimal_residual_wr", "correctness_anchors")


def set_theme():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": "#27384a",
        "text.color": "#122438", "figure.facecolor": "white", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#a2adba", "xtick.color": "#34465b",
        "ytick.color": "#34465b", "grid.color": "#e1e8ee", "grid.linewidth": .8,
        "axes.axisbelow": True, "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def draw(ax, table, methods, metric, *, x="budget", scale=1):
    for method in methods:
        part = table.loc[table.method.eq(method)].sort_values("budget")
        if part.empty:
            continue
        label, color, marker, line = METHODS[method]
        ax.plot(part[x], scale * part[metric], label=label, color=color, marker=marker,
                linestyle=line, markersize=7 if marker == "*" else 5,
                linewidth=2.6 if method == "optimal_residual_wr" else 1.6)
    ax.set_xscale("log")
    ax.set_xticks(sorted(table.budget.unique()))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.grid(axis="y")


def finish(fig, axs, folder, name, subtitle, *, columns=3, xlabel="Planned draws per target model"):
    if isinstance(xlabel, str):
        xlabel = [xlabel] * len(axs)
    for ax, label in zip(axs, xlabel):
        ax.set_xlabel(label, labelpad=7)
    handles = {}
    for ax in axs:
        for line, label in zip(*ax.get_legend_handles_labels()):
            handles[label] = line
    fig.legend(handles.values(), handles.keys(), loc="lower center", bbox_to_anchor=(.5, .065),
               frameon=False, ncol=columns, columnspacing=1.6)
    fig.text(.5, .036, subtitle, ha="center", color="#546276", fontsize=8.5)
    fig.subplots_adjust(left=.081, right=.985, top=.82, bottom=.32, wspace=.33)
    for suffix in ("png", "svg"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=240, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)


def plots(results, folder):
    set_theme()
    folder.mkdir(parents=True, exist_ok=True)
    all_metrics = pd.read_csv(results / "summary.csv")
    main = all_metrics.loc[all_metrics.split.eq("temporal")]

    fig, axs = plt.subplots(1, 3, figsize=(13.6, 5.3))
    fig.suptitle("MMLU score estimation under a fixed draw budget", fontsize=19, fontweight="bold")
    interval_methods = KEY_METHODS[:-1]
    draw(axs[0], main, (*interval_methods, "correctness_anchors"), "rmse", scale=100)
    axs[0].set(title="Estimation error", ylabel="RMSE (percentage points)")
    draw(axs[1], main, interval_methods, "coverage_95")
    axs[1].axhline(.95, color="#77818b", linewidth=1.15, linestyle=":")
    axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    axs[1].set(title="Interval coverage", ylabel="Empirical coverage")
    draw(axs[2], main, interval_methods, "ci_length_95", scale=100)
    axs[2].set(title="95% interval width", ylabel="Mean width (percentage points)")
    finish(fig, axs, folder, "01_accuracy_and_intervals",
           "100 held-out models. Fixed anchors have one estimate per model and no design-based interval.")

    fig, axs = plt.subplots(1, 2, figsize=(11.3, 5.2))
    fig.suptitle("Question reuse and comparisons between models", fontsize=19, fontweight="bold")
    draw(axs[0], main, ("uniform_wor", "uniform_wr", "macro_wr", "optimal_residual_wr"),
         "rmse", scale=100, x="mean_unique")
    axs[0].set(title="Error versus distinct evaluations", ylabel="RMSE (percentage points)")
    pair = pd.read_csv(results / "pair_summary.csv")
    close = pair.loc[pair.gap_band.eq("0-1 pp")]
    draw(axs[1], close, KEY_METHODS, "sign_accuracy")
    axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    axs[1].set(title="Order of models within 1 pp", ylabel="Correct order")
    finish(fig, axs, folder, "02_cost_and_close_pairs",
           "A distinct evaluation is one model-question pair. Repeated draws can reuse a cached response.",
           columns=3, xlabel=("Mean distinct questions per model", "Planned draws per target model"))

    fig, axs = plt.subplots(1, 2, figsize=(11.3, 5.2))
    fig.suptitle("Ranking stability and auxiliary misspecification", fontsize=19, fontweight="bold")
    ranking = pd.read_csv(results / "rankings.csv")
    draw(axs[0], ranking, KEY_METHODS, "spearman_mean")
    axs[0].set(title="Agreement with the full ranking", ylabel="Mean Spearman correlation")
    draw(axs[1], main, ("uniform_wor", "ma_wor", "optimal_residual_wr", "ma_overconfident",
                        "ma_reversed", "ors_reversed"), "rmse", scale=100)
    axs[1].set(title="Sensitivity to the auxiliary model", ylabel="RMSE (percentage points)")
    finish(fig, axs, folder, "03_ranking_and_robustness",
           "Stress tests change auxiliary predictions while preserving the observed benchmark responses.", columns=4)

    fig, axs = plt.subplots(1, 2, figsize=(11.3, 5.2), sharey=True)
    fig.suptitle("Transfer to held-out publishers", fontsize=19, fontweight="bold")
    transfer_methods = ("uniform_wor", "ma_wor", "pilot_ma_wor", "optimal_residual_wr")
    for ax, split, title in zip(axs, ("publisher_reference", "publisher_holdout"),
                                ("Full historical pool", "Target publishers removed")):
        part = all_metrics.loc[all_metrics.split.eq(split)]
        draw(ax, part, transfer_methods, "rmse", scale=100)
        ax.set_title(title)
    axs[0].set_ylabel("RMSE (percentage points)")
    finish(fig, axs, folder, "04_publisher_transfer",
           "Both panels use the same target models, draw budgets and random seeds.", columns=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    plots(args.results, args.output)
