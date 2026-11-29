"""Generate the core and extension research plots from saved experiment tables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from summarize_results import ROOT, history_path

COLORS = {
    "ISTA": "#006ba6", "FISTA": "#d14900", "ADMM": "#14876c",
    "Coordinate Descent": "#7454a2", "FISTA-AR": "#3a7180",
}
RHO_COLORS = {"rho_0.1": "#006ba6", "rho_1": "#14876c", "rho_10": "#d14900"}
LABELS = {
    "regularization": ("Regularization fraction α", {"alpha_0.01": "0.01", "alpha_0.05": "0.05",
                                                    "alpha_0.1": "0.10", "alpha_0.2": "0.20"}),
    "correlation": ("Feature correlation ρ", {"corr_0": "0", "corr_0.5": "0.5", "corr_0.9": "0.9"}),
    "size": ("Problem size (n × p)", {"A": "A\n300 × 100", "B": "B\n500 × 300",
                                     "C": "C\n1000 × 500", "D": "D\n300 × 500"}),
    "admm_rho": ("ADMM penalty ρ", {"rho_0.1": "0.1", "rho_1": "1", "rho_10": "10"}),
    "diabetes": ("", {"diabetes": "Diabetes"}),
}
LABELS["restart_regularization"] = LABELS["regularization"]
LABELS["restart_correlation"] = LABELS["correlation"]


def save(fig, experiment, name):
    destination = ROOT / "figures" / experiment
    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / f"{name}.png", dpi=180)
    plt.close(fig)


def style(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", alpha=0.25)


def plot_summary(ax, data, experiment, field, ylabel, scale=1, field_label=None):
    xlabel, ticks = LABELS[experiment]
    conditions = list(ticks)
    names = [name for name in COLORS if name in set(data.algorithm)]
    if experiment == "diabetes":
        for i, name in enumerate(names):
            row = data.loc[data.algorithm == name].iloc[0]
            ax.errorbar(i, row[f"{field}_mean"] * scale, yerr=row[f"{field}_std"] * scale,
                        fmt="o", color=COLORS[name], capsize=4)
        ax.set_xticks(range(len(names)), [name.replace(" Descent", "\nDescent") for name in names])
    else:
        x = np.arange(len(conditions))
        for name in names:
            subset = data.loc[data.algorithm == name].set_index("condition").reindex(conditions)
            ax.errorbar(x, subset[f"{field}_mean"] * scale, yerr=subset[f"{field}_std"] * scale,
                        fmt="o-", linewidth=1.5, capsize=3, color=COLORS[name], label=field_label or name)
        ax.set_xticks(x, list(ticks.values()))
        if len(names) > 1:
            ax.legend(frameon=False, fontsize=8)
    style(ax, xlabel, ylabel)


def summary_figure(data, experiment, field, ylabel, scale=1):
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    plot_summary(ax, data, experiment, field, ylabel, scale)
    ax.set_title("Mean ± one sample standard deviation across five seeds")
    save(fig, experiment, field)


def mean_trace(ax, group, metric, color, name):
    traces = []
    for row in group.to_dict("records"):
        path = history_path(row)
        if path.is_file():
            with np.load(path, allow_pickle=False) as history:
                traces.append((history["iteration"], history[metric]))
    if not traces:
        return
    steps = np.unique(np.concatenate([step for step, _ in traces]))
    # Each terminated run contributes its final checkpoint at later plot times.
    values = [trace[np.searchsorted(step, steps, side="right") - 1] for step, trace in traces]
    mean = np.mean(values, axis=0)
    if metric != "objective":
        mean = np.where(mean > 0, mean, np.nan)
    ax.plot(steps, mean, label=name, color=color, linewidth=1.65)


def convergence_figure(data, experiment, metric, ylabel):
    xlabel, labels = LABELS[experiment]
    combined = experiment in {"admm_rho", "diabetes"}
    count = 1 if combined else len(labels)
    fig, axes = plt.subplots(1, count, figsize=(4 * count + 1, 3.8), squeeze=False, layout="constrained")
    for ax, condition in zip(axes[0], labels):
        if experiment == "admm_rho":
            for key, label in labels.items():
                mean_trace(ax, data.loc[data.condition == key], metric, RHO_COLORS[key], f"ρ = {label}")
        else:
            part = data.loc[data.condition == condition]
            for algorithm, color in COLORS.items():
                mean_trace(ax, part.loc[part.algorithm == algorithm], metric, color, algorithm)
        if not combined:
            ax.set_title(f"{xlabel} = {labels[condition]}")
        if metric != "objective":
            ax.set_yscale("log")
        if metric == "kkt_normalized":
            ax.axhline(1e-5, color="#646970", linestyle="--", linewidth=1, label="KKT tolerance")
        style(ax, "Iteration (full sweep for coordinate descent)" if combined else "Iteration", ylabel)
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.suptitle("Mean across seeds with each final value held after termination", fontsize=10)
    save(fig, experiment, f"{metric}_trace")


def size_figures(data):
    fig, ax = plt.subplots(figsize=(6.7, 4.1), layout="constrained")
    for name, color in COLORS.items():
        subset = data.loc[data.algorithm == name].set_index("condition")
        if subset.empty:
            continue
        for conditions, marker, line in ((["A", "B", "C"], "o", "-"), (["D"], "x", "")):
            part = subset.loc[conditions]
            ax.errorbar(part.p, 1000 * part.total_seconds_mean, yerr=1000 * part.total_seconds_std,
                        fmt=marker + line, capsize=3, color=color, label=name if len(conditions) > 1 else None)
    ax.set_xticks([100, 300, 500])
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Features p", "Total solver time (ms)")
    ax.set_title("Circles show groups A–C. Crosses show D (n = 300, p = 500).", fontsize=10)
    save(fig, "size", "runtime_vs_features")

    admm = data.loc[data.algorithm == "ADMM"].set_index("condition").reindex(LABELS["size"][1])
    fig, (setup, phases) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, fields in ((setup, ("matrix_construction_seconds", "factorization_seconds")),
                         (phases, ("preprocessing_seconds", "iterative_seconds"))):
        for field, color in zip(fields, ("#14876c", "#d14900")):
            label = {
                "matrix_construction_seconds": "Gram and system matrix",
                "factorization_seconds": "Cholesky",
                "preprocessing_seconds": "Total setup",
                "iterative_seconds": "Iteration",
            }[field]
            axis.errorbar(range(len(admm)), 1000 * admm[f"{field}_mean"], yerr=1000 * admm[f"{field}_std"],
                          color=color, fmt="o-", capsize=3, label=label)
        axis.set_xticks(range(len(admm)), list(LABELS["size"][1].values()))
        axis.legend(frameon=False, fontsize=8)
        style(axis, "Problem size (n × p)", "Time (ms)")
    save(fig, "size", "admm_factorization")


def make_figures():
    summary = ROOT / "results/summary"
    trials = pd.read_csv(summary / "experiments_by_seed.csv")
    aggregate = pd.read_csv(summary / "experiments_aggregated.csv")
    for name, data in aggregate.groupby("experiment", sort=False):
        raw = trials.loc[trials.experiment == name]
        if name.startswith("restart_"):
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
            plot_summary(axes[0], data, name, "iterations", "Iterations")
            plot_summary(axes[1], data, name, "total_seconds", "Total solver time (ms)", 1000)
            save(fig, name, "fista_comparison")
            continue

        summary_figure(data, name, "total_seconds", "Total solver time (ms)", 1000)
        if name in {"regularization", "correlation", "size"}:
            summary_figure(data, name, "iterations", "Iterations (full sweeps for coordinate descent)")
        if name in {"regularization", "diabetes"}:
            convergence_figure(raw, name, "objective", "LASSO objective")
        if name != "size":
            convergence_figure(raw, name, "kkt_normalized", "Normalized KKT residual")
        if name == "regularization":
            summary_figure(data, name, "number_nonzero", "Recovered nonzero coefficients")
        elif name == "correlation":
            fig, ax = plt.subplots(figsize=(6, 3.7), layout="constrained")
            matched = data.loc[data.algorithm == "ISTA"].set_index("condition").reindex(LABELS[name][1])
            ax.errorbar(list(LABELS[name][1].values()), matched.gram_condition_mean,
                        yerr=matched.gram_condition_std, fmt="o-", color="#006ba6", capsize=4)
            ax.set_yscale("log")
            style(ax, LABELS[name][0], "Condition number of AᵀA / n")
            save(fig, name, "gram_condition")
        elif name == "size":
            size_figures(data)
        elif name == "diabetes":
            summary_figure(data, name, "test_mse", "Test mean squared error")
        elif name == "admm_rho":
            for field, title in (("primal_residual", "Primal residual"), ("dual_residual", "Dual residual")):
                convergence_figure(raw, name, field, title)


if __name__ == "__main__":
    make_figures()
