"""Plot supplementary results from the committed CSV and NPZ artifacts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/summary"
COLORS = {
    "ISTA": "#006BA6", "FISTA": "#D14900", "ADMM": "#14876C",
    "Coordinate Descent": "#7454A2", "FISTA-AR": "#3A7180",
}
PANELS = {
    "low_correlation": "Low correlation (ρ = 0)",
    "high_correlation": "High correlation (ρ = 0.9)",
    "strong_regularization": "Strong regularization (α = 0.20)",
}


def finish(fig, folder, name):
    target = ROOT / "figures" / folder / (name + ".png")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def timing_figures():
    seeds = pd.read_csv(SUMMARY / "restart_paired_by_condition.csv")
    aggregate = pd.read_csv(SUMMARY / "restart_paired_aggregated.csv")
    timing = pd.read_csv(ROOT / "results/raw/restart_paired/timing_repetitions.csv")
    labels = [f"{'α' if row.sweep == 'regularization' else 'ρ'}={row.condition_value:g}"
              for row in aggregate.itertuples()]
    levels = list(aggregate[["sweep", "condition"]].itertuples(index=False, name=None))
    x = np.arange(len(levels))

    for metric, ylabel, filename in (
        ("runtime_mean_ms", "Mean solver time (ms)", "runtime_comparison"),
        ("iterations_mean", "Mean iterations", "iteration_comparison"),
    ):
        fig, ax = plt.subplots(figsize=(8.1, 4.4), layout="constrained")
        for prefix, name, offset in (("fista", "FISTA", -0.08), ("fista_ar", "FISTA-AR", 0.08)):
            y = [seeds.loc[(seeds.sweep == sweep) & (seeds.condition == condition), f"{prefix}_{metric}"]
                 for sweep, condition in levels]
            ax.errorbar(x + offset, [v.mean() for v in y], yerr=[v.std(ddof=1) for v in y],
                        fmt="o", color=COLORS[name], capsize=4, label=name)
        ax.set(ylabel=ylabel, title="Paired benchmark across five seeds per level")
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        finish(fig, "restart_paired", filename)

    fig, ax = plt.subplots(figsize=(8.1, 4.4), layout="constrained")
    distributions = [
        1000 * timing.loc[(timing.sweep == sweep) & (timing.condition == level), "delta_time_seconds"]
        for sweep, level in levels
    ]
    ax.boxplot(distributions, positions=x, showfliers=False)
    ax.axhline(0, color="#646970", linestyle="--", linewidth=1)
    ax.set_xticks(x, labels)
    ax.set(ylabel="FISTA-AR − FISTA (ms)", title="Paired differences across timings (outlier markers hidden)")
    ax.grid(axis="y", alpha=0.25)
    finish(fig, "restart_paired", "paired_difference_distribution")

    fig, ax = plt.subplots(figsize=(8.1, 4.4), layout="constrained")
    for i, (sweep, level) in enumerate(levels):
        part = seeds.loc[(seeds.sweep == sweep) & (seeds.condition == level)]
        ax.scatter(i + np.linspace(-0.12, 0.12, len(part)), part.runtime_reduction_pct,
                   color="#3A7180", alpha=0.63, s=26)
    ax.scatter(x, aggregate.runtime_reduction_pct, color="#D14900", marker="D", s=36, label="Five-seed mean")
    ax.axhline(0, color="#646970", linestyle="--", linewidth=1)
    ax.set_xticks(x, labels)
    ax.set(ylabel="Runtime reduction (%)", title="Runtime improvement by condition and seed")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    finish(fig, "restart_paired", "runtime_improvement_pct")


def read_trace(row):
    with np.load(ROOT / row.history, allow_pickle=False) as data:
        return dict(data)


def detailed_figures():
    trials = pd.read_csv(SUMMARY / "convergence_detailed_runs.csv")
    events = pd.read_csv(ROOT / "results/raw/convergence_detailed/objective_increase_events.csv")
    histories = {(row.condition, row.seed, row.algorithm): read_trace(row) for row in trials.itertuples()}
    for metric, ylabel, filename in (
        ("objective", "LASSO objective", "objective"),
        ("kkt_normalized", "Normalized KKT residual", "kkt_residual"),
        ("gap", "Objective gap to best final objective in each seed", "fista_trajectories"),
        ("admm_residuals", "ADMM residual", "admm_residuals"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(13.1, 4), layout="constrained")
        for ax, (condition, title) in zip(axes, PANELS.items()):
            for seed in range(5):
                if metric == "admm_residuals":
                    admm = histories[condition, seed, "ADMM"]
                    for key, label, color in (("primal_residual", "Primal", "#006BA6"),
                                              ("dual_residual", "Dual", "#D14900")):
                        ax.plot(admm["iteration"][1:], admm[key][1:], color=color, alpha=0.55,
                                linewidth=1.3, label=label if seed == 0 else None)
                        tolerance = "epsilon_" + key.removesuffix("_residual")
                        ax.plot(admm["iteration"][1:], admm[tolerance][1:], color=color, alpha=0.42,
                                linewidth=1, linestyle="--", label=label + " threshold" if seed == 0 else None)
                    continue
                best = min(histories[condition, seed, name]["objective"][-1] for name in COLORS)
                for name, color in COLORS.items():
                    if metric == "gap" and name not in {"FISTA", "FISTA-AR"}:
                        continue
                    h = histories[condition, seed, name]
                    values = (np.maximum(h["objective"] - best, 1e-14) if metric == "gap" else h[metric])
                    ax.plot(h["iteration"], values, color=color, alpha=0.57, linewidth=1.2,
                            label=name if seed == 0 else None)
            if metric == "kkt_normalized":
                ax.axhline(1e-5, color="#646970", linestyle="--", linewidth=1, label="KKT tolerance")
            ax.set(title=title, xlabel="Iteration or sweep")
            if metric != "objective":
                ax.set_yscale("log")
            ax.set_xscale("symlog", linthresh=10)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(frameon=False, fontsize=8)
        finish(fig, "convergence_detailed", filename)

    fig, axes = plt.subplots(1, 3, figsize=(13.1, 4), sharey=True, layout="constrained")
    for ax, (condition, title) in zip(axes, PANELS.items()):
        for name in ("FISTA", "FISTA-AR"):
            data = events.loc[(events.condition == condition) & (events.algorithm == name)]
            ax.scatter(data.iteration, data.relative_increase_pct, color=COLORS[name], label=name,
                       s=12, alpha=0.65)
        ax.set(title=title, xlabel="Iteration at which objective increased", yscale="log")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Relative increase over preceding iterate (%)")
    axes[-1].legend(frameon=False)
    finish(fig, "convergence_detailed", "objective_increase_events")


def online_news_figures():
    data = pd.read_csv(SUMMARY / "online_news_aggregated.csv")
    labels = [name.replace(" Descent", "\nDescent") for name in data.algorithm]
    metrics = (
        ("optimization", (("total_seconds", "Total solver time (ms)", 1000), ("iterations", "Iterations or sweeps", 1))),
        ("prediction", (("test_mse", "Test MSE (shares²)", 1), ("test_mae", "Test MAE (shares)", 1))),
    )
    for filename, fields in metrics:
        fig, axes = plt.subplots(1, 2, figsize=(9.3, 4), layout="constrained")
        for ax, (metric, label, scale) in zip(axes, fields):
            for i, row in enumerate(data.to_dict("records")):
                ax.errorbar(i, row[f"{metric}_mean"] * scale, yerr=row[f"{metric}_std"] * scale,
                            fmt="o", capsize=4, color=COLORS[row["algorithm"]])
            if filename == "prediction":
                ax.axhline(data[f"train_mean_baseline_{metric}_mean"].iloc[0], color="#646970",
                           linestyle="--", linewidth=1, label="Training-mean predictor")
                ax.legend(frameon=False, fontsize=8)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle("Online News Popularity · Mean ± sample SD across five splits")
        finish(fig, "online_news", filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    arguments = parser.parse_args()
    {"A": timing_figures, "B": detailed_figures, "C": online_news_figures}[arguments.task]()
