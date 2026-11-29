"""Aggregate the committed runs, retaining failure counts in every group."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lasso_opt.experiments import EXTENSION, REQUIRED, collected_records
from lasso_opt.logging import write_artifact, write_json

METRICS = (
    "lambda", "iterations", "objective", "kkt_raw", "kkt_normalized", "number_nonzero",
    "support_precision", "support_recall", "support_f1", "test_mse", "gram_condition",
    "total_seconds", "dataset_seconds", "preprocessing_seconds", "iterative_seconds",
    "matrix_construction_seconds", "factorization_seconds", "primal_residual", "dual_residual",
    "epsilon_primal", "epsilon_dual", "sampled_objective_increases",
)


def history_path(row):
    slug = row["algorithm"].lower().replace(" ", "_")
    return ROOT / "results/convergence" / row["source_experiment"] / row["condition"] / (
        f"seed_{row['seed']}/{slug}.npz"
    )


def tables(selected):
    destination = ROOT / "results/summary"
    rows = []
    for experiment in selected:
        for row in collected_records(ROOT, experiment):
            row.pop("configuration")
            row["sampled_objective_increases"] = None
            if history_path(row).is_file():
                with np.load(history_path(row), allow_pickle=False) as trace:
                    row["sampled_objective_increases"] = int(
                        np.count_nonzero(np.diff(trace["objective"]) > 1e-12)
                    )
            rows.append(row)

    trials = pd.DataFrame(rows)
    groups = ["experiment", "condition", "algorithm"]
    for metric in METRICS:
        trials[metric] = pd.to_numeric(trials[metric])
    grouped = trials.groupby(groups, sort=False)
    values = grouped[list(METRICS)].agg(["mean", "std", "count"])
    values.columns = [f"{metric}_{statistic}" for metric, statistic in values.columns]
    counts = grouped["status"].agg(
        runs="size", converged=lambda status: (status == "converged").sum(),
    )
    counts["not_converged"] = counts["runs"] - counts["converged"]
    counts["failure_rate"] = counts["not_converged"] / counts["runs"]
    aggregated = counts.join(grouped[["condition_value", "n", "p"]].first()).join(values).reset_index()
    write_artifact(destination / "experiments_by_seed.csv", lambda stream: trials.to_csv(stream, index=False))
    write_artifact(destination / "experiments_aggregated.csv", lambda stream: aggregated.to_csv(stream, index=False))
    statuses = {
        experiment: dict(Counter(trials.loc[trials.experiment == experiment, "status"]))
        for experiment in selected
    }
    write_json(destination / "experiment_status.json", statuses)
    print(f"Summarized {len(trials)} comparisons across {len(selected)} experiments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--required-only", action="store_true")
    args = parser.parse_args()
    tables(REQUIRED if args.required_only else (*REQUIRED, *EXTENSION))
