"""Online News Popularity benchmark with training-only preprocessing."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .logging import write_csv, write_json, write_npz
from .metrics import SUPPORT_TOLERANCE, kkt_residual
from .objective import LassoProblem
from .pilot import ADMM, SETTINGS, finite
from .solvers import SOLVERS
from .supplementary import digest, require_validated

UCI_PAGE = "https://archive.ics.uci.edu/dataset/332/online+news+popularity"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip"
ARCHIVE_SHA = "dba2ae526f62ccef6f2f8efb53b0268319f4d0d2719bb98d88958cfe31d58a22"
ALPHA = 0.05


def load_dataset(path):
    if digest(path) != ARCHIVE_SHA:
        raise ValueError("Unexpected checksum for the UCI archive")
    with ZipFile(path) as archive, archive.open("OnlineNewsPopularity/OnlineNewsPopularity.csv") as stream:
        frame = pd.read_csv(stream, skipinitialspace=True)
    target = frame.pop("shares").to_numpy(dtype=np.float64)
    features = frame.drop(columns=["url", "timedelta"])
    matrix = features.to_numpy(dtype=np.float64)
    if matrix.shape != (39644, 58) or not np.isfinite(matrix).all() or not np.isfinite(target).all():
        raise ValueError(f"Unexpected Online News data shape or values: {matrix.shape}")
    return matrix, target, list(features.columns)


def prepare_split(matrix, target, seed):
    order = np.random.default_rng(seed).permutation(len(target))
    n_test = (len(target) + 4) // 5
    test, train = order[:n_test], order[n_test:]
    train_X = matrix[train]
    location = train_X.mean(axis=0)
    size = train_X.std(axis=0)
    size[size == 0] = 1.0
    A = np.asfortranarray((train_X - location) / size)
    test_X = (matrix[test] - location) / size
    target_mean = float(target[train].mean())
    b = target[train] - target_mean
    maximum = float(np.max(np.abs(A.T @ b / len(train))))
    problem = LassoProblem(A, b, ALPHA * maximum)
    for values in (problem.A, problem.b, problem.q):
        values.setflags(write=False)
    return problem, train, test, test_X, target_mean, location, size


def online_news(root):
    require_validated(root / "results/raw/restart_paired/validation.json")
    require_validated(root / "results/raw/convergence_detailed/validation.json")
    matrix, target, features = load_dataset(root / "data/online_news/online_news_popularity.zip")
    output = root / "results/raw/online_news"
    summary = root / "results/summary"
    write_json(output / "dataset.json", {
        "source": UCI_PAGE, "download": UCI_ZIP, "archive_sha256": ARCHIVE_SHA,
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "citation": (
            "Fernandes, K., Vinagre, P., Cortez, P., & Sernadela, P. (2015). "
            "Online News Popularity [Dataset]. UCI Machine Learning Repository. doi:10.24432/C5NS3V."
        ),
        "n": len(target), "p": len(features), "features": features, "excluded": ["url", "timedelta"],
        "target": "shares", "target_preprocessing": "subtract training mean, retain original share units",
        "split": "default_rng(seed).permutation then ceil(0.2 * n) held-out rows", "seeds": list(range(5)),
    })

    rows = []
    names = tuple(SOLVERS)
    for seed in range(5):
        problem, train, test, test_X, target_mean, location, size = prepare_split(matrix, target, seed)
        split_dir = output / f"seed_{seed}"
        write_npz(split_dir / "split.npz", train_indices=train, test_indices=test,
                  feature_mean=location, feature_scale=size, target_mean=target_mean)
        training_mean_error = target[test] - target_mean
        order = names[seed % 4:] + names[:seed % 4]
        for name in order:
            slug = name.lower().replace(" ", "_")
            trace_path = split_dir / f"{slug}.npz"
            record_path = split_dir / f"{slug}.json"
            if record_path.is_file() and trace_path.is_file():
                record = json.loads(record_path.read_text())
                with np.load(trace_path, allow_pickle=False) as archive:
                    x = archive["x"]
            else:
                result = SOLVERS[name](problem, SETTINGS, **(ADMM if name == "ADMM" else {}))
                history, x = result.history, result.x
                errors = target[test] - (test_X @ x + target_mean)
                record = {
                    "dataset": "online_news", "archive_sha256": ARCHIVE_SHA, "seed": seed,
                    "algorithm": name, "n_train": len(train), "n_test": len(test), "p": problem.p,
                    "alpha": ALPHA, "lambda": problem.regularization, "lambda_max": problem.lambda_max,
                    "rho_admm": ADMM["rho_admm"] if name == "ADMM" else None,
                    "status": result.status, "iterations": int(history["iteration"][-1]),
                    "objective": finite(history["objective"][-1]), "kkt_normalized": finite(history["kkt_normalized"][-1]),
                    "number_nonzero": int(np.count_nonzero(np.abs(x) > SUPPORT_TOLERANCE)),
                    "test_mse": finite(np.mean(errors**2)), "test_mae": finite(np.abs(errors).mean()),
                    "train_mean_baseline_test_mse": float(np.mean(training_mean_error**2)),
                    "train_mean_baseline_test_mae": float(np.abs(training_mean_error).mean()),
                    "total_seconds": result.total_seconds, "preprocessing_seconds": result.preprocessing_seconds,
                    "iterative_seconds": result.iterative_seconds,
                    "matrix_construction_seconds": result.matrix_construction_seconds if name == "ADMM" else None,
                    "factorization_seconds": result.factorization_seconds if name == "ADMM" else None,
                    **{key: finite(history[key][-1]) if name == "ADMM" else None
                       for key in ("primal_residual", "dual_residual", "epsilon_primal", "epsilon_dual")},
                }
                write_npz(trace_path, x=x, **history)
                write_json(record_path, record)
            assert record["archive_sha256"] == ARCHIVE_SHA and record["lambda"] == problem.regularization
            if record["status"] == "converged":
                assert x.dtype == np.float64 and record["kkt_normalized"] <= SETTINGS.kkt_tolerance
                original_units = x / size
                intercept = target_mean - location @ original_units
                errors = target[test] - (matrix[test] @ original_units + intercept)
                np.testing.assert_allclose(
                    (np.mean(errors**2), np.abs(errors).mean()), (record["test_mse"], record["test_mae"]), rtol=1e-12,
                )
                np.testing.assert_allclose(kkt_residual(problem, x)[1], record["kkt_normalized"], rtol=0, atol=1e-12)
                if name == "ADMM":
                    assert record["primal_residual"] <= record["epsilon_primal"]
                    assert record["dual_residual"] <= record["epsilon_dual"]
            rows.append(record)
            print(f"C seed={seed} {name}: {record['iterations']} {record['status']}", flush=True)

    assert len(rows) == 20
    write_csv(summary / "online_news.csv", rows)
    metrics = (
        "iterations", "total_seconds", "objective", "kkt_normalized", "number_nonzero", "test_mse", "test_mae",
        "train_mean_baseline_test_mse", "train_mean_baseline_test_mae",
    )
    aggregates = []
    for name in names:
        subset = [row for row in rows if row["algorithm"] == name]
        aggregate = {"algorithm": name, "runs": len(subset), "converged": sum(row["status"] == "converged" for row in subset)}
        aggregate["failed"] = aggregate["runs"] - aggregate["converged"]
        for metric in metrics:
            values = [row[metric] for row in subset if row[metric] is not None]
            aggregate[f"{metric}_mean"] = float(np.mean(values)) if values else None
            aggregate[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        aggregates.append(aggregate)
    write_csv(summary / "online_news_aggregated.csv", aggregates)
    write_json(output / "validation.json", {
        "status": "validated", "solves": len(rows), "converged_solves": sum(row["status"] == "converged" for row in rows),
        "archive_sha256": ARCHIVE_SHA,
    })
