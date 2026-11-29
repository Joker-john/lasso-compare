"""Reproducible core experiment plans and seed-level checkpoints."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svdvals

from .data import SyntheticConfig, diabetes_regression, synthetic_regression
from .logging import write_json, write_npz
from .metrics import SUPPORT_TOLERANCE, support_metrics
from .pilot import ADMM, SETTINGS, finite
from .solvers import SOLVERS

CORE = ("regularization", "correlation", "size", "diabetes")
REQUIRED = (*CORE, "admm_rho")
EXTENSION = {"restart_regularization": "regularization", "restart_correlation": "correlation"}


@dataclass(frozen=True)
class Case:
    experiment: str
    condition: str
    condition_value: float | None
    alpha: float
    seed: int
    synthetic: SyntheticConfig | None
    rho_admm: float = 1.0


def cases(experiment):
    if experiment in EXTENSION:
        for case in cases(EXTENSION[experiment]):
            yield replace(case, experiment=experiment)
        return
    if experiment not in REQUIRED:
        raise ValueError(f"Unknown experiment: {experiment}")
    for seed in range(5):
        if experiment == "regularization":
            for alpha in (0.01, 0.05, 0.10, 0.20):
                config = SyntheticConfig(500, 300, 20, 0.5, 10.0, alpha, seed)
                yield Case(experiment, f"alpha_{alpha:g}", alpha, alpha, seed, config)
        elif experiment == "correlation":
            for correlation in (0.0, 0.5, 0.9):
                config = SyntheticConfig(500, 300, 20, correlation, 10.0, 0.05, seed)
                yield Case(experiment, f"corr_{correlation:g}", correlation, 0.05, seed, config)
        elif experiment == "size":
            for label, n, p in (("A", 300, 100), ("B", 500, 300), ("C", 1000, 500), ("D", 300, 500)):
                config = SyntheticConfig(n, p, round(p * 0.05), 0.5, 10.0, 0.05, seed)
                yield Case(experiment, label, None, 0.05, seed, config)
        elif experiment == "diabetes":
            yield Case(experiment, "diabetes", None, 0.05, seed, None)
        else:
            config = SyntheticConfig(500, 300, 20, 0.5, 10.0, 0.05, seed)
            for rho in (0.1, 1.0, 10.0):
                yield Case(experiment, f"rho_{rho:g}", rho, 0.05, seed, config, rho)


def algorithms(case):
    if case.experiment in EXTENSION:
        return ("FISTA-AR",)
    if case.experiment == "admm_rho":
        return ("ADMM",)
    names = tuple(SOLVERS)
    offset = case.seed % len(names)
    return names[offset:] + names[:offset]


def artifact_paths(root, case, algorithm):
    slug = algorithm.lower().replace(" ", "_")
    stem = Path(case.experiment, case.condition, f"seed_{case.seed}", slug)
    return root / "results/raw" / stem.with_suffix(".json"), root / "results/convergence" / stem.with_suffix(".npz")


def run_settings(case, algorithm):
    return {
        "case": asdict(case),
        "algorithm": algorithm,
        "solver_settings": asdict(SETTINGS),
        "admm": {**ADMM, "rho_admm": case.rho_admm} if algorithm == "ADMM" else None,
    }


def saved_record(root, case, algorithm):
    record_path, history_path = artifact_paths(root, case, algorithm)
    if not record_path.is_file():
        return None
    record = json.loads(record_path.read_text())
    if record["configuration"] != run_settings(case, algorithm):
        raise ValueError(f"Saved configuration differs at {record_path}")
    if record["status"] != "error" and not history_path.is_file():
        return None
    return record


def prepare(case):
    start = perf_counter()
    truth = split = measured_snr = None
    if case.synthetic is None:
        split = diabetes_regression(case.seed, case.alpha)
        problem = split.problem
    else:
        problem, truth, measured_snr = synthetic_regression(case.synthetic)
    dataset_seconds = perf_counter() - start
    for values in (problem.A, problem.b, problem.q):
        values.setflags(write=False)

    fingerprint = sha256(problem.A.tobytes())
    fingerprint.update(problem.b.tobytes())
    if split is not None:
        fingerprint.update(split.test_features.tobytes())
        fingerprint.update(split.test_targets.tobytes())
    gram_condition = None
    if case.experiment in {"correlation", "restart_correlation"}:
        singular = svdvals(problem.A, check_finite=False)
        gram_condition = float((singular[0] / singular[-1]) ** 2)
    metadata = {
        "experiment": case.experiment, "condition": case.condition,
        "condition_value": case.condition_value, "seed": case.seed,
        "n": problem.n, "p": problem.p, "alpha": case.alpha,
        "dataset": "diabetes" if split is not None else "synthetic",
        "n_test": len(split.test_targets) if split is not None else None,
        "truth_nonzero": case.synthetic.nonzero if case.synthetic else None,
        "rho_corr": case.synthetic.rho_corr if case.synthetic else None,
        "snr_db": measured_snr, "lambda": problem.regularization, "lambda_max": problem.lambda_max,
        "dataset_sha256": fingerprint.hexdigest(),
        "dataset_seconds": dataset_seconds, "gram_condition": gram_condition,
    }
    return problem, truth, split, metadata


def execute(root, case, algorithm, prepared, *, solve=None):
    problem, truth, split, metadata = prepared
    configuration = run_settings(case, algorithm)
    solver = SOLVERS[algorithm] if solve is None else solve
    is_admm = algorithm == "ADMM"
    record_path, history_path = artifact_paths(root, case, algorithm)
    record = {
        **metadata, "configuration": configuration, "algorithm": algorithm,
        "rho_admm": case.rho_admm if is_admm else None,
        "iterations": None, "objective": None, "kkt_raw": None, "kkt_normalized": None,
        "total_seconds": None, "preprocessing_seconds": None, "iterative_seconds": None,
        "matrix_construction_seconds": None, "factorization_seconds": None,
        "number_nonzero": None, "support_precision": None, "support_recall": None,
        "support_f1": None, "test_mse": None, "primal_residual": None, "dual_residual": None,
        "epsilon_primal": None, "epsilon_dual": None, "error": None,
    }
    try:
        result = solver(problem, SETTINGS, **(configuration["admm"] or {}))
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        record.update(status="error", error=f"{type(error).__name__}: {error}")
    else:
        history = result.history
        record.update(
            status=result.status, iterations=int(history["iteration"][-1]),
            objective=finite(history["objective"][-1]), kkt_raw=finite(history["kkt_raw"][-1]),
            kkt_normalized=finite(history["kkt_normalized"][-1]),
            total_seconds=result.total_seconds, preprocessing_seconds=result.preprocessing_seconds,
            iterative_seconds=result.iterative_seconds,
        )
        if np.isfinite(result.x).all():
            record["number_nonzero"] = int(np.count_nonzero(np.abs(result.x) > SUPPORT_TOLERANCE))
            if truth is not None:
                record.update(support_metrics(result.x, truth))
            if split is not None:
                record["test_mse"] = finite(split.test_mse(result.x))
        if is_admm:
            record["matrix_construction_seconds"] = result.matrix_construction_seconds
            record["factorization_seconds"] = result.factorization_seconds
            for key in ("primal_residual", "dual_residual", "epsilon_primal", "epsilon_dual"):
                record[key] = finite(history[key][-1])
        write_npz(history_path, x=result.x, **history)
    write_json(record_path, record)
    return record


def collected_records(root, experiment):
    """Read a complete experiment, pairing extension cases with saved FISTA runs."""
    rows = []
    for case in cases(experiment):
        matched = [(case, name) for name in algorithms(case)]
        if experiment in EXTENSION:
            matched.insert(0, (replace(case, experiment=EXTENSION[experiment]), "FISTA"))
        for source, name in matched:
            row = saved_record(root, source, name)
            if row is None:
                raise FileNotFoundError(artifact_paths(root, source, name)[0])
            rows.append({**row, "experiment": experiment, "source_experiment": source.experiment})
    return rows
