from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from threadpoolctl import threadpool_info, threadpool_limits

from .data import SyntheticConfig, synthetic_regression
from .logging import write_csv, write_json, write_npz
from .metrics import kkt_residual, support_metrics
from .solvers import SOLVERS
from .solvers.common import SolverSettings

EXPERIMENT_ID = "experiment_0_pilot"
DATA = SyntheticConfig(n=100, p=50, nonzero=5, rho_corr=0.2, snr_db=10.0, alpha=0.05, seed=0)
SETTINGS = SolverSettings()
ADMM = {"rho_admm": 1.0, "eps_abs": 1e-6, "eps_rel": 1e-4}
REFERENCE = {"fit_intercept": False, "max_iter": 1_000_000, "tol": 1e-12}
AGREEMENT = {"objective_abs": 1e-7, "coefficient_linf": 6e-5, "reference_kkt": 1e-10}


def finite(value):
    return float(value) if np.isfinite(value) else None


def fit_reference(problem):
    reference = Lasso(alpha=problem.regularization, **REFERENCE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        reference.fit(problem.A, problem.b)
    messages = [str(warning.message) for warning in caught if issubclass(warning.category, ConvergenceWarning)]
    return reference, messages


def run_pilot(root: Path):
    raw_dir = root / "results/raw/pilot"
    history_dir = root / "results/convergence/pilot"
    summary_dir = root / "results/summary"
    rows = []
    with threadpool_limits(limits=1):
        start = perf_counter()
        problem, x_true, measured_snr = synthetic_regression(DATA)
        dataset_seconds = perf_counter() - start
        common = {
            "experiment_id": EXPERIMENT_ID,
            **asdict(DATA),
            "measured_snr_db": measured_snr,
            "lambda_max": problem.lambda_max,
            "lambda": problem.regularization,
            "dataset_preprocessing_seconds": dataset_seconds,
        }
        write_json(raw_dir / "config.json", {
            **common,
            "solver_settings": asdict(SETTINGS),
            "admm_settings": ADMM,
            "reference_settings": REFERENCE,
            "agreement_tolerances": AGREEMENT,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "scipy", "scikit-learn", "matplotlib", "pandas", "pytest", "threadpoolctl"
            )},
            "threadpools": threadpool_info(),
        })
        write_npz(raw_dir / "dataset.npz", A=problem.A, b=problem.b, x_true=x_true)

        reference, reference_warnings = fit_reference(problem)
        reference_objective = problem.objective(reference.coef_)
        reference_raw, reference_kkt = kkt_residual(problem, reference.coef_)
        reference_ok = np.isfinite(reference_objective) and reference_kkt <= AGREEMENT["reference_kkt"]
        reference_ok = bool(reference_ok and not reference_warnings)
        write_json(raw_dir / "sklearn_reference.json", {
            **common,
            "algorithm": "sklearn Lasso (validation reference)",
            "status": "passed" if reference_ok else "failed",
            "iterations": int(reference.n_iter_),
            "objective": finite(reference_objective),
            "kkt_raw": finite(reference_raw),
            "kkt_normalized": finite(reference_kkt),
            "warnings": reference_warnings,
            **support_metrics(reference.coef_, x_true),
        })
        write_npz(raw_dir / "sklearn_reference.npz", x=reference.coef_)

        for name, solve in SOLVERS.items():
            is_admm = name == "ADMM"
            run = solve(problem, SETTINGS, **(ADMM if is_admm else {}))
            history = run.history
            objective_gap = history["objective"][-1] - reference_objective
            coefficient_error = np.max(np.abs(run.x - reference.coef_))
            stable = all(np.isfinite(values).all() for values in (run.x, *history.values()))
            passed = bool(
                reference_ok and stable and run.status == "converged"
                and abs(objective_gap) <= AGREEMENT["objective_abs"]
                and coefficient_error <= AGREEMENT["coefficient_linf"]
            )
            record = {
                **common,
                "algorithm": name,
                "rho_admm": ADMM["rho_admm"] if is_admm else None,
                "status": run.status,
                "passed": passed,
                "iterations": int(history["iteration"][-1]),
                "objective": finite(history["objective"][-1]),
                "kkt_raw": finite(history["kkt_raw"][-1]),
                "kkt_normalized": finite(history["kkt_normalized"][-1]),
                "total_seconds": run.total_seconds,
                "preprocessing_seconds": run.preprocessing_seconds,
                "matrix_construction_seconds": run.matrix_construction_seconds if is_admm else None,
                "factorization_seconds": run.factorization_seconds if is_admm else None,
                "iterative_seconds": run.iterative_seconds,
                "reference_objective": finite(reference_objective),
                "reference_kkt_normalized": finite(reference_kkt),
                "objective_gap_to_reference": finite(objective_gap),
                "coefficient_linf_error": finite(coefficient_error),
                **support_metrics(run.x, x_true),
                **{
                    key: finite(history[key][-1]) if is_admm else None
                    for key in ("primal_residual", "dual_residual", "epsilon_primal", "epsilon_dual")
                },
            }
            slug = name.lower().replace(" ", "_")
            write_npz(history_dir / f"{slug}.npz", x=run.x, **history)
            write_json(raw_dir / f"{slug}.json", record)
            rows.append(record)
            print(f"{name}: {run.status}, {record['iterations']} iterations, "
                  f"objective {history['objective'][-1]:.10f}, KKT {history['kkt_normalized'][-1]:.2e}")

    write_csv(summary_dir / "pilot.csv", rows)
    passed = all(row["passed"] for row in rows)
    write_json(summary_dir / "pilot_validation.json", {
        "passed": passed,
        "reference_passed": reference_ok,
        "custom_solvers_passed": sum(row["passed"] for row in rows),
        "custom_solvers_total": len(rows),
    })
    return passed, float(reference_objective)
