"""Audit the saved pilot and benchmark the baseline solvers on its exact dataset."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lasso_opt.logging import write_artifact, write_csv, write_json
from lasso_opt.objective import LassoProblem
from lasso_opt.pilot import fit_reference
from lasso_opt.solvers import SOLVERS
from lasso_opt.solvers.common import SolverSettings

RAW = ROOT / "results/raw/pilot"
SUMMARY = ROOT / "results/summary"
WARMUPS = 10
REPEATS = 50
TIMES = (
    "total_seconds", "preprocessing_seconds", "matrix_construction_seconds",
    "factorization_seconds", "iterative_seconds",
)


def evaluate(problem, coefficients):
    """Independently recompute the objective and normalized KKT residual."""
    matrix, target, lam = problem.A, problem.b, problem.regularization
    errors = matrix @ coefficients - target
    objective = np.mean(errors**2) / 2 + lam * np.linalg.norm(coefficients, ord=1)
    gradient = matrix.T @ errors / len(target)
    violation = np.maximum(np.abs(gradient) - lam, 0)
    positive = coefficients > 1e-8
    negative = coefficients < -1e-8
    violation[positive] = np.abs(gradient[positive] + lam)
    violation[negative] = np.abs(gradient[negative] - lam)
    scale = max(1.0, lam, np.linalg.norm(matrix.T @ target, ord=np.inf) / len(target))
    return float(objective), float(violation.max() / scale)


def audit_admm(problem, settings, parameters, history):
    """Replay ADMM using a direct solve and compare each saved residual check."""
    rho = parameters["rho_admm"]
    absolute = np.sqrt(problem.p) * parameters["eps_abs"]
    relative = parameters["eps_rel"]
    H = problem.A.T @ problem.A / problem.n + rho * np.eye(problem.p)
    x = z = u = np.zeros(problem.p)
    row_for_iteration = {step: row for row, step in enumerate(history["iteration"])}
    last_step = int(history["iteration"][-1])

    for step in range(last_step + 1):
        previous = z
        if step:
            x = np.linalg.solve(H, problem.q + rho * (z - u))
            argument = x + u
            z = np.maximum(argument - problem.regularization / rho, 0) + np.minimum(
                argument + problem.regularization / rho, 0
            )
            u = u + x - z
        if step not in row_for_iteration:
            continue
        objective, kkt = evaluate(problem, z)
        residuals = {
            "primal_residual": float(np.linalg.norm(x - z)),
            "dual_residual": float(rho * np.linalg.norm(z - previous)),
            "epsilon_primal": float(absolute + relative * max(np.linalg.norm(x), np.linalg.norm(z))),
            "epsilon_dual": float(absolute + relative * np.linalg.norm(rho * u)),
            "objective": objective,
            "kkt_normalized": kkt,
        }
        for key, value in residuals.items():
            np.testing.assert_allclose(value, history[key][row_for_iteration[step]], atol=1e-12, rtol=0)
        passed = (
            residuals["primal_residual"] <= residuals["epsilon_primal"]
            and residuals["dual_residual"] <= residuals["epsilon_dual"]
            and kkt <= settings.kkt_tolerance
        )
        assert passed == (step == last_step)

    np.testing.assert_allclose(z, history["x"], atol=1e-12, rtol=0)
    return {
        "iteration": last_step,
        **residuals,
        "kkt_on_x_for_comparison": evaluate(problem, x)[1],
        "absolute_tolerance_component": float(absolute),
        "primal_relative_component": residuals["epsilon_primal"] - float(absolute),
        "dual_relative_component": residuals["epsilon_dual"] - float(absolute),
    }


def verify_run(result, problem, initial, settings, saved, is_admm):
    assert result.status == "converged"
    assert result.x.dtype == np.float64
    assert result.history["iteration"].dtype.kind == "i"
    for key, values in result.history.items():
        if key != "iteration":
            assert values.dtype == np.float64 and np.isfinite(values).all()
    np.testing.assert_array_equal(result.history["iteration"], saved["iteration"])
    np.testing.assert_allclose(result.x, saved["x"], atol=1e-12, rtol=0)
    observed_initial = (result.history["objective"][0], result.history["kkt_normalized"][0])
    np.testing.assert_allclose(observed_initial, initial, atol=1e-12, rtol=0)
    objective, kkt = evaluate(problem, result.x)
    np.testing.assert_allclose(
        (result.history["objective"][-1], result.history["kkt_normalized"][-1]),
        (objective, kkt), atol=1e-12, rtol=0,
    )
    assert kkt <= settings.kkt_tolerance
    np.testing.assert_allclose(
        result.preprocessing_seconds + result.iterative_seconds,
        result.total_seconds, atol=1e-12, rtol=0,
    )
    if is_admm:
        assert 0 < result.matrix_construction_seconds and 0 < result.factorization_seconds
        assert result.matrix_construction_seconds + result.factorization_seconds <= result.preprocessing_seconds
        assert result.history["primal_residual"][-1] <= result.history["epsilon_primal"][-1]
        assert result.history["dual_residual"][-1] <= result.history["epsilon_dual"][-1]


def summarize(samples, histories, problem):
    rows = []
    for name, history in histories.items():
        objective, kkt = evaluate(problem, history["x"])
        group = [sample for sample in samples if sample["algorithm"] == name]
        assert len(group) == REPEATS
        row = {
            "algorithm": name, "iterations": int(history["iteration"][-1]),
            "objective": objective, "kkt_normalized": kkt, "repeats": len(group),
        }
        for metric in TIMES:
            values = [sample[metric] * 1000 for sample in group if sample[metric] is not None]
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75]) if values else (None, None, None)
            label = metric.removesuffix("_seconds")
            row.update({
                f"{label}_median_ms": median, f"{label}_q1_ms": q1, f"{label}_q3_ms": q3,
                f"{label}_iqr_ms": q3 - q1 if values else None,
            })
        rows.append(row)
    return rows


def main():
    config = json.loads((RAW / "config.json").read_text())
    settings = SolverSettings(**config["solver_settings"])
    admm_parameters = config["admm_settings"]
    dataset_path = RAW / "dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        assert data["A"].dtype == data["b"].dtype == np.float64
        matrix, target = data["A"], data["b"]
    with dataset_path.open("rb") as stream:
        dataset_sha = file_digest(stream, "sha256").hexdigest()

    histories = {}
    for name in SOLVERS:
        slug = name.lower().replace(" ", "_")
        with np.load(ROOT / "results/convergence/pilot" / f"{slug}.npz", allow_pickle=False) as saved:
            histories[name] = dict(saved)

    samples = []
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert pools and all(pool["num_threads"] == 1 for pool in pools)
        problem = LassoProblem(matrix, target, config["lambda"])
        problem.A.setflags(write=False)
        problem.b.setflags(write=False)
        problem.q.setflags(write=False)
        initial = evaluate(problem, np.zeros(problem.p))
        reference, warnings = fit_reference(problem)
        reference_objective, reference_kkt = evaluate(problem, reference.coef_)
        tolerance = config["agreement_tolerances"]
        assert not warnings and reference_kkt <= tolerance["reference_kkt"]
        for history in histories.values():
            objective, _ = evaluate(problem, history["x"])
            assert abs(objective - reference_objective) <= tolerance["objective_abs"]
            assert np.max(np.abs(history["x"] - reference.coef_)) <= tolerance["coefficient_linf"]

        residuals = audit_admm(problem, settings, admm_parameters, histories["ADMM"])
        names = tuple(SOLVERS)
        for round_index in range(WARMUPS + REPEATS):
            offset = round_index % len(names)
            for position, name in enumerate(names[offset:] + names[:offset], start=1):
                is_admm = name == "ADMM"
                result = SOLVERS[name](problem, settings, **(admm_parameters if is_admm else {}))
                verify_run(result, problem, initial, settings, histories[name], is_admm)
                if round_index >= WARMUPS:
                    samples.append({
                        "repeat": round_index - WARMUPS + 1,
                        "position_in_round": position,
                        "algorithm": name,
                        **{
                            key: getattr(result, key)
                            if is_admm or key not in {"matrix_construction_seconds", "factorization_seconds"}
                            else None for key in TIMES
                        },
                    })

        timings = summarize(samples, histories, problem)

    write_csv(RAW / "timing_repetitions.csv", samples)
    write_csv(SUMMARY / "pilot_timing.csv", timings)
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=ROOT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    write_artifact(SUMMARY / "pilot_revalidation_pytest.txt", lambda stream: stream.write(tests.stdout))
    status = "validated" if tests.returncode == 0 else "failed"
    write_json(SUMMARY / "pilot_revalidation.json", {
        "experiment_id": config["experiment_id"],
        "status": status,
        "dataset_sha256": dataset_sha,
        "warmups_per_algorithm": WARMUPS,
        "timed_runs_per_algorithm": REPEATS,
        "converged_timed_runs": len(samples),
        "order": "sequential rounds with rotating solver order",
        "clock": "time.perf_counter",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "threadpools": pools,
        "reference_objective": reference_objective,
        "reference_kkt_normalized": reference_kkt,
        "admm": residuals,
        "pytest_exit_code": tests.returncode,
    })
    print(f"Pilot {status}: {len(samples)} timed solves, all converged.")
    print(tests.stdout.splitlines()[-1])
    return tests.returncode


if __name__ == "__main__":
    sys.exit(main())
