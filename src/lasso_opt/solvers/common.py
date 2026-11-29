from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..metrics import KKT_TOLERANCE, kkt_residual
from ..objective import Array


@dataclass(frozen=True)
class SolverSettings:
    max_iter: int = 20000
    check_every: int = 10
    kkt_tolerance: float = KKT_TOLERANCE

    def __post_init__(self):
        if self.max_iter <= 0 or self.check_every <= 0:
            raise ValueError("Iteration limit and check frequency must be positive")
        if not np.isfinite(self.kkt_tolerance) or self.kkt_tolerance <= 0:
            raise ValueError("KKT tolerance must be finite and positive")


@dataclass
class SolverResult:
    x: Array
    history: dict[str, np.ndarray]
    status: str
    preprocessing_seconds: float
    matrix_construction_seconds: float
    factorization_seconds: float
    iterative_seconds: float
    total_seconds: float


def iterate(
    problem, settings, initial, update, start, *,
    matrix_construction_seconds=0.0, factorization_seconds=0.0, residual_check=None,
):
    """Record the initial state, periodic checks, and the final iterate."""
    iterative_start = perf_counter()
    preprocessing = iterative_start - start
    x = initial
    records = []
    status = "max_iter"

    for iteration in range(settings.max_iter + 1):
        if iteration:
            x = update(x)
        if iteration % settings.check_every and iteration != settings.max_iter:
            continue

        residual = problem.A @ x - problem.b
        objective = problem.objective(x, residual)
        raw, normalized = kkt_residual(problem, x, problem.gradient(x, residual))
        record = {
            "iteration": iteration,
            "objective": objective,
            "kkt_raw": raw,
            "kkt_normalized": normalized,
        }
        residuals_ok = True
        if residual_check is not None:
            residuals, residuals_ok = residual_check()
            record.update(residuals)
        record["elapsed_seconds"] = perf_counter() - start
        records.append(record)

        if not all(np.isfinite(value) for value in record.values()):
            status = "nonfinite"
            break
        if normalized <= settings.kkt_tolerance and residuals_ok:
            status = "converged"
            break

    history = {key: np.array([record[key] for record in records]) for key in records[0]}
    end = perf_counter()
    return SolverResult(
        x, history, status, preprocessing, matrix_construction_seconds,
        factorization_seconds, end - iterative_start, end - start,
    )
