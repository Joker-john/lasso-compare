from math import sqrt
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..proximal import soft_thresholding
from .common import SolverSettings, iterate


def admm(problem, settings=SolverSettings(), *, rho_admm=1.0, eps_abs=1e-6, eps_rel=1e-4):
    start = perf_counter()
    if not np.isfinite(rho_admm) or rho_admm <= 0:
        raise ValueError("ADMM rho must be finite and positive")
    if not all(np.isfinite(eps) and eps > 0 for eps in (eps_abs, eps_rel)):
        raise ValueError("ADMM tolerances must be finite and positive")
    x = np.zeros(problem.p)
    z = np.zeros(problem.p)
    u = np.zeros(problem.p)
    z_previous = z
    threshold = problem.regularization / rho_admm
    dimension_tolerance = sqrt(problem.p) * eps_abs

    construction_start = perf_counter()
    H = problem.A.T @ problem.A / problem.n
    H.flat[::problem.p + 1] += rho_admm
    construction_seconds = perf_counter() - construction_start
    factorization_start = perf_counter()
    factor = cho_factor(H, lower=True, check_finite=False)
    factorization_seconds = perf_counter() - factorization_start

    def update(z_old):
        nonlocal x, z, u, z_previous
        x = cho_solve(factor, problem.q + rho_admm * (z_old - u), check_finite=False)
        z = soft_thresholding(x + u, threshold)
        u += x - z
        z_previous = z_old
        return z

    def residual_check():
        norm = np.linalg.norm
        primal = float(norm(x - z))
        dual = float(rho_admm * norm(z - z_previous))
        epsilon_primal = dimension_tolerance + eps_rel * max(norm(x), norm(z))
        epsilon_dual = dimension_tolerance + eps_rel * rho_admm * norm(u)
        residuals = {
            "primal_residual": primal,
            "dual_residual": dual,
            "epsilon_primal": epsilon_primal,
            "epsilon_dual": epsilon_dual,
        }
        return residuals, primal <= epsilon_primal and dual <= epsilon_dual

    return iterate(
        problem, settings, z, update, start, residual_check=residual_check,
        matrix_construction_seconds=construction_seconds,
        factorization_seconds=factorization_seconds,
    )
