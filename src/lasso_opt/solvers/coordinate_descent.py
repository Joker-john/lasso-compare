from time import perf_counter

import numpy as np

from .common import SolverSettings, iterate


def coordinate_descent(problem, settings=SolverSettings()):
    start = perf_counter()
    initial = np.zeros(problem.p)
    residual = problem.b.copy()
    curvature = np.einsum("ij,ij->j", problem.A, problem.A) / problem.n
    # Column views preserve the fixed cyclic order and the contiguous layout.
    coordinates = [
        (j, problem.A[:, j], curvature[j])
        for j in range(problem.p) if curvature[j] > 0
    ]
    lam = problem.regularization
    sample_count = problem.n

    def update(x):
        for j, column, c_j in coordinates:
            rho_j = (column @ residual) / sample_count + c_j * x[j]
            if rho_j > lam:
                new_value = (rho_j - lam) / c_j
            elif rho_j < -lam:
                new_value = (rho_j + lam) / c_j
            else:
                new_value = 0.0
            delta = new_value - x[j]
            if delta:
                residual[:] -= column * delta
                x[j] = new_value
        return x

    return iterate(problem, settings, initial, update, start)
