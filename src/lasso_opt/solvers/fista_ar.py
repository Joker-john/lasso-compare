from math import sqrt
from time import perf_counter

import numpy as np

from ..proximal import soft_thresholding
from .common import SolverSettings, iterate


def fista_ar(problem, settings=SolverSettings()):
    """FISTA with the gradient restart criterion in the experiment guide."""
    start = perf_counter()
    initial = np.zeros(problem.p)
    y = initial.copy()
    t = 1.0
    L = problem.lipschitz()
    step = 1.0 / L if L > 0 else 1.0
    threshold = step * problem.regularization

    def update(x):
        nonlocal y, t
        x_new = soft_thresholding(y - step * problem.gradient(y), threshold)
        displacement = x_new - x
        if np.dot(y - x_new, displacement) > 0:
            t = 1.0
            y = x_new
        else:
            t_new = (1 + sqrt(1 + 4 * t * t)) / 2
            y = x_new + ((t - 1) / t_new) * displacement
            t = t_new
        return x_new

    return iterate(problem, settings, initial, update, start)
