from time import perf_counter

import numpy as np

from ..proximal import soft_thresholding
from .common import SolverSettings, iterate


def ista(problem, settings=SolverSettings()):
    start = perf_counter()
    initial = np.zeros(problem.p)
    L = problem.lipschitz()
    step = 1.0 / L if L > 0 else 1.0
    threshold = step * problem.regularization

    def update(x):
        return soft_thresholding(x - step * problem.gradient(x), threshold)

    return iterate(problem, settings, initial, update, start)
