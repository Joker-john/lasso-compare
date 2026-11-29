from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import svdvals

Array = NDArray[np.float64]


@dataclass
class LassoProblem:
    """Shared float64 problem with no intercept and standardized inputs if desired."""

    A: Array
    b: Array
    regularization: float
    q: Array = field(init=False)
    lambda_max: float = field(init=False)

    def __post_init__(self):
        self.A = np.asarray(self.A, dtype=np.float64, order="F")
        self.b = np.asarray(self.b, dtype=np.float64)
        if self.A.ndim != 2 or not all(self.A.shape) or self.b.shape != (self.A.shape[0],):
            raise ValueError("Expected a nonempty (n, p) matrix and an (n,) target")
        if not np.isfinite(self.A).all() or not np.isfinite(self.b).all():
            raise ValueError("Features and target must be finite")
        if not np.isfinite(self.regularization) or self.regularization < 0:
            raise ValueError("Regularization must be finite and nonnegative")
        self.q = self.A.T @ self.b / self.n
        self.lambda_max = float(np.max(np.abs(self.q)))

    @property
    def n(self):
        return self.A.shape[0]

    @property
    def p(self):
        return self.A.shape[1]

    def objective(self, x, residual=None):
        if residual is None:
            residual = self.A @ x - self.b
        return float(residual @ residual / (2 * self.n) + self.regularization * np.abs(x).sum())

    def gradient(self, x, residual=None):
        if residual is None:
            residual = self.A @ x - self.b
        return self.A.T @ residual / self.n

    def lipschitz(self):
        return float(svdvals(self.A, check_finite=False)[0] ** 2 / self.n)
