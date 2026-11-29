from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky

from .objective import Array, LassoProblem


@dataclass(frozen=True)
class SyntheticConfig:
    n: int
    p: int
    nonzero: int
    rho_corr: float
    snr_db: float
    alpha: float
    seed: int


@dataclass(frozen=True)
class DiabetesSplit:
    problem: LassoProblem
    test_features: Array
    test_targets: Array
    target_mean: float
    train_indices: np.ndarray
    test_indices: np.ndarray

    def test_mse(self, coefficients):
        predictions = self.test_features @ coefficients + self.target_mean
        return float(np.mean((predictions - self.test_targets) ** 2))


def diabetes_regression(seed: int, alpha: float) -> DiabetesSplit:
    from sklearn.datasets import load_diabetes

    features, targets = load_diabetes(return_X_y=True, scaled=False)
    indices = np.random.default_rng(seed).permutation(len(targets))
    n_test = (len(targets) + 4) // 5
    train_indices, test_indices = indices[n_test:], indices[:n_test]
    train, test = features[train_indices], features[test_indices]
    center, scale = train.mean(axis=0), train.std(axis=0)
    train = np.asfortranarray((train - center) / scale)
    train_targets = targets[train_indices]
    target_mean = float(train_targets.mean())
    centered = train_targets - target_mean
    lambda_max = float(np.linalg.norm(train.T @ centered / len(centered), ord=np.inf))
    return DiabetesSplit(
        LassoProblem(train, centered, alpha * lambda_max), (test - center) / scale,
        targets[test_indices], target_mean, train_indices, test_indices,
    )


def synthetic_regression(config: SyntheticConfig) -> tuple[LassoProblem, Array, float]:
    rng = np.random.default_rng(config.seed)
    indices = np.arange(config.p)
    covariance = config.rho_corr ** np.abs(indices[:, None] - indices)
    factor = cholesky(covariance, lower=True)
    A = rng.standard_normal((config.n, config.p)) @ factor.T
    A -= A.mean(axis=0)
    A /= A.std(axis=0)
    A = np.asfortranarray(A)

    support = rng.choice(config.p, config.nonzero, replace=False)
    x_true = np.zeros(config.p)
    x_true[support] = (
        rng.choice([-1.0, 1.0], size=config.nonzero)
        * rng.uniform(0.5, 2.0, size=config.nonzero)
    )
    signal = A @ x_true
    noise = rng.standard_normal(config.n)
    noise -= noise.mean()
    noise *= np.sqrt(signal.var() / 10 ** (config.snr_db / 10)) / noise.std()
    measured_snr = float(10 * np.log10(signal.var() / noise.var()))
    b = signal + noise
    b -= b.mean()
    lambda_max = float(np.max(np.abs(A.T @ b / config.n)))
    return LassoProblem(A, b, config.alpha * lambda_max), x_true, measured_snr
