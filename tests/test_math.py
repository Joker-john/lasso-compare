import numpy as np

from lasso_opt.metrics import kkt_residual
from lasso_opt.objective import LassoProblem
from lasso_opt.proximal import soft_thresholding


def test_soft_thresholding():
    z = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(soft_thresholding(z, 2.0), [-1, 0, 0, 0, 0, 0, 1])


def test_gradient_centered_finite_difference():
    rng = np.random.default_rng(5)
    problem = LassoProblem(rng.normal(size=(17, 8)), rng.normal(size=17), 0.0)
    x = rng.normal(size=problem.p)
    step = 1e-6
    finite_difference = [
        (problem.objective(x + step * e) - problem.objective(x - step * e)) / (2 * step)
        for e in np.eye(problem.p)
    ]
    np.testing.assert_allclose(problem.gradient(x), finite_difference, atol=1e-8)


def test_kkt_coordinates_and_normalization():
    problem = LassoProblem(np.eye(4), np.array([20.0, 0.0, 0.0, 0.0]), 0.5)
    x = np.array([1.0, -1.0, 1e-8, 0.0])
    raw, normalized = kkt_residual(problem, x, np.array([-0.35, 0.45, -0.7, 0.4]))
    np.testing.assert_allclose([raw, normalized], [0.2, 0.04])
    raw, normalized = kkt_residual(problem, x, np.array([-1.0, 1.1, 0.3, 0.4]))
    np.testing.assert_allclose([raw, normalized], [0.6, 0.12])
