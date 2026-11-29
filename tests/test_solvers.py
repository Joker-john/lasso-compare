import numpy as np
import pytest
from sklearn.linear_model import Lasso

from lasso_opt.data import SyntheticConfig, synthetic_regression
from lasso_opt.metrics import kkt_residual
from lasso_opt.objective import LassoProblem
from lasso_opt.proximal import soft_thresholding
from lasso_opt.solvers import SOLVERS
from lasso_opt.solvers.common import SolverSettings


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_regression(SyntheticConfig(80, 30, 5, 0.35, 10.0, 0.05, 3))


def test_synthetic_preprocessing(synthetic):
    problem, x_true, snr_db = synthetic
    np.testing.assert_allclose(problem.A.mean(axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(problem.A.std(axis=0), 1.0, atol=1e-14)
    np.testing.assert_allclose(problem.b.mean(), 0.0, atol=1e-14)
    assert problem.A.dtype == problem.b.dtype == np.float64
    assert np.count_nonzero(x_true) == 5
    assert snr_db == pytest.approx(10.0)
    assert problem.regularization == pytest.approx(0.05 * problem.lambda_max)


@pytest.mark.parametrize("solve", SOLVERS.values(), ids=tuple(SOLVERS))
def test_identity_solution(solve):
    b = np.array([-4.0, -0.25, 0.0, 1.0, 2.0])
    problem = LassoProblem(np.eye(len(b)), b, 0.2)
    expected = soft_thresholding(b, problem.n * problem.regularization)
    result = solve(problem)
    assert result.status == "converged"
    np.testing.assert_allclose(result.x, expected, atol=6e-5, rtol=0)
    assert kkt_residual(problem, result.x)[1] <= 1e-5


def test_cross_algorithm_and_sklearn_agreement(synthetic):
    problem, _, _ = synthetic
    reference = Lasso(alpha=problem.regularization, fit_intercept=False, max_iter=1_000_000, tol=1e-12)
    reference.fit(problem.A, problem.b)
    ref_objective = problem.objective(reference.coef_)
    assert kkt_residual(problem, reference.coef_)[1] < 1e-10
    # This coefficient-level test uses a tighter KKT target than the benchmark.
    settings = SolverSettings(kkt_tolerance=1e-7)
    results = [solve(problem, settings) for solve in SOLVERS.values()]
    for result in results:
        assert result.status == "converged"
        assert result.history["kkt_normalized"][-1] <= settings.kkt_tolerance
        assert problem.objective(result.x) == pytest.approx(ref_objective, abs=1e-8)
        np.testing.assert_allclose(result.x, reference.coef_, atol=1e-6, rtol=0)
    for result in results[1:]:
        np.testing.assert_allclose(result.x, results[0].x, atol=2e-6, rtol=0)


def test_admm_requires_residual_criteria(synthetic):
    problem, _, _ = synthetic
    result = SOLVERS["ADMM"](problem, SolverSettings(check_every=1, kkt_tolerance=0.05))
    history = result.history
    assert result.status == "converged"
    criteria = (
        (history["primal_residual"] <= history["epsilon_primal"])
        & (history["dual_residual"] <= history["epsilon_dual"])
    )
    assert np.any((history["kkt_normalized"] <= 0.05) & ~criteria)
    assert criteria[-1]


@pytest.mark.parametrize("solve", SOLVERS.values(), ids=tuple(SOLVERS))
def test_iteration_limit_is_checked_and_logged(solve, synthetic):
    problem, _, _ = synthetic
    result = solve(problem, SolverSettings(max_iter=3, check_every=10, kkt_tolerance=1e-12))
    assert result.status == "max_iter"
    np.testing.assert_array_equal(result.history["iteration"], [0, 3])
    assert result.history["kkt_normalized"][-1] == pytest.approx(kkt_residual(problem, result.x)[1])
