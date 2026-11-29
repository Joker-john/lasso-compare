import numpy as np

ACTIVE_TOLERANCE = 1e-8
SUPPORT_TOLERANCE = 1e-4
KKT_TOLERANCE = 1e-5


def kkt_residual(problem, x, gradient=None):
    """Return the maximum coordinate violation and its normalized value."""
    if gradient is None:
        gradient = problem.gradient(x)
    lam = problem.regularization
    violations = np.where(
        np.abs(x) > ACTIVE_TOLERANCE,
        np.abs(gradient + lam * np.sign(x)),
        np.maximum(np.abs(gradient) - lam, 0.0),
    )
    raw = float(np.max(violations))
    return raw, raw / max(1.0, lam, problem.lambda_max)


def support_metrics(x, x_true):
    estimated = np.abs(x) > SUPPORT_TOLERANCE
    truth = x_true != 0
    true_positives = int(np.count_nonzero(estimated & truth))
    estimated_count = int(np.count_nonzero(estimated))
    true_count = int(np.count_nonzero(truth))
    return {
        "number_nonzero": estimated_count,
        "support_precision": true_positives / estimated_count if estimated_count else 0.0,
        "support_recall": true_positives / true_count if true_count else 0.0,
        "support_f1": 2 * true_positives / (estimated_count + true_count)
        if estimated_count + true_count else 0.0,
    }
