# COMP6704 Individual Assignment
# Codex Experimental Execution Guide

## Project Title

**A Comparative Study of Proximal Gradient, Accelerated Gradient, ADMM, and Coordinate Descent Methods for LASSO Optimization**

---

# 0. Instructions to Codex

You are responsible for implementing and conducting a complete optimization research project for the COMP6704 Advanced Topics in Optimization individual assignment.

Your responsibilities include:

1. Understanding the mathematical optimization problem.
2. Implementing four optimization algorithms independently.
3. Designing and generating synthetic datasets.
4. Running controlled experiments.
5. Evaluating convergence, numerical stability, computational complexity, and solution quality.
6. Producing reproducible experimental results and visualizations.
7. Preparing materials for a research report of up to 10 pages.

**Important execution principles:**

- Implement the optimization algorithms yourself using NumPy and SciPy.
- Do not simply call sklearn's Lasso implementation as the main solver.
- Use sklearn only for dataset loading and optional reference validation.
- Keep all algorithms mathematically consistent with the same objective function.
- Do not fabricate experimental results or conclusions.
- Do not silently modify the experimental settings.
- Save intermediate results to disk so experiments can be resumed.
- Run a small pilot experiment before launching the complete experiment suite.
- If an implementation or experiment fails, investigate and document the reason rather than hiding the failure.

Work in the existing project directory. Inspect existing files before creating or modifying anything. Do not overwrite unrelated user files.

# 1. Research Objectives

## 1.1 Main Research Question

For the same LASSO convex optimization problem, how do different optimization algorithms perform under different data conditions?

Specifically, investigate:

1. How do different algorithms converge?
2. Does Nesterov acceleration significantly improve convergence?
3. How does ADMM's penalty parameter affect convergence?
4. How does feature correlation affect optimization performance?
5. How does problem dimensionality affect computational efficiency?
6. Which algorithms are more suitable for different problem structures?

## 1.2 Research Hypotheses

The following are hypotheses to be tested, NOT predetermined conclusions.

H1: FISTA should generally require fewer iterations than ISTA because of its accelerated convergence rate.

H2: FISTA may exhibit non-monotonic objective values during optimization.

H3: ADMM performance may depend significantly on its penalty parameter.

H4: Highly correlated features may affect the convergence behavior of coordinate descent and proximal gradient methods.

H5: Coordinate descent may be computationally competitive for sparse regression problems.

H6: ADMM may suffer from relatively high initialization costs because of matrix factorization.

All hypotheses must be evaluated using actual experimental results.

# 2. Mathematical Problem Formulation

## 2.1 LASSO Objective

Given:

- A: feature matrix, A ∈ R^(n×p)
- b: target vector, b ∈ R^n
- x: optimization variable, x ∈ R^p
- n: number of samples
- p: number of features
- λ: regularization parameter

Solve:

    minimize_x F(x)

where:

    F(x) = (1 / 2n) ||Ax - b||_2^2 + λ ||x||_1

The objective contains two components:

1. Least Squares Loss:
   
       f(x) = (1 / 2n) ||Ax - b||_2^2

2. L1 Regularization:

       g(x) = λ ||x||_1

The first component is smooth and convex.

The second component is convex but non-differentiable at zero.

The problem is therefore a composite convex optimization problem.

## 2.2 Gradient and Lipschitz Constant

The gradient of the smooth component is:

    grad f(x) = A.T @ (A @ x - b) / n

Its Lipschitz constant is:

    L = lambda_max(A.T @ A) / n

Equivalently:

    L = ||A||_2^2 / n

Use the spectral norm or a numerically reliable equivalent to calculate L.

Do not confuse the largest eigenvalue L with the LASSO regularization parameter λ.

## 2.3 Soft Thresholding Operator

Implement:

    soft_thresholding(z, tau) =
        sign(z) * maximum(abs(z) - tau, 0)

This is the proximal operator of the L1 norm.

All four algorithms must use the same objective and regularization convention.

## 2.4 Regularization Parameter

Calculate:

    lambda_max = ||A.T @ b||_infinity / n

This formula assumes the target has been centered and there is no separately optimized intercept.

Define:

    lambda = alpha * lambda_max

Use:

    alpha ∈ {0.01, 0.05, 0.10, 0.20}

For each dataset, calculate lambda_max independently.

When alpha >= 1, the zero vector is an optimal solution under this formulation. Our main experiments use alpha < 1.

# 3. Algorithms to Implement

Implement the following four algorithms independently.

## 3.1 ISTA

Iterative Shrinkage-Thresholding Algorithm.

Update:

    x_new = soft_thresholding(
        x - grad_f(x) / L,
        lambda / L
    )

Initialization:

    x_0 = 0

Use the calculated Lipschitz constant L.

Do not introduce momentum or acceleration.

## 3.2 FISTA

Fast Iterative Shrinkage-Thresholding Algorithm.

Initialization:

    x_0 = 0
    y_0 = x_0
    t_0 = 1

Update:

    x_new = soft_thresholding(
        y - grad_f(y) / L,
        lambda / L
    )

    t_new = (1 + sqrt(1 + 4 * t^2)) / 2

    y_new = x_new + ((t - 1) / t_new) * (x_new - x)

Then:

    x = x_new
    y = y_new
    t = t_new

Important:

- Implement standard FISTA without adaptive restart for the main comparison.
- Do not artificially enforce monotonic objective values.
- Record objective values even if they temporarily increase.

The theoretical convergence rate for the convex composite objective is O(1/k^2) in objective error.

## 3.3 ADMM

First introduce a second variable z:

    minimize_x,z:
        (1 / 2n) ||Ax - b||_2^2 + lambda ||z||_1

    subject to:
        x = z

Use scaled ADMM.

Initialization:

    x_0 = 0
    z_0 = 0
    u_0 = 0

Precompute:

    G = A.T @ A / n
    q = A.T @ b / n

For fixed ADMM penalty parameter rho:

    H = G + rho * I

x update:

    H @ x_new = q + rho * (z - u)

z update:

    z_new = soft_thresholding(
        x_new + u,
        lambda / rho
    )

u update:

    u_new = u + x_new - z_new

Numerical implementation requirements:

- Never explicitly calculate H inverse.
- Use Cholesky factorization.
- Factorize H once for each fixed rho.
- Reuse the factorization during subsequent iterations.
- Record matrix construction and factorization time separately.

The solution used for objective and KKT evaluation should be z, because z is the variable directly associated with the L1 regularization.

Primal residual:

    r = x - z

Dual residual:

    s = rho * (z_new - z_old)

Use the standard absolute and relative stopping criteria:

    epsilon_primal =
        sqrt(p) * epsilon_abs
        + epsilon_rel * max(||x||_2, ||z||_2)

    epsilon_dual =
        sqrt(p) * epsilon_abs
        + epsilon_rel * ||rho * u||_2

Set:

    epsilon_abs = 1e-6
    epsilon_rel = 1e-4

ADMM must satisfy:

1. Primal residual criterion.
2. Dual residual criterion.
3. Common normalized KKT residual criterion.

All three conditions must be satisfied before declaring convergence.

Baseline ADMM penalty parameter:

    rho_ADMM = 1.0

The parameter sensitivity experiment will test additional values.

## 3.4 Cyclic Coordinate Descent

Implement cyclic coordinate descent.

Assume:

    c_j = ||A_j||_2^2 / n

Maintain the residual:

    r = b - A @ x

For each coordinate j:

    rho_j = A_j.T @ (r + A_j * x_j) / n

    x_j_new = soft_thresholding(rho_j, lambda) / c_j

    delta = x_j_new - x_j

    r = r - A_j * delta

    x_j = x_j_new

One iteration means one complete sweep through all p coordinates.

The implementation should use residual updates rather than recomputing the complete prediction vector after every coordinate update.

Use cyclic coordinate ordering for the baseline.

Do not silently switch to random coordinate selection.

# 4. Data Generation

Two types of datasets will be used.

## 4.1 Synthetic Sparse Regression

Generate:

    b = A @ x_true + noise

The true parameter vector x_true must be sparse.

Basic settings:

| Parameter | Value |
|---|---:|
| Samples n | 500 |
| Features p | 300 |
| Nonzero coefficients | 20 |
| Noise distribution | Gaussian |
| SNR | 10 dB |
| Random seeds | 0, 1, 2, 3, 4 |

Generation procedure:

1. Generate a Gaussian feature matrix.
2. Standardize each feature column.
3. Randomly select 20 nonzero coefficients.
4. Generate nonzero coefficients with randomly selected signs and magnitudes between 0.5 and 2.0.
5. Generate the target vector.
6. Add Gaussian noise.

Noise variance must satisfy:

    SNR_dB = 10 * log10(
        Var(A @ x_true) / Var(noise)
    )

Use the desired SNR of 10 dB.

After generation, center b.

Use NumPy's default_rng(seed) for reproducibility.

## 4.2 Feature Correlation

Generate correlated Gaussian features using:

    Sigma[i,j] = rho_corr ** abs(i-j)

Use:

    rho_corr ∈ {0.0, 0.5, 0.9}

Construct Sigma using a Cholesky decomposition.

Then:

    A_raw = Z @ Cholesky(Sigma).T

Standardize every column to zero mean and unit variance.

This experiment investigates the influence of feature correlation on optimization behavior.

IMPORTANT:

Use the symbol rho_corr for feature correlation and rho_ADMM for the ADMM penalty parameter. They are different experimental variables.

## 4.3 Real-world Dataset: Diabetes

Use:

    sklearn.datasets.load_diabetes()

Dataset properties:

- 442 samples
- 10 features
- Regression problem

Preprocessing:

1. Split data into 80% training and 20% testing.
2. Use five random seeds: 0–4.
3. Fit feature standardization using training data only.
4. Apply the same transformation to test data.
5. Center the training target.
6. Do not penalize an explicit intercept.
7. Recover the intercept when calculating test predictions.

Calculate lambda_max from the training set only.

Use:

    alpha = 0.05

Evaluate both optimization quality and test-set prediction performance.

Never use test data to calculate gradients, lambda_max, or optimization parameters.

# 5. Experimental Plan

Conduct the experiments in the following order.

## Experiment 0: Pilot Experiment

Purpose:

Verify that all four implementations are correct before launching the full experiment suite.

Settings:

    n = 100
    p = 50
    nonzero coefficients = 5
    rho_corr = 0.2
    SNR = 10 dB
    alpha = 0.05
    seed = 0

Run all four algorithms.

Check:

- Objective function values.
- KKT residuals.
- Convergence behavior.
- Numerical stability.
- Agreement with sklearn Lasso as an independent reference implementation.

Do not proceed to full experiments if the pilot fails.

## Experiment 1: Regularization Strength Sweep

Research question:

How does L1 regularization strength affect the convergence behavior and sparsity of different algorithms?

Settings:

    n = 500
    p = 300
    nonzero coefficients = 20
    rho_corr = 0.5
    SNR = 10 dB

Test:

    alpha = {0.01, 0.05, 0.10, 0.20}

Use five random seeds.

For each generated dataset, all algorithms must receive exactly the same data and lambda.

Record:

- Objective function.
- KKT residual.
- Runtime.
- Iteration count.
- Number of nonzero coefficients.
- Support recovery F1 score.

Required figures:

1. Objective Function vs. Iterations.
2. KKT Residual vs. Iterations.
3. Runtime vs. Regularization Strength.
4. Iterations vs. Regularization Strength.
5. Number of Nonzero Coefficients vs. Regularization Strength.

## Experiment 2: Feature Correlation Sweep

Research question:

How does feature correlation influence optimization performance?

Settings:

    n = 500
    p = 300
    nonzero coefficients = 20
    alpha = 0.05
    SNR = 10 dB

Test:

    rho_corr = {0.0, 0.5, 0.9}

Use five random seeds.

For each condition:

1. Generate the correlated feature matrix.
2. Standardize columns.
3. Generate the sparse regression target.
4. Calculate lambda.
5. Run all four algorithms.

Record:

- Condition number.
- Runtime.
- Iteration count.
- Final objective.
- Final KKT residual.

Required figures:

1. Runtime vs. Feature Correlation.
2. Iterations vs. Feature Correlation.
3. Condition Number vs. Feature Correlation.
4. KKT Residual vs. Iterations.

Discuss the relationship between feature correlation, conditioning, and convergence behavior.

## Experiment 3: Problem Size Sweep

Research question:

How does problem dimensionality affect computational efficiency?

Use the following configurations:

| Group | n | p |
|---|---:|---:|
| A | 300 | 100 |
| B | 500 | 300 |
| C | 1000 | 500 |
| D | 300 | 500 |

Set the number of nonzero coefficients to approximately 5% of p.

Other settings:

    rho_corr = 0.5
    alpha = 0.05
    SNR = 10 dB

Use five random seeds.

Record:

- Total runtime.
- Matrix factorization time for ADMM.
- Iterative optimization time.
- Iteration count.
- Peak memory usage, if reliably available.
- Final KKT residual.
- Final objective.

Required figures:

1. Runtime vs. Problem Size.
2. Iterations vs. Problem Size.
3. Runtime vs. Number of Features.
4. ADMM Factorization Time vs. Problem Size.

For ADMM, clearly separate initialization and factorization costs from iterative optimization costs.

## Experiment 4: Real-world Diabetes Dataset

Research question:

Do the conclusions from synthetic data remain applicable to real regression data?

Settings:

    Dataset = Diabetes
    Train/Test = 80%/20%
    Seeds = {0, 1, 2, 3, 4}
    alpha = 0.05

Run all four algorithms.

Record:

- Training objective.
- Training KKT residual.
- Runtime.
- Iterations.
- Number of nonzero coefficients.
- Test MSE.

Required figures:

1. Objective Function vs. Iterations.
2. KKT Residual vs. Iterations.
3. Test MSE Comparison.
4. Runtime Comparison.

Discuss whether optimization efficiency and predictive accuracy show the same ranking.

## Experiment 5: ADMM Penalty Parameter Sensitivity

Research question:

How does the ADMM penalty parameter influence convergence?

Use the baseline synthetic dataset:

    n = 500
    p = 300
    rho_corr = 0.5
    alpha = 0.05
    SNR = 10 dB

Test:

    rho_ADMM = {0.1, 1.0, 10.0}

Use five random seeds.

Record:

- Runtime.
- Iteration count.
- Primal residual.
- Dual residual.
- KKT residual.
- Objective value.

Required figures:

1. Primal Residual vs. Iterations.
2. Dual Residual vs. Iterations.
3. KKT Residual vs. Iterations.
4. Runtime vs. ADMM Penalty Parameter.

# 6. Evaluation Metrics

## 6.1 Objective Function

Calculate:

    F(x) = ||A @ x - b||_2^2 / (2*n)
           + lambda * ||x||_1

Record objective values during optimization.

## 6.2 KKT Residual

For LASSO, optimality requires:

    0 ∈ grad_f(x*) + lambda * partial(||x*||_1)

Calculate coordinate-wise KKT violations.

Let:

    g = A.T @ (A @ x - b) / n

For each coordinate j:

If x_j > tolerance:

    violation_j = abs(g_j + lambda)

If x_j < -tolerance:

    violation_j = abs(g_j - lambda)

Otherwise:

    violation_j = max(abs(g_j) - lambda, 0)

Use:

    tolerance = 1e-8

Define:

    KKT_raw = max(violation_j)

Normalize:

    KKT_normalized = KKT_raw / max(
        1,
        lambda,
        ||A.T @ b / n||_infinity
    )

Common convergence criterion:

    KKT_normalized <= 1e-5

For ADMM, calculate the KKT residual using z.

## 6.3 Runtime

Use time.perf_counter().

Record:

- Preprocessing time.
- Matrix factorization time.
- Iterative optimization time.
- Total end-to-end solver time.

Use the same hardware and software environment.

Do not include plotting or report generation in solver runtime.

## 6.4 Iteration Count

ISTA: one proximal gradient update.

FISTA: one accelerated proximal gradient update.

ADMM: one complete x/z/u update.

Coordinate Descent: one complete sweep over all p coordinates.

Clearly document these definitions.

## 6.5 Sparsity

Define the support as:

    support = abs(x) > 1e-4

Record:

    number_nonzero = sum(support)

For synthetic datasets, compare estimated support with the true support.

Calculate Precision, Recall, and F1 score.

## 6.6 Test MSE

For the Diabetes dataset:

    MSE = mean((y_test - y_pred)**2)

Recover the unpenalized intercept using training means.

Do not use test data for optimization.

# 7. Fair Comparison Requirements

All four algorithms must satisfy the following controls:

1. Same dataset.
2. Same feature preprocessing.
3. Same regularization parameter.
4. Same initial solution x0 = 0.
5. Same numerical precision: float64.
6. Same maximum iteration count.
7. Same stopping criterion.
8. Same hardware environment.
9. Same random seeds.
10. Same convergence-history recording frequency.

Set:

    max_iter = 20000
    check_every = 10

Evaluate KKT residual every 10 iterations, including the final iteration.

For ADMM, additionally require the standard primal and dual residual criteria.

If an algorithm reaches max_iter without satisfying convergence criteria:

- Mark it as not converged.
- Save its final metrics.
- Do not claim it has converged.
- Investigate whether the failure is caused by algorithm parameters or implementation.

Do not compare only iteration counts. Actual wall-clock time is an essential evaluation metric.

# 8. Theoretical Complexity Analysis

Include the following theoretical comparison in the report.

| Algorithm | Approximate Cost |
|---|---|
| ISTA | O(np) per iteration |
| FISTA | O(np) per iteration |
| Coordinate Descent | O(np) per complete sweep |
| ADMM | O(np² + p³) preprocessing, approximately O(p²) per iteration with Cholesky reuse |

These estimates assume dense matrices and the specified implementations.

Discuss:

- The effect of feature dimension.
- The effect of sample dimension.
- The initialization cost of ADMM.
- The difference between theoretical iteration complexity and practical runtime.
- The effect of feature correlation on conditioning.

Do not present theoretical complexity as an experimentally measured result.

# 9. Code Architecture

Create a clean and modular project structure.

Recommended structure:

    project/
    |
    |-- CODEX_GUIDE.md
    |-- README.md
    |-- requirements.txt
    |
    |-- src/
    |   |-- lasso_opt/
    |       |-- __init__.py
    |       |-- objective.py
    |       |-- proximal.py
    |       |-- data.py
    |       |-- metrics.py
    |       |-- utils.py
    |       |
    |       |-- solvers/
    |           |-- __init__.py
    |           |-- ista.py
    |           |-- fista.py
    |           |-- admm.py
    |           |-- coordinate_descent.py
    |
    |-- scripts/
    |   |-- run_pilot.py
    |   |-- run_experiments.py
    |   |-- make_figures.py
    |   |-- summarize_results.py
    |
    |-- tests/
    |   |-- test_objective.py
    |   |-- test_proximal.py
    |   |-- test_solvers.py
    |   |-- test_kkt.py
    |
    |-- results/
    |   |-- raw/
    |   |-- summary/
    |   |-- convergence/
    |
    |-- figures/
    |
    |-- report/
        |-- outline.md
        |-- experimental_results.md

Adapt this structure if the existing repository already has an appropriate organization.

# 10. Validation and Unit Tests

Before running full experiments, implement the following tests.

## Test 1: Soft Thresholding

Verify:

- Positive values.
- Negative values.
- Values inside the threshold.
- Values exactly at the threshold.

## Test 2: Gradient Calculation

Compare the analytical gradient with a finite-difference approximation.

## Test 3: Known Analytical Solution

Construct:

    A = identity_matrix(n)

Then:

    F(x) = ||x - b||² / (2n) + lambda * ||x||_1

The analytical solution is:

    x_star = soft_thresholding(b, n * lambda)

Verify that all four algorithms converge to the same solution within numerical tolerance.

## Test 4: Cross-Algorithm Agreement

Run all four algorithms on a small synthetic dataset.

Verify:

- Similar final objective values.
- Small KKT residuals.
- Consistent estimated solutions where the solution is unique.

## Test 5: External Reference

Use:

    sklearn.linear_model.Lasso

with:

    fit_intercept=False
    max_iter=1000000
    tol=1e-12

Compare the final objective and KKT residual against the custom implementation.

This is only an independent validation reference, not one of the main algorithms.

# 11. Experimental Output Requirements

Every experiment must save machine-readable results.

For each run, save:

- Experiment ID.
- Algorithm.
- Dataset configuration.
- Random seed.
- Lambda.
- ADMM penalty parameter, if applicable.
- Convergence status.
- Iteration count.
- Runtime.
- Final objective.
- Final KKT residual.
- Number of nonzero coefficients.
- Test MSE, if applicable.

Save convergence histories separately.

Recommended formats:

- CSV for tabular experimental results.
- NPZ for numerical convergence histories.
- PNG or PDF for figures.
- JSON for experiment configuration.

Produce aggregated tables reporting:

    mean ± standard deviation

over the five random seeds.

Never discard failed runs from the summary. Report their convergence status and failure rate.

# 12. Optional Extension: FISTA with Adaptive Restart

Only implement this after all four baseline algorithms and required experiments are complete.

Add:

    FISTA-AR

Use a gradient-based adaptive restart criterion.

One suitable criterion is:

    dot(y_k - x_new, x_new - x_old) > 0

When the criterion is satisfied:

    t_new = 1
    y_new = x_new

Otherwise, use the standard FISTA momentum update.

Compare FISTA and FISTA-AR on:

- Lambda sweep.
- Feature correlation sweep.

This extension is optional and must not delay completion of the main project.

# 13. Literature Review and Research References

Use the following papers as initial references.

Classical foundations:

1. Beck, A. and Teboulle, M. (2009).
   A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems.

2. Boyd, S. et al. (2011).
   Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers.

3. Friedman, J., Hastie, T. and Tibshirani, R. (2010).
   Regularization Paths for Generalized Linear Models via Coordinate Descent.

Recent research directions to investigate:

4. Li and Lan (2025/2026).
   A Simple Uniformly Optimal Method Without Line Search for Convex Optimization.

5. Aujol et al. (2025).
   FISTA Restart Using an Automatic Estimation of the Growth Parameter.

Literature review requirements:

- Explain the mathematical principles of the algorithms.
- Discuss their convergence properties.
- Identify recent developments.
- Explain the motivation for the experimental comparisons.

Verify publication information, author lists, year, venue, DOI, and URLs before including references in the final report.

Do not fabricate references or claim to have read papers that were not accessed.

# 14. Execution Stages

Follow the stages in order.

## Stage 0: Repository Inspection

Inspect:

- Current working directory.
- Existing source files.
- Installed Python version.
- Available packages.
- Available CPU and memory.

Create a short project status summary.

Do not start the full experiments.

## Stage 1: Mathematical Implementation

Implement:

- Objective function.
- Gradient.
- Soft thresholding.
- ISTA.
- FISTA.
- ADMM.
- Coordinate Descent.
- KKT residual.
- Experiment logging.

Run unit tests.

Do not proceed until the mathematical implementations pass.

## Stage 2: Pilot Experiment

Run Experiment 0.

Check numerical agreement with sklearn.

Produce:

- One convergence figure.
- One KKT residual figure.
- One summary table.

Stop and debug if any algorithm produces inconsistent or invalid results.

## Stage 3: Core Experiments

Run:

1. Regularization Strength Sweep.
2. Feature Correlation Sweep.
3. Problem Size Sweep.
4. Diabetes Dataset.

Save all raw results and convergence histories.

Support resuming interrupted experiments.

Do not rerun completed experiments unless explicitly requested.

## Stage 4: ADMM Sensitivity

Run the ADMM penalty parameter experiment.

Analyze the relationship between rho_ADMM, primal residual, dual residual, KKT residual, and runtime.

## Stage 5: Result Analysis

Generate:

- Aggregated result tables.
- Convergence plots.
- Runtime comparisons.
- Sparsity comparisons.
- Condition number analysis.
- ADMM residual plots.

Prepare a concise experimental findings document.

All statements must be supported by actual results.

## Stage 6: Optional Extension

If time permits, implement FISTA-AR.

Do not compromise the completion of the required experiments.

## Stage 7: Report Preparation

Prepare a report draft with the following structure:

1. Abstract
2. Introduction
3. Related Work
4. Problem Formulation
5. Methodology
6. Experimental Setup
7. Experimental Results and Analysis
8. Discussion
9. Conclusion
10. References

The report must:

- Stay within 10 pages.
- Explain the connection to optimization concepts learned in COMP6704.
- Include mathematical formulations.
- Compare different algorithms.
- Discuss convergence and computational complexity.
- Include meaningful visualizations.
- Include limitations.
- Provide reproducibility information.

Use the NeurIPS 2025 template if available and appropriate.

Do not invent the student's name or student ID. Leave explicit placeholders if these details are unavailable.

# 15. Recommended Commands

Create a requirements.txt file containing the necessary dependencies.

At minimum:

    numpy
    scipy
    scikit-learn
    matplotlib
    pandas
    pytest

Optional:

    psutil
    threadpoolctl

Provide commands similar to:

    python -m pytest -q

    python scripts/run_pilot.py

    python scripts/run_experiments.py --experiment all

    python scripts/make_figures.py

    python scripts/summarize_results.py

Adapt command-line arguments to the actual implementation.

# 16. Final Deliverables

At the end of the project, provide:

1. Complete Python source code.
2. README.md with installation and execution instructions.
3. requirements.txt.
4. Unit test results.
5. Raw experimental results.
6. Aggregated experimental result tables.
7. All required figures.
8. Experimental findings summary.
9. Report outline or report draft.
10. A final execution summary.

The final execution summary must explicitly state:

- Which experiments were completed.
- Which experiments failed or did not converge.
- Which algorithms performed best under each condition.
- Whether the original research hypotheses were supported.
- Any implementation limitations.
- Exact commands required to reproduce the results.

# 17. Final Research Principle

The objective of this assignment is NOT to prove that one algorithm is universally superior.

The objective is to understand:

**Under what data conditions does each optimization algorithm perform better, and why?**

A rigorous negative result is more valuable than an unsupported positive conclusion.

Prioritize mathematical correctness, fair comparisons, reproducibility, and meaningful experimental analysis over the number of algorithms or the complexity of the implementation.
