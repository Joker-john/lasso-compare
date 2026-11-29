# COMP6704 LASSO Optimization — Reproducibility Package

**Project:** *A Comparative Study of Proximal-Gradient, Splitting, and Coordinate-Descent Methods for LASSO*

This package contains the source code, experiment drivers, tests, original experiment guide, and the exact Online News Popularity data archive needed to reproduce the LASSO experiments. Generated result tables, solver histories, figures, caches, and virtual environments are intentionally not included: the commands below regenerate them.

## 1. Package contents

```text
6704_reproducibility/
├── README.md
├── guide.md
├── requirements.txt
├── pytest.ini
├── .gitignore
├── data/
│   └── online_news/
│       └── online_news_popularity.zip
├── scripts/
│   ├── run_pilot.py
│   ├── validate_pilot.py
│   ├── run_experiments.py
│   ├── summarize_results.py
│   ├── make_figures.py
│   ├── run_supplementary.py
│   ├── plot_supplementary.py
│   └── verify_supplementary.py
├── src/lasso_opt/
│   ├── data.py
│   ├── experiments.py
│   ├── figures.py
│   ├── logging.py
│   ├── metrics.py
│   ├── objective.py
│   ├── online_news.py
│   ├── pilot.py
│   ├── proximal.py
│   ├── supplementary.py
│   └── solvers/
│       ├── ista.py
│       ├── fista.py
│       ├── fista_ar.py
│       ├── admm.py
│       ├── coordinate_descent.py
│       └── common.py
└── tests/
    ├── test_math.py
    └── test_solvers.py
```

The experiment design and parameter definitions are documented in `guide.md`. All solver implementations are in `src/lasso_opt/solvers/`; experiment orchestration is in `scripts/` and `src/lasso_opt/`.

## 2. Requirements and environment

### Supported platform

Use **Linux** (Ubuntu is suitable). The supplementary runner uses `fcntl` file locks and Linux CPU-affinity APIs (`os.sched_getaffinity` / `os.sched_setaffinity`). On Windows, run the project inside **WSL2** rather than native Windows. The timing results depend on the CPU, BLAS implementation, package versions, and system load.

The original validated environment recorded by the project was:

| Component | Recorded version |
|---|---:|
| Python | 3.13.13 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| Matplotlib | 3.11.2 |
| pandas | 3.1.1 |
| pytest | 9.2.0 |
| threadpoolctl | 3.8.0 |

The supplied `requirements.txt` retains the project's direct dependencies and explicitly includes **Pillow**, which is imported by the supplementary verification script. The requirements are not version-pinned; for the closest environment match, use the versions in the table above.

### Create the environment

Run these commands from the extracted `6704_reproducibility` directory:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Limit numerical libraries to one thread. This matches the experiment protocol and avoids uncontrolled parallel BLAS/OpenMP execution:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

The scripts also use `threadpoolctl` to enforce one numerical thread in the solver runs.

## 3. Run the tests

```bash
python -m pytest -q
```

The original project recorded **14 passing tests**. The tests cover the soft-thresholding operator, objective gradient, KKT residual, synthetic-data preprocessing, solver agreement, ADMM residual stopping conditions, and iteration-limit logging.

## 4. Reproduce the pilot and validate the solvers

First regenerate the pilot data, sklearn reference solution, solver histories, and pilot figures:

```bash
python scripts/run_pilot.py
```

Then independently audit the saved pilot and repeat the solver timing measurements:

```bash
python scripts/validate_pilot.py
```

The validation command checks numerical agreement, objective values, normalized KKT residuals, ADMM primal/dual residual criteria, and repeated timing. It also runs the unit tests. The core experiment runner requires the resulting `results/summary/pilot_revalidation.json` to have status `validated`, so do not skip this step.

Expected pilot outputs include:

- `results/raw/pilot/` — pilot configuration, generated dataset, sklearn reference, and per-solver records.
- `results/convergence/pilot/` — convergence histories and final coefficient vectors.
- `results/summary/pilot.csv`, `pilot_validation.json`, and `pilot_revalidation.json`.
- `figures/pilot_convergence.png` and `figures/pilot_kkt.png`.

## 5. Reproduce the core experiment suite

Run all required experiments and both FISTA adaptive-restart extension sweeps:

```bash
python scripts/run_experiments.py --experiment all
```

The `all` selection includes:

| Experiment | Conditions | Seeds | Solvers |
|---|---|---:|---|
| Regularization strength | α ∈ {0.01, 0.05, 0.10, 0.20} | 5 | ISTA, FISTA, ADMM, Coordinate Descent |
| Feature correlation | ρ ∈ {0, 0.5, 0.9} | 5 | ISTA, FISTA, ADMM, Coordinate Descent |
| Problem size | 300×100, 500×300, 1000×500, 300×500 | 5 | ISTA, FISTA, ADMM, Coordinate Descent |
| Diabetes regression | 5 train/test splits | 5 | ISTA, FISTA, ADMM, Coordinate Descent |
| ADMM penalty | ρ_ADMM ∈ {0.1, 1, 10} | 5 | ADMM |
| FISTA-AR: regularization | Same four α values | 5 | FISTA-AR |
| FISTA-AR: correlation | Same three ρ values | 5 | FISTA-AR |

This is the full 290-solve core/extension suite described in the project results. Synthetic datasets are generated by the code. Diabetes is loaded from scikit-learn. No manual download is required for these experiments.

Aggregate the seed-level results and regenerate the core figures:

```bash
python scripts/summarize_results.py
python scripts/make_figures.py
```

The runner saves seed-level JSON records and NPZ convergence histories. It can resume from completed records when their saved configurations match. Do not run two experiment processes concurrently in the same project directory.

For the required experiments without the FISTA-AR extensions, use:

```bash
python scripts/run_experiments.py --experiment required
python scripts/summarize_results.py --required-only
python scripts/make_figures.py
```

## 6. Reproduce the supplementary experiments (Tasks A, B, and C)

Run the supplementary tasks **in this order**. Task B requires the validated Task A output; Task C requires both Task A and Task B validation files.

### Select a CPU

The supplementary benchmark pins the process to one allowed CPU. The original experiment used logical CPU 23. To use CPU 23 on the original 24-CPU host, set:

```bash
CPU_ID=23
```

On another Linux machine, select an allowed CPU instead. The following chooses the highest CPU in the current process affinity mask:

```bash
CPU_ID="$(python -c 'import os; print(max(os.sched_getaffinity(0)))')"
```

Use the same `CPU_ID` for all three tasks. Changing the CPU or numerical-library environment can change wall-clock measurements.

### Task A — Paired FISTA versus FISTA-AR timing

```bash
python scripts/run_supplementary.py --task A --cpu "$CPU_ID"
python scripts/plot_supplementary.py --task A
```

Task A uses the 35 matched data/regularization entries from the two restart sweeps. For each entry it performs 10 warm-up runs per solver followed by 30 alternating-order timed pairs. It records 1,050 pairs (2,100 measured solver runs), plus 700 warm-up solver runs. The timing table and per-entry bootstrap summaries are written under `results/raw/restart_paired/` and `results/summary/`; figures are written under `figures/restart_paired/`.

### Task B — Full-resolution convergence and objective-increase diagnostics

```bash
python scripts/run_supplementary.py --task B --cpu "$CPU_ID"
python scripts/plot_supplementary.py --task B
```

Task B checks every iteration for three selected conditions (low correlation, high correlation, and strong regularization), five seeds, and five solvers (ISTA, FISTA, ADMM, Coordinate Descent, FISTA-AR): 75 diagnostic solves. It records full objective/KKT trajectories and objective-increase events. Outputs are saved under `results/raw/convergence_detailed/`, `results/summary/`, and `figures/convergence_detailed/`.

### Task C — Online News Popularity

```bash
python scripts/run_supplementary.py --task C --cpu "$CPU_ID"
python scripts/plot_supplementary.py --task C
```

Task C evaluates the four baseline solvers on five random train/test splits of the UCI Online News Popularity dataset: 20 solves total. The dataset archive is included in this package, so no network download is required. The code verifies the archive SHA-256 before reading it.

The archive SHA-256 is:

```text
dba2ae526f62ccef6f2f8efb53b0268319f4d0d2719bb98d88958cfe31d58a22
```

The dataset contains 39,644 usable rows and 58 numerical predictors after excluding `url` and `timedelta`; the target is `shares`. Feature scaling, target centering, and λ are computed from each training split only.

## 7. Final supplementary verification

After Tasks A, B, and C have completed and their figures have been generated, save a fresh pytest log at the path expected by the verification script:

```bash
set -o pipefail
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q \
  | tee results/summary/supplementary_pytest.txt
```

Then run:

```bash
python scripts/verify_supplementary.py
```

The verification checks the paired-timing records, the 75 detailed trajectories, the 20 Online News runs, the 11 supplementary figures, the saved CSV outputs, and the original-artifact SHA-256 manifest. It also reruns the supplementary entry points against their saved checkpoints to verify that the tabular outputs are reproducible.

A successful run prints a message reporting the number of verified solves, figures, reproduced CSV files, and unchanged baseline artifacts.

## 8. Main generated output locations

| Location | Contents |
|---|---|
| `results/raw/` | Per-run JSON records and supplementary raw CSV/NPZ artifacts |
| `results/convergence/` | Core solver convergence histories |
| `results/summary/` | Pilot, per-seed, aggregate, and supplementary result tables |
| `figures/` | Pilot, core, and supplementary figures |
| `results/raw/supplementary_validation/` | Baseline artifact hashes and validation metadata |

All result directories are created by the scripts. They are intentionally absent from this source-focused package so the experiments can be regenerated from a clean state.

## 9. Reproducibility notes and caveats

1. **Run order matters.** Pilot → pilot validation → core suite → aggregate tables/figures → supplementary A → supplementary B → supplementary C → supplementary plots → pytest log → final verification.
2. **Use a stable environment.** `run_experiments.py` records the numerical environment and checks it when resuming. Do not change NumPy/SciPy/BLAS versions halfway through a run.
3. **Use one thread and one CPU for supplementary timings.** The timings are machine-dependent; exact millisecond values should not be expected on different hardware.
4. **Do not edit baseline artifacts after Task A starts.** Task A creates a SHA-256 manifest of the core results, figures, report files (if present), and solver implementation files. Later verification checks that these files remain unchanged.
5. **The code is Linux-oriented.** The supplementary file lock and CPU-affinity operations are not supported by native Windows Python. Use Linux or WSL2.
6. **Dataset attribution.** Online News Popularity is from Fernandes, Vinagre, Cortez, and Sernadela (2015), UCI Machine Learning Repository, DOI `10.24432/C5NS3V`, licensed under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/.
