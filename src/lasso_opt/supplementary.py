"""Supplementary benchmarks with isolated outputs and baseline provenance checks."""

from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .experiments import EXTENSION, artifact_paths, cases, prepare, saved_record
from .logging import write_csv, write_json, write_npz
from .metrics import kkt_residual
from .pilot import SETTINGS
from .solvers import SOLVERS
from .solvers.fista_ar import fista_ar

PAIR = {"FISTA": SOLVERS["FISTA"], "FISTA-AR": fista_ar}
WARMUPS = 10
REPEATS = 30
BOOTSTRAPS = 10_000
INCREASE_THRESHOLD = 1e-12
DETAILED_CASES = {
    "low_correlation": ("correlation", "corr_0"),
    "high_correlation": ("correlation", "corr_0.9"),
    "strong_regularization": ("regularization", "alpha_0.2"),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def preserve_baseline(root):
    destination = root / "results/raw/supplementary_validation/baseline_sha256.json"
    if not destination.exists():
        paths = [
            path for directory in ("results", "figures", "report", "src/lasso_opt/solvers")
            for path in (root / directory).rglob("*")
            if path.is_file() and not any(part.startswith(".") or part == "__pycache__"
                                          for part in path.relative_to(root).parts)
        ]
        write_json(destination, {str(path.relative_to(root)): digest(path) for path in sorted(paths)})
    saved = json.loads(destination.read_text())
    for path, expected in saved.items():
        if digest(root / path) != expected:
            raise RuntimeError(f"Original project artifact changed: {path}")
    return len(saved)


def matched_baselines(root, case):
    baseline = replace(case, experiment=EXTENSION[case.experiment])
    matches = ((baseline, "FISTA"), (case, "FISTA-AR"))
    records = {}
    vectors = {}
    for original, name in matches:
        records[name] = saved_record(root, original, name)
        if records[name] is None or records[name]["status"] != "converged":
            raise RuntimeError(f"Missing validated source for {original} and {name}")
        with np.load(artifact_paths(root, original, name)[1], allow_pickle=False) as history:
            vectors[name] = history["x"]
    return records, vectors


def distribution(values):
    q1, median, q3 = np.quantile(values, (0.25, 0.5, 0.75))
    return {
        "mean": float(np.mean(values)), "median": float(median), "std": float(np.std(values, ddof=1)),
        "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
    }


def bootstrap_mean(values, rng):
    data = np.asarray(values)
    draw = rng.integers(len(data), size=(BOOTSTRAPS, len(data)))
    return tuple(float(q) for q in np.quantile(data[draw].mean(axis=1), (0.025, 0.975)))


def reduction(baseline, candidate):
    return float(100 * (baseline - candidate) / baseline) if baseline else 0.0


def verify_pair_result(name, result, record, coefficients):
    history = result.history
    if result.status != "converged" or history["kkt_normalized"][-1] > SETTINGS.kkt_tolerance:
        raise RuntimeError(f"Repeated solve failed: {name}")
    assert int(history["iteration"][-1]) == record["iterations"]
    assert result.x.dtype == np.float64
    np.testing.assert_allclose(result.x, coefficients, rtol=0, atol=1e-12)
    assert result.total_seconds > 0


def paired_case(root, case, output, cpu):
    checkpoint = output / "conditions" / case.experiment / case.condition / f"seed_{case.seed}.json"
    records, coefficients = matched_baselines(root, case)
    common = {
        "sweep": EXTENSION[case.experiment], "condition": case.condition,
        "condition_value": case.condition_value, "seed": case.seed,
        "dataset_sha256": records["FISTA"]["dataset_sha256"], "lambda": records["FISTA"]["lambda"],
        "cpu": cpu, "threads": 1,
    }
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        if saved["condition"] != common or saved["warmups_per_algorithm"] != WARMUPS or len(saved["rows"]) != REPEATS:
            raise RuntimeError(f"Incompatible paired benchmark checkpoint: {checkpoint}")
        return saved["rows"]

    problem, _, _, meta = prepare(case)
    for prior in records.values():
        assert (prior["dataset_sha256"], prior["lambda"]) == (meta["dataset_sha256"], meta["lambda"])
    rows = []
    order = tuple(PAIR)
    for index in range(WARMUPS + REPEATS):
        order = order[::-1] if index else order
        measurements = {}
        for name in order:
            result = PAIR[name](problem, SETTINGS)
            measurements[name] = (result, records[name], coefficients[name])
        for name, measured in measurements.items():
            verify_pair_result(name, *measured)
        if index < WARMUPS:
            continue
        baseline = measurements["FISTA"][0]
        candidate = measurements["FISTA-AR"][0]
        rows.append({
            **common, "pair": index - WARMUPS + 1, "first": order[0],
            "fista_seconds": baseline.total_seconds, "fista_ar_seconds": candidate.total_seconds,
            "fista_iterations": int(baseline.history["iteration"][-1]),
            "fista_ar_iterations": int(candidate.history["iteration"][-1]),
            "delta_time_seconds": candidate.total_seconds - baseline.total_seconds,
            "relative_improvement_pct": reduction(baseline.total_seconds, candidate.total_seconds),
            "fista_kkt_normalized": float(baseline.history["kkt_normalized"][-1]),
            "fista_ar_kkt_normalized": float(candidate.history["kkt_normalized"][-1]),
        })
    write_json(checkpoint, {"condition": common, "warmups_per_algorithm": WARMUPS, "rows": rows})
    return rows


def paired_timing(root, cpu):
    output = root / "results/raw/restart_paired"
    tables = root / "results/summary"
    rng = np.random.default_rng(20261125)
    repetitions, per_seed = [], []
    for experiment in EXTENSION:
        for case in cases(experiment):
            rows = paired_case(root, case, output, cpu)
            repetitions.extend(rows)
            info = {key: rows[0][key] for key in (
                "sweep", "condition", "condition_value", "seed", "dataset_sha256", "lambda",
            )}
            summary = {**info, "paired_repetitions": len(rows)}
            delta_ms = [row["delta_time_seconds"] * 1000 for row in rows]
            for prefix in ("fista", "fista_ar"):
                for key, value in distribution([row[f"{prefix}_seconds"] * 1000 for row in rows]).items():
                    summary[f"{prefix}_runtime_{key}_ms"] = value
                iters = [row[f"{prefix}_iterations"] for row in rows]
                summary[f"{prefix}_iterations_mean"] = float(np.mean(iters))
                summary[f"{prefix}_iterations_median"] = float(np.median(iters))
            low, high = bootstrap_mean(delta_ms, rng)
            summary.update(
                delta_mean_ms=float(np.mean(delta_ms)), delta_median_ms=float(np.median(delta_ms)),
                delta_ci95_low_ms=low, delta_ci95_high_ms=high,
                runtime_reduction_pct=reduction(summary["fista_runtime_mean_ms"], summary["fista_ar_runtime_mean_ms"]),
                mean_paired_improvement_pct=float(np.mean([row["relative_improvement_pct"] for row in rows])),
                iteration_reduction_pct=reduction(summary["fista_iterations_mean"], summary["fista_ar_iterations_mean"]),
            )
            per_seed.append(summary)
            print(f"A {info['sweep']} {case.condition} seed={case.seed}: "
                  f"{summary['delta_mean_ms']:+.3f} ms (AR minus FISTA)", flush=True)

    aggregate = []
    levels = dict.fromkeys((row["sweep"], row["condition"]) for row in per_seed)
    assert len(repetitions) == 1050 and len(per_seed) == 35
    for sweep, level in levels:
        group = [row for row in per_seed if row["sweep"] == sweep and row["condition"] == level]
        assert len({row["seed"] for row in group}) == len(group) == 5
        low, high = bootstrap_mean([row["delta_mean_ms"] for row in group], rng)
        mean_metrics = {key: float(np.mean([row[key] for row in group])) for key in (
            "fista_runtime_mean_ms", "fista_ar_runtime_mean_ms", "fista_iterations_mean",
            "fista_ar_iterations_mean", "delta_mean_ms", "iteration_reduction_pct",
            "runtime_reduction_pct", "mean_paired_improvement_pct",
        )}
        aggregate.append({
            "sweep": sweep, "condition": level, "condition_value": group[0]["condition_value"],
            "independent_seeds": len(group), "pairs_per_seed": REPEATS,
            **mean_metrics, "delta_sd_across_seeds_ms": float(np.std([row["delta_mean_ms"] for row in group], ddof=1)),
            "delta_seed_bootstrap_ci95_low_ms": low, "delta_seed_bootstrap_ci95_high_ms": high,
            "seeds_with_lower_ar_mean": sum(row["delta_mean_ms"] < 0 for row in group),
        })
    write_csv(output / "timing_repetitions.csv", repetitions)
    write_csv(tables / "restart_paired_by_condition.csv", per_seed)
    write_csv(tables / "restart_paired_aggregated.csv", aggregate)
    write_json(output / "validation.json", {
        "status": "validated", "conditions": len(per_seed), "timed_pairs": len(repetitions),
        "timed_converged_solves": 2 * len(repetitions),
        "warmup_converged_solves": len(per_seed) * WARMUPS * 2,
        "bootstrap_replicates": BOOTSTRAPS, "bootstrap_rng_seed": 20261125,
        "cpu": cpu, "threads": 1, "unique_dataset_lambda_pairs": len({
            (row["dataset_sha256"], row["lambda"]) for row in per_seed
        }),
    })


def require_validated(path):
    status = json.loads(path.read_text())
    if status["status"] != "validated":
        raise RuntimeError(f"Required upstream task is incomplete: {path}")
    return status


def detailed_convergence(root):
    require_validated(root / "results/raw/restart_paired/validation.json")
    output = root / "results/raw/convergence_detailed"
    summary = root / "results/summary"
    settings = replace(SETTINGS, check_every=1)
    solvers = {**SOLVERS, "FISTA-AR": fista_ar}
    runs, increases, events = [], [], []
    for label, (sweep, condition) in DETAILED_CASES.items():
        extension = next(name for name, original in EXTENSION.items() if original == sweep)
        for case in cases(sweep):
            if case.condition != condition:
                continue
            problem, _, _, metadata = prepare(case)
            for name, solve in solvers.items():
                original = replace(case, experiment=extension) if name == "FISTA-AR" else case
                prior = saved_record(root, original, name)
                assert (prior["dataset_sha256"], prior["lambda"]) == (metadata["dataset_sha256"], metadata["lambda"])
                slug = name.lower().replace(" ", "_")
                stem = output / label / f"seed_{case.seed}" / slug
                history_path = stem.with_suffix(".npz")
                record_path = stem.with_suffix(".json")
                if history_path.is_file() and record_path.is_file():
                    record = json.loads(record_path.read_text())
                    with np.load(history_path, allow_pickle=False) as saved:
                        history = dict(saved)
                else:
                    kwargs = {"rho_admm": case.rho_admm} if name == "ADMM" else {}
                    result = solve(problem, settings, **kwargs)
                    history = {"x": result.x, **result.history}
                    record = {
                        "condition": label, "source_experiment": original.experiment,
                        "source_condition": condition, "seed": case.seed, "algorithm": name,
                        "dataset_sha256": metadata["dataset_sha256"], "lambda": metadata["lambda"],
                        "alpha": case.alpha, "rho_corr": case.synthetic.rho_corr,
                        "check_every": settings.check_every, "status": result.status,
                        "iterations": int(history["iteration"][-1]), "original_iterations": prior["iterations"],
                        "final_objective": float(history["objective"][-1]),
                        "final_kkt_normalized": float(history["kkt_normalized"][-1]),
                        "history": str(history_path.relative_to(root)),
                    }
                assert record["dataset_sha256"] == metadata["dataset_sha256"]
                assert record["status"] == "converged" and record["iterations"] <= prior["iterations"]
                assert history["x"].dtype == np.float64
                assert np.isfinite(history["objective"]).all() and np.isfinite(history["kkt_normalized"]).all()
                np.testing.assert_array_equal(history["iteration"], np.arange(record["iterations"] + 1))
                np.testing.assert_allclose(record["final_objective"], problem.objective(history["x"]), rtol=0, atol=1e-12)
                final_kkt = kkt_residual(problem, history["x"])[1]
                np.testing.assert_allclose(record["final_kkt_normalized"], final_kkt, rtol=0, atol=1e-12)
                assert final_kkt <= settings.kkt_tolerance
                assert np.all(np.diff(history["elapsed_seconds"]) >= 0)
                if name == "ADMM":
                    for key, threshold in (("primal_residual", "epsilon_primal"), ("dual_residual", "epsilon_dual")):
                        assert np.isfinite(history[key]).all() and history[key][-1] <= history[threshold][-1]
                with np.load(artifact_paths(root, original, name)[1], allow_pickle=False) as saved:
                    steps = saved["iteration"][saved["iteration"] <= record["iterations"]]
                    for key in ("objective", "kkt_normalized"):
                        np.testing.assert_allclose(history[key][steps], saved[key][:len(steps)], rtol=0, atol=1e-12)
                    reference_increases = int(np.count_nonzero(np.diff(saved["objective"]) > INCREASE_THRESHOLD))
                if not record_path.is_file() or not history_path.is_file():
                    write_npz(history_path, **history)
                    write_json(record_path, record)
                runs.append(record)
                if name in PAIR:
                    values = history["objective"]
                    delta = np.diff(values)
                    positions = np.flatnonzero(delta > INCREASE_THRESHOLD)
                    relative = delta[positions] / np.abs(values[positions])
                    info = {"condition": label, "seed": case.seed, "algorithm": name}
                    for position, fraction in zip(positions, relative):
                        events.append({
                            **info, "iteration": int(position + 1), "previous_objective": float(values[position]),
                            "objective": float(values[position + 1]), "increase": float(delta[position]),
                            "relative_increase": float(fraction), "relative_increase_pct": float(100 * fraction),
                        })
                    increases.append({
                        **info, "increases": int(len(positions)),
                        "max_absolute_increase": float(max(delta[positions], default=0.0)),
                        "max_relative_increase": float(max(relative, default=0.0)),
                        "iteration_positions": " ".join(map(str, positions + 1)),
                        "original_every_10_increases": reference_increases,
                    })
            print(f"B {label} seed={case.seed}: verified five trajectories", flush=True)
    assert len(runs) == 75
    write_csv(summary / "convergence_detailed_runs.csv", runs)
    write_csv(summary / "convergence_detailed_nonmonotonicity.csv", increases)
    if events:
        write_csv(output / "objective_increase_events.csv", events)
    write_json(output / "validation.json", {
        "status": "validated", "converged_solves": len(runs), "check_every": 1,
        "increase_threshold": INCREASE_THRESHOLD, "increase_events": len(events),
        "agrees_with_original_at_overlapping_checkpoints": True,
    })
