"""Run a saved experiment plan, resuming from committed seed-level records."""

import argparse
from dataclasses import replace
import fcntl
from importlib.metadata import version
import json
from operator import itemgetter
from pathlib import Path
import platform
import sys

from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lasso_opt.experiments import (
    EXTENSION, REQUIRED, algorithms, cases, collected_records, execute, prepare, saved_record,
)
from lasso_opt.logging import write_json


def run(selected):
    summaries = ROOT / "results/summary"
    validated = json.loads((summaries / "pilot_revalidation.json").read_text())
    if validated["status"] != "validated":
        raise RuntimeError("The saved pilot requires validation before running the suite")
    with (summaries / ".experiments.lock").open("a") as lock, threadpool_limits(limits=1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        environment = {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
            "threadpools": sorted(threadpool_info(), key=itemgetter("filepath")),
            "timer": "perf_counter; solver-local setup and iteration",
        }
        environment_path = summaries / "experiment_environment.json"
        if environment_path.exists():
            saved_environment = json.loads(environment_path.read_text())
            saved_environment["threadpools"].sort(key=itemgetter("filepath"))
            if environment != saved_environment:
                raise RuntimeError("Numerical environment differs from saved experiment suite")
        else:
            write_json(environment_path, environment)
        for experiment in selected:
            if experiment in EXTENSION:
                for required in REQUIRED:
                    collected_records(ROOT, required)
            run_experiment(experiment)


def run_experiment(experiment):
    from lasso_opt.solvers.fista_ar import fista_ar

    planned = list(cases(experiment))
    statuses = []
    reused = 0
    for case in planned:
        prepared = None
        case_records = []
        for name in algorithms(case):
            record = saved_record(ROOT, case, name)
            if record is None:
                if prepared is None:
                    prepared = prepare(case)
                solver = fista_ar if name == "FISTA-AR" else None
                record = execute(ROOT, case, name, prepared, solve=solver)
            else:
                reused += 1
            case_records.append(record)
            statuses.append(record["status"])
        if experiment in EXTENSION:
            comparison = replace(case, experiment=EXTENSION[experiment])
            case_records.append(saved_record(ROOT, comparison, "FISTA"))
        if len({(item["dataset_sha256"], item["lambda"]) for item in case_records}) != 1:
            raise RuntimeError(f"Algorithms received distinct data for {case}")
        details = ", ".join(f"{r['algorithm']} {r['iterations']} {r['status']}" for r in case_records)
        print(f"{experiment} {case.condition} seed={case.seed} | {details}", flush=True)
    converged = statuses.count("converged")
    print(f"{experiment}: {converged}/{len(statuses)} converged, {reused} saved runs reused", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", "required", *REQUIRED, *EXTENSION), default="all")
    args = parser.parse_args()
    selection = {"all": (*REQUIRED, *EXTENSION), "required": REQUIRED}
    run(selection.get(args.experiment, (args.experiment,)))
