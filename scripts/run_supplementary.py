"""Run the isolated supplementary LASSO tasks."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lasso_opt.supplementary import detailed_convergence, paired_timing, preserve_baseline


def main(task, cpu):
    validation = ROOT / "results/raw/supplementary_validation"
    validation.mkdir(parents=True, exist_ok=True)
    with (validation / ".lock").open("a") as lock, threadpool_limits(limits=1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"Verified {preserve_baseline(ROOT)} original artifact hashes", flush=True)
        allowed = os.sched_getaffinity(0)
        cpu = max(allowed) if cpu is None else cpu
        if cpu not in allowed:
            raise ValueError(f"CPU {cpu} is outside the process affinity")
        os.sched_setaffinity(0, {cpu})
        assert all(pool["num_threads"] == 1 for pool in threadpool_info())
        if task == "A":
            paired_timing(ROOT, cpu)
        elif task == "B":
            detailed_convergence(ROOT)
        elif task == "C":
            from lasso_opt.online_news import online_news

            online_news(ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    main(args.task, args.cpu)
