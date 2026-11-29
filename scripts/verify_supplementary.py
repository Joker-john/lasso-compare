"""Verify the supplementary outputs and reproduce tables from saved checkpoints."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lasso_opt.logging import write_json
from lasso_opt.pilot import SETTINGS
from lasso_opt.supplementary import digest, preserve_baseline, require_validated

RAW = ROOT / "results/raw"
SUMMARY = ROOT / "results/summary"


def verify():
    a = require_validated(RAW / "restart_paired/validation.json")
    b = require_validated(RAW / "convergence_detailed/validation.json")
    c = require_validated(RAW / "online_news/validation.json")
    repetitions = pd.read_csv(RAW / "restart_paired/timing_repetitions.csv")
    groups = repetitions.groupby(["sweep", "condition", "seed"])
    assert a["conditions"] == groups.ngroups == 35
    assert a["timed_pairs"] == len(repetitions) == 1050
    for _, group in groups:
        assert group.pair.tolist() == list(range(1, 31))
        assert group["first"].tolist() == ["FISTA", "FISTA-AR"] * 15
    np.testing.assert_allclose(repetitions.delta_time_seconds, repetitions.fista_ar_seconds - repetitions.fista_seconds)
    np.testing.assert_allclose(repetitions.relative_improvement_pct,
                               -100 * repetitions.delta_time_seconds / repetitions.fista_seconds)
    assert repetitions.cpu.nunique() == repetitions.threads.nunique() == 1
    assert (repetitions[["fista_kkt_normalized", "fista_ar_kkt_normalized"]] <= SETTINGS.kkt_tolerance).all().all()

    detailed = pd.read_csv(SUMMARY / "convergence_detailed_runs.csv")
    increases = pd.read_csv(SUMMARY / "convergence_detailed_nonmonotonicity.csv")
    events = pd.read_csv(RAW / "convergence_detailed/objective_increase_events.csv")
    assert b["converged_solves"] == len(detailed) == 75
    assert b["increase_events"] == len(events) == increases.increases.sum()
    assert (detailed.check_every == 1).all() and (detailed.status == "converged").all()
    for row in increases.itertuples():
        match = events.loc[
            (events.condition == row.condition) & (events.seed == row.seed) & (events.algorithm == row.algorithm)
        ]
        assert len(match) == row.increases
        if row.increases:
            assert list(map(int, row.iteration_positions.split())) == match.iteration.tolist()
            np.testing.assert_allclose(match.relative_increase, match.increase / abs(match.previous_objective))
            np.testing.assert_allclose(match.increase.max(), row.max_absolute_increase)
            np.testing.assert_allclose(match.relative_increase.max(), row.max_relative_increase)

    news = pd.read_csv(SUMMARY / "online_news.csv")
    assert c["converged_solves"] == len(news) == 20 and (news.status == "converged").all()
    assert (news.groupby("seed").size() == 4).all() and (news.groupby("seed")["lambda"].nunique() == 1).all()
    assert (news.n_train == 31715).all() and (news.n_test == 7929).all() and (news.p == 58).all()
    assert "14 passed" in (SUMMARY / "supplementary_pytest.txt").read_text()

    figures = []
    for folder, count in (("restart_paired", 4), ("convergence_detailed", 5), ("online_news", 2)):
        images = sorted((ROOT / "figures" / folder).glob("*.png"))
        assert len(images) == count
        for image in images:
            with Image.open(image) as rendered:
                rendered.verify()
            figures.append(str(image.relative_to(ROOT)))

    paths = sorted(path for path in SUMMARY.glob("*.csv") if path.name.startswith(
        ("restart_paired_", "convergence_detailed_", "online_news")
    ))
    paths.extend((RAW / "restart_paired/timing_repetitions.csv", RAW / "convergence_detailed/objective_increase_events.csv"))
    fingerprints = {path: digest(path) for path in paths}
    for task in "ABC":
        subprocess.run([sys.executable, str(ROOT / "scripts/run_supplementary.py"), "--task", task, "--cpu", str(a["cpu"])],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    assert all(digest(path) == expected for path, expected in fingerprints.items())
    originals = preserve_baseline(ROOT)
    timed_solves = a["timed_converged_solves"]
    measured_or_diagnostic_solves = timed_solves + len(detailed) + len(news)
    write_json(SUMMARY / "supplementary_validation.json", {
        "status": "validated", "paired_timed_solves": timed_solves,
        "warmup_solves": a["warmup_converged_solves"], "detailed_solves": len(detailed),
        "online_news_solves": len(news), "measured_or_diagnostic_solves": measured_or_diagnostic_solves,
        "converged_measured_or_diagnostic_solves": measured_or_diagnostic_solves,
        "unchanged_original_artifacts": originals, "reproduced_csv_files": len(fingerprints),
        "figures": figures,
    })
    print(f"Verified {measured_or_diagnostic_solves} solves, {len(figures)} figures, "
          f"{len(fingerprints)} reproducible CSV files, and {originals} unchanged original artifacts.")


if __name__ == "__main__":
    verify()
