import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lasso_opt.pilot import run_pilot


if __name__ == "__main__":
    passed, reference_objective = run_pilot(ROOT)
    if not passed:
        sys.exit("Pilot failed numerical validation. Inspect results/summary/pilot.csv.")

    from lasso_opt.figures import plot_pilot

    plot_pilot(ROOT, reference_objective)
    print("Pilot passed. Summary: results/summary/pilot.csv. Figures: figures/pilot_*.png.")
