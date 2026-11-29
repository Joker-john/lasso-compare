import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import KKT_TOLERANCE
from .solvers import SOLVERS

COLORS = ("#006BA6", "#D14900", "#14876C", "#7454A2")
MARKERS = ("o", "s", "^", "D")


def plot_pilot(root, reference_objective):
    history_dir = root / "results/convergence/pilot"
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    convergence, (objective, gap) = plt.subplots(1, 2, figsize=(10.2, 4.1), layout="constrained")
    kkt_figure, kkt = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    floor = 1e-15
    for name, color, marker in zip(SOLVERS, COLORS, MARKERS):
        slug = name.lower().replace(" ", "_")
        with np.load(history_dir / f"{slug}.npz", allow_pickle=False) as history:
            step, values, residual = (history[key] for key in ("iteration", "objective", "kkt_normalized"))
        style = dict(color=color, marker=marker, markersize=4, linewidth=1.6, label=name, alpha=0.85)
        objective.plot(step, values, **style)
        gap.semilogy(step, np.maximum(np.abs(values - reference_objective), floor), **style)
        kkt.semilogy(step, np.maximum(residual, floor), **style)

    objective.axhline(reference_objective, linestyle="--", color="#515A63", label="sklearn reference")
    objective.set(ylabel="LASSO objective", title="Objective value")
    gap.set(ylabel=r"$|F(x_k)-F(x_{\mathrm{ref}})|$", title="Absolute error vs. sklearn")
    kkt.axhline(KKT_TOLERANCE, linestyle="--", color="#515A63", label=r"Tolerance $10^{-5}$")
    kkt.set(ylabel="Normalized KKT residual", title="Pilot optimality check")
    for axis in (objective, gap, kkt):
        axis.set_xlabel("Iteration (full sweep for coordinate descent)")
        axis.grid(True, alpha=0.2)
    objective.legend(frameon=False, fontsize=8, loc="upper right")
    kkt.legend(frameon=False, fontsize=9)
    convergence.suptitle("LASSO pilot convergence")
    convergence.savefig(figures / "pilot_convergence.png", dpi=200)
    kkt_figure.savefig(figures / "pilot_kkt.png", dpi=200)
    plt.close(convergence)
    plt.close(kkt_figure)
