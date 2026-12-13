"""Ablation figures: cycle count, restart rate, and training budget."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import canonical_final
from snapshotkd.plotting import COLORS, apply_style, save_figure


def row(run_id: str) -> dict | None:
    return canonical_final(run_id)


def main() -> None:
    apply_style()

    cycles = [(2, "p4_dn40_snap_m2"), (4, "p4_dn40_snap_m4"), (6, "p1_dn40_snap_a02_s300"),
              (8, "p4_dn40_snap_m8"), (10, "p4_dn40_snap_m10")]
    points = [(m, row(run_id)["test_error"]) for m, run_id in cycles if row(run_id)]
    if points:
        fig, axis = plt.subplots(figsize=(4.2, 3.0))
        axis.plot([p[0] for p in points], [p[1] for p in points], "o-", color=COLORS["snapshot"])
        axis.set_xlabel("Number of cycles $M$")
        axis.set_ylabel("Ensemble test error (%)")
        axis.set_xticks([p[0] for p in points])
        fig.tight_layout()
        save_figure(fig, "fig_ablation_cycles")

    alphas = [(0.05, "p4_dn40_snap_a005"), (0.1, "p1_dn40_snap_a01_s300"),
              (0.2, "p1_dn40_snap_a02_s300"), (0.3, "p4_dn40_snap_a03")]
    points = [(alpha, row(run_id)["test_error"]) for alpha, run_id in alphas if row(run_id)]
    if points:
        fig, axis = plt.subplots(figsize=(4.2, 3.0))
        axis.plot([p[0] for p in points], [p[1] for p in points], "o-", color=COLORS["snapshot"])
        axis.set_xlabel("Restart learning rate $\\alpha_0$")
        axis.set_ylabel("Ensemble test error (%)")
        axis.set_xscale("log")
        fig.tight_layout()
        save_figure(fig, "fig_ablation_alpha")

    budgets = []
    for budget, run_id in [(60, "p4_dn40_snap_b60"), (120, "p4_dn40_snap_b120"),
                           (180, "p4_dn40_snap_b180"), (240, "p4_dn40_snap_b240"),
                           (300, "p1_dn40_snap_a01_s300")]:
        metrics = row(run_id)
        if metrics:
            budgets.append((budget, metrics["test_error"]))
    singlecycle = []
    for budget, run_id in [(60, "p4_dn40_singlecycle_b60"), (120, "p4_dn40_singlecycle_b120"),
                           (180, "p4_dn40_singlecycle_b180"), (240, "p4_dn40_singlecycle_b240"),
                           (300, "p1_dn40_singlecycle_s300")]:
        metrics = row(run_id)
        if metrics:
            singlecycle.append((budget, metrics["test_error"]))
    matched = row("p1_dn40_snap_a02_s300")
    if budgets or singlecycle:
        fig, axis = plt.subplots(figsize=(4.8, 3.1))
        if budgets:
            axis.plot([b[0] for b in budgets], [b[1] for b in budgets], "o-",
                      color=COLORS["snapshot"], label="Snapshot ensemble ($\\alpha_0=0.1$)")
        if singlecycle:
            axis.plot([b[0] for b in singlecycle], [b[1] for b in singlecycle], "s--",
                      color=COLORS["singlecycle"], label="SingleCycle ensemble ($\\alpha_0=0.2$)")
        if matched:
            # The already-measured matched-restart-rate point at B=300: with
            # alpha_0 raised to 0.2 the snapshot ensemble regains the advantage
            # over SingleCycle, so the apparent crossover is a restart-rate
            # confound rather than a property of snapshot ensembling.
            axis.scatter([300], [matched["test_error"]], s=70, marker="*",
                         color=COLORS["snapshot"], edgecolor="black", linewidth=0.5, zorder=5,
                         label="Snapshot ($\\alpha_0=0.2$, matched), $B=300$")
            axis.annotate(
                f"22.53% at $B=300$, $\\alpha_0=0.2$\n(beats SingleCycle 23.61%)",
                xy=(300, matched["test_error"]), xytext=(-118, 58), textcoords="offset points",
                fontsize=6.5, ha="left",
                arrowprops=dict(arrowstyle="->", linewidth=0.6, color="black"),
            )
        axis.set_xlabel("Training budget $B$ (epochs)")
        axis.set_ylabel("Ensemble test error (%)")
        axis.set_ylim(21.5, 35.5)
        axis.legend(fontsize=6.5, loc="upper right")
        fig.tight_layout()
        save_figure(fig, "fig_ablation_budget")
    print("ablation figures written")


if __name__ == "__main__":
    main()
