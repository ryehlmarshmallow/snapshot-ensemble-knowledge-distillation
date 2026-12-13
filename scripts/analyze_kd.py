"""Knowledge-distillation analysis: supervision regimes, Pareto front, low data.

Reads only completed run summaries; missing runs are skipped so the script can
be rerun while the queue is still progressing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import canonical_final, canonical_run, calibration_bins, load_logits, metric_row, superclass_breakdown
from snapshotkd.metrics import ensemble_logits
from snapshotkd.plotting import COLORS, apply_style, save_figure

RUN_DIR = Path("results/runs")


def row(run_id: str) -> dict | None:
    run = canonical_run(run_id)
    if run is None:
        return None
    return run["final"] | {"params": run["params"]}


def grouped_bars(name: str) -> None:
    configurations = {
        "ResNet-20": [
            ("Scratch", "p2_rn20_scratch", COLORS["student"]),
            ("Single-KD DN40", "p2_rn20_kd_dn40", COLORS["kd"]),
            ("Snap-KD DN40", "p2_rn20_snapkd_dn40", COLORS["ensemble_kd"]),
            ("Snap-KD DN40 cached", "p2_rn20_snapkd_dn40_cached", COLORS["grey"]),
            ("Single-KD WRN", "p2_rn20_kd_wrn", COLORS["kd"]),
            ("Snap-KD WRN", "p2_rn20_snapkd_wrn", COLORS["ensemble_kd"]),
            ("Single-KD DN100", "p2_rn20_kd_dn100", COLORS["kd"]),
            ("Snap-KD DN100", "p2_rn20_snapkd_dn100", COLORS["ensemble_kd"]),
        ],
        "MobileNetV2": [
            ("Scratch", "p2_mbv2_scratch", COLORS["student"]),
            ("Single-KD DN40", "p2_mbv2_kd_dn40", COLORS["kd"]),
            ("Snap-KD DN40", "p2_mbv2_snapkd_dn40", COLORS["ensemble_kd"]),
            ("Single-KD WRN", "p2_mbv2_kd_wrn", COLORS["kd"]),
            ("Snap-KD WRN", "p2_mbv2_snapkd_wrn", COLORS["ensemble_kd"]),
            ("Single-KD DN100", "p2_mbv2_kd_dn100", COLORS["kd"]),
            ("Snap-KD DN100", "p2_mbv2_snapkd_dn100", COLORS["ensemble_kd"]),
        ],
    }
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    for student, entries in configurations.items():
        for label, run_id, color in entries:
            metrics = row(run_id)
            if metrics is None:
                continue
            labels.append(f"{student}\n{label}")
            values.append(metrics["test_error"])
            colors.append(color)
    if not values:
        return
    fig, axis = plt.subplots(figsize=(9.2, 3.4))
    positions = np.arange(len(values))
    axis.bar(positions, values, color=colors)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    axis.set_ylabel("Test error (%)")
    axis.set_ylim(0, max(values) * 1.15)
    fig.tight_layout()
    save_figure(fig, name)


def pareto(name: str) -> None:
    points = [
        ("DenseNet-40 single", "p1_dn40_single_s300", COLORS["single"], 1),
        ("DenseNet-40 snapshot ensemble", "p1_dn40_snap_a02_s300", COLORS["snapshot"], 6),
        ("WRN-32-4 single", "p1_wrn_single_s200", COLORS["single"], 1),
        ("WRN-32-4 snapshot ensemble", "p1_wrn_snap_a02_s200", COLORS["snapshot"], 5),
        ("DenseNet-100 snapshot ensemble", "p1_dn100_snap_a02_s150", COLORS["snapshot"], 3),
        ("ResNet-20 scratch", "p2_rn20_scratch", COLORS["student"], 1),
        ("ResNet-20 snap-KD", "p2_rn20_snapkd_dn40", COLORS["ensemble_kd"], 1),
        ("MobileNetV2 scratch", "p2_mbv2_scratch", COLORS["student"], 1),
        ("MobileNetV2 snap-KD", "p2_mbv2_snapkd_dn40", COLORS["ensemble_kd"], 1),
        ("SWA DenseNet-40", "p5_dn40_swa", COLORS["true"], 1),
        ("SWA KD ResNet-20", "p5_rn20_swa_kd", COLORS["true"], 1),
    ]
    fig, axis = plt.subplots(figsize=(4.8, 3.4))
    for label, run_id, color, members in points:
        metrics = row(run_id)
        if metrics is None:
            continue
        axis.scatter(metrics["params"] * members, metrics["test_error"], color=color, s=28, label=label)
    axis.set_xscale("log")
    axis.set_xlabel("Inference parameters (log scale)")
    axis.set_ylabel("Test error (%)")
    axis.legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, name)


def low_data(name: str) -> None:
    fractions = [0.1, 0.25, 1.0]
    scratch = [
        row("p2_low10_scratch"),
        row("p2_low25_scratch"),
        row("p2_rn20_scratch"),
    ]
    distilled = [
        row("p2_low10_snapkd"),
        row("p2_low25_snapkd"),
        row("p2_rn20_snapkd_dn40"),
    ]
    xs = [fraction * 100 for fraction, a, b in zip(fractions, scratch, distilled) if a and b]
    if not xs:
        return
    fig, axis = plt.subplots(figsize=(4.2, 3.0))
    axis.plot(xs, [a["test_error"] for a in scratch if a], "o-", color=COLORS["student"], label="Hard labels")
    axis.plot(xs, [b["test_error"] for b in distilled if b], "s-", color=COLORS["ensemble_kd"], label="Snapshot-ensemble KD")
    axis.set_xlabel("Training data used (%)")
    axis.set_ylabel("Test error (%)")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, name)


def calibration(name: str) -> None:
    runs = [
        ("ResNet-20 scratch", "p2_rn20_scratch"),
        ("ResNet-20 single-KD", "p2_rn20_kd_dn40"),
        ("ResNet-20 snap-KD", "p2_rn20_snapkd_dn40"),
    ]
    fig, axis = plt.subplots(figsize=(4.2, 3.4))
    axis.plot([0, 100], [0, 100], "--", color=COLORS["grey"], linewidth=1, label="Perfect")
    for label, run_id in runs:
        if not (RUN_DIR / run_id / "eval" / "test_logits.npz").exists():
            continue
        logits, labels = load_logits(run_id)
        bins = [b for b in calibration_bins(logits["final"], labels) if b["count"] >= 20]
        axis.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", markersize=3, label=label)
    axis.set_xlabel("Mean confidence (%)")
    axis.set_ylabel("Empirical accuracy (%)")
    axis.legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, name)


def main() -> None:
    apply_style()
    grouped_bars("fig_kd_supervision")
    # fig_efficiency_pareto is produced by scripts/plot_pareto.py, which uses
    # the two-panel parameters/MACs layout referenced by Figure 13.
    low_data("fig_low_data")
    calibration("fig_calibration_students")
    print("KD analysis figures written")


if __name__ == "__main__":
    main()
