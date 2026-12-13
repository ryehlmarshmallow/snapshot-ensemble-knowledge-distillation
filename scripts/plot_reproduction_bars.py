"""Bar chart of published versus measured DenseNet-40 error rates."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import canonical_final
from snapshotkd.plotting import COLORS, apply_style, save_figure

ROWS = [
    ("Single model", "p1_dn40_single_s300", 24.42),
    ("Snapshot $\\alpha_0=0.1$", "p1_dn40_snap_a01_s300", 23.34),
    ("Snapshot $\\alpha_0=0.2$", "p1_dn40_snap_a02_s300", 21.93),
]


def main() -> None:
    apply_style()
    labels, published, measured = [], [], []
    for label, run_id, reference in ROWS:
        row = canonical_final(run_id)
        if row is None:
            continue
        labels.append(label)
        published.append(reference)
        measured.append(row["test_error"])
    if not labels:
        print("no runs available")
        return
    positions = np.arange(len(labels))
    width = 0.36
    fig, axis = plt.subplots(figsize=(5.2, 3.0))
    axis.bar(positions - width / 2, published, width, color=COLORS["grey"], label="Published")
    axis.bar(positions + width / 2, measured, width, color=COLORS["snapshot"], label="Measured")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=8)
    axis.set_ylabel("Test error (%)")
    axis.set_ylim(0, 31)
    axis.legend(loc="upper left", ncol=2)
    for index, value in enumerate(measured):
        axis.text(index + width / 2, value + 0.2, f"{value:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    save_figure(fig, "fig_reproduction_bars")
    print("wrote results/figures/fig_reproduction_bars.png")


if __name__ == "__main__":
    main()
