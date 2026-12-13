"""Combined cyclic versus no-cycle softmax-correlation matrices (Figure 6)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from snapshotkd.analysis import load_logits
from snapshotkd.metrics import pairwise_correlation
from snapshotkd.plotting import apply_style, save_figure


def matrix(run_id: str) -> np.ndarray | None:
    path = Path("results/runs") / run_id / "eval" / "test_logits.npz"
    if not path.exists():
        return None
    logits, _ = load_logits(run_id)
    return pairwise_correlation([logits[key] for key in sorted(logits)])


def main() -> None:
    apply_style()
    cyclic = matrix("p1_dn40_snap_a02_s300")
    nocycle = matrix("p1_dn40_nocycle_s300")
    available = [(name, value) for name, value in [("Cyclic (snapshot)", cyclic), ("NoCycle (step decay)", nocycle)] if value is not None]
    if not available:
        print("no matrices available")
        return
    fig, axes = plt.subplots(1, len(available), figsize=(8.2, 3.5))
    if len(available) == 1:
        axes = [axes]
    image = None
    for axis, (name, values) in zip(axes, available):
        image = axis.imshow(values, vmin=0.5, vmax=1.0, cmap="viridis")
        count = values.shape[0]
        axis.set_xticks(range(count)); axis.set_yticks(range(count))
        axis.set_xticklabels(range(1, count + 1)); axis.set_yticklabels(range(1, count + 1))
        for i in range(count):
            for j in range(count):
                axis.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                          color="white" if values[i, j] < 0.8 else "black")
        axis.set_title(name, fontsize=9)
        axis.set_xlabel("Snapshot index")
    axes[0].set_ylabel("Snapshot index")
    fig.colorbar(image, ax=list(axes), fraction=0.035, pad=0.03, label="Pearson $r$")
    save_figure(fig, "fig6_correlation_combined")


if __name__ == "__main__":
    main()
